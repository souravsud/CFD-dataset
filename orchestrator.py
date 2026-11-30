#!/usr/bin/env python3
"""
CFD dataset pipeline orchestrator.

Runs continuously: generates case dirs from Data/ inputs, meshes them locally,
and submits to HPC — keeping the cluster at a configurable target job count.

Safe to Ctrl+C and restart at any time.  On restart the startup audit fixes any
interrupted-mesh state and refreshes running job statuses before the main loop
begins.

Usage:
    python orchestrator.py                       # continuous run
    python orchestrator.py --dry-run             # show planned actions, no changes
    python orchestrator.py --audit-only          # refresh state then exit
    python orchestrator.py --status              # print counts then exit
    python orchestrator.py --job-threshold 10    # override threshold this session
"""

import argparse
import json
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from taskmanager import MeshStatus, OpenFOAMCaseGenerator

REPO_ROOT    = Path(__file__).parent
CASES_DIR    = REPO_ROOT / "openFoamCases"
TEMPLATE_PATH = REPO_ROOT / "configs" / "openfoam_template"
INPUT_DATA_DIR = REPO_ROOT / "Data"
CLUSTER_PATH = "/projects/F202511947CPCAA2/1_CFD_Dataset"
CONFIG_PATH       = REPO_ROOT / "configs" / "taskmanager_config.yaml"
ORCH_CONFIG_PATH  = REPO_ROOT / "configs" / "orchestrator_config.yaml"
REGISTRY_DB  = REPO_ROOT / "state" / "pipeline.db"


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ── Cluster helpers ────────────────────────────────────────────────────────────

def count_cluster_jobs(cluster_host: str, account: str, timeout: int = 15) -> int | None:
    """Return total running+pending job count under the given account, or None on failure."""
    cmd = f"squeue --account={account} --noheader | wc -l"
    try:
        result = subprocess.run(
            ["ssh", cluster_host, cmd],
            capture_output=True, text=True, timeout=timeout,
        )
        if result.returncode == 0:
            return int(result.stdout.strip())
    except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
        _log(f"⚠  Cluster unreachable: {exc}")
    return None


# ── Signature helpers (stable case number allocation) ─────────────────────────

def _norm_rot(value) -> int | None:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _input_signature(info: dict) -> tuple:
    """Return (terrain_index, rotation_int) for any info dict or case name."""
    meta     = info.get("metadata") or {}
    files    = meta.get("input_files", {})
    t_cfg    = meta.get("configurations", {}).get("terrain", {})
    coverage = meta.get("processing_results", {}).get("geographic_coverage", {})

    terrain  = info.get("terrain_index")
    rotation = info.get("rotation_degree")

    name = info.get("case_name", "")
    if terrain is None or rotation is None:
        m = re.match(r"^case_\d+_terrain_(.+)_(\d{3})deg$", name)
        if m:
            terrain  = terrain  or m.group(1)
            rotation = rotation if rotation is not None else int(m.group(2))

    if terrain is None:
        dem = files.get("dem_filename", "")
        m = re.match(r"terrain_(.+?)_glo_", dem)
        if m:
            terrain = m.group(1)

    if rotation is None:
        rotation = coverage.get("wind_direction_deg", t_cfg.get("rotation_deg"))

    return (terrain, _norm_rot(rotation))


def _sort_key(info: dict) -> tuple:
    sig = _input_signature(info)
    try:
        t = str(sig[0])
    except Exception:
        t = ""
    try:
        r = int(sig[1]) if sig[1] is not None else 9999
    except (TypeError, ValueError):
        r = 9999
    return (t, r)


def _load_known_signatures(generator: "OpenFOAMCaseGenerator") -> tuple[dict, set]:
    """
    Return (sig_to_num, used_nums) covering both on-disk case dirs and the registry.
    """
    metadata_filename = generator.input_format["metadata_filename"]
    sig_to_num: dict[tuple, int] = {}
    used_nums: set[int] = set()

    for case_dir in CASES_DIR.iterdir():
        if not case_dir.is_dir():
            continue
        m = re.match(r"^case_(\d+)_", case_dir.name)
        if not m:
            continue
        mpath = case_dir / metadata_filename
        if not mpath.exists():
            continue
        try:
            meta = json.loads(mpath.read_text())
        except Exception:
            continue
        sig = _input_signature({"case_name": case_dir.name, "metadata": meta})
        if sig[0] is None or sig[1] is None:
            continue
        num = int(m.group(1))
        sig_to_num.setdefault(sig, num)
        used_nums.add(num)

    # Registry (archived/deleted cases)
    if REGISTRY_DB.exists():
        try:
            conn = sqlite3.connect(REGISTRY_DB)
            for (cn,) in conn.execute("SELECT case_name FROM cases").fetchall():
                m2 = re.match(r"^case_(\d+)_terrain_(.+)_(\d{3})deg$", cn)
                if m2:
                    sig = (m2.group(2), int(m2.group(3)))
                    num = int(m2.group(1))
                    sig_to_num.setdefault(sig, num)
                    used_nums.add(num)
            conn.close()
        except sqlite3.OperationalError:
            pass

    return sig_to_num, used_nums


# ── Case setup ────────────────────────────────────────────────────────────────

def setup_pending_cases(
    generator: "OpenFOAMCaseGenerator",
    dry_run: bool,
    batch_size: int,
) -> list[Path]:
    """
    Discover inputs in Data/ that have no case dir yet, allocate stable case
    numbers, and call generator.setup_case() for up to batch_size of them.
    Returns list of created case paths.
    """
    case_name_template = generator.input_format.get(
        "case_name_template", "case_{case_num:05d}"
    )
    sig_to_num, used_nums = _load_known_signatures(generator)

    all_inputs  = generator.find_cases()
    pending     = [i for i in all_inputs if _input_signature(i) not in sig_to_num]
    pending.sort(key=_sort_key)
    pending     = pending[:batch_size]

    if not pending:
        return []

    next_num = max(used_nums, default=0) + 1
    for info in pending:
        while next_num in used_nums:
            next_num += 1
        info["case_num"] = next_num
        sig_to_num[_input_signature(info)] = next_num
        used_nums.add(next_num)
        next_num += 1

    created = []
    for info in pending:
        name = case_name_template.format(**info)
        _log(f"  setup → {name}")
        if not dry_run:
            try:
                path = generator.setup_case(info)
                created.append(Path(path))
            except Exception as exc:
                _log(f"    ✗ setup failed: {exc}")
    return created


# ── Startup audit ──────────────────────────────────────────────────────────────

def run_audit(generator: "OpenFOAMCaseGenerator", dry_run: bool) -> None:
    """
    One-time on startup:
    - Reset mesh_status=IN_PROGRESS → NOT_RUN (interrupted during previous run)
    - SSH-refresh every submitted job whose status isn't terminal
    """
    _log("── Startup audit ────────────────────────────────────────────────────────")
    reset = refreshed = errors = 0

    for case_dir in sorted(CASES_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        status = generator.get_status(case_dir)
        if not status:
            continue

        mesh_st = status.get("mesh_status", "")
        job_id  = status.get("job_id")
        job_st  = (status.get("job_status") or "").upper()

        if mesh_st == "IN_PROGRESS":
            _log(f"  reset IN_PROGRESS → NOT_RUN : {case_dir.name}")
            reset += 1
            if not dry_run:
                generator.update_status(case_dir, {"mesh_status": MeshStatus.NOT_RUN})

        if job_id and job_st not in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"):
            try:
                new_st = str(generator.check_job_status(job_id)).upper()
                if new_st != job_st:
                    _log(f"  job {job_id} ({case_dir.name}): {job_st or '?'} → {new_st}")
                    if not dry_run:
                        generator.update_status(case_dir, {
                            "job_status": new_st,
                            "last_checked": datetime.now().isoformat(),
                        })
                refreshed += 1
            except Exception as exc:
                _log(f"  ⚠ could not check job {job_id}: {exc}")
                errors += 1

    _log(
        f"  Audit done — {reset} mesh reset(s), "
        f"{refreshed} job(s) refreshed, {errors} error(s)"
    )


# ── Status snapshot ────────────────────────────────────────────────────────────

def _count_cases(generator: "OpenFOAMCaseGenerator") -> dict[str, int]:
    counts = dict(ready=0, meshed=0, running=0, complete=0, failed=0, other=0)
    for case_dir in CASES_DIR.iterdir():
        if not case_dir.is_dir():
            continue
        status = generator.get_status(case_dir)
        if not status:
            continue
        mesh_st    = (status.get("mesh_status") or "NOT_RUN").upper()
        job_st     = (status.get("job_status") or "").upper()
        submitted  = bool(status.get("submitted"))

        if job_st == "COMPLETED":
            counts["complete"] += 1
        elif submitted and job_st not in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"):
            counts["running"] += 1
        elif mesh_st == "DONE" and not submitted:
            counts["meshed"] += 1
        elif mesh_st == "NOT_RUN":
            counts["ready"] += 1
        elif job_st in ("FAILED", "CANCELLED", "TIMEOUT") or mesh_st in ("FAILED", "ERROR"):
            counts["failed"] += 1
        else:
            counts["other"] += 1
    return counts


def print_status(generator: "OpenFOAMCaseGenerator") -> dict[str, int]:
    counts = _count_cases(generator)
    total  = sum(counts.values())
    _log(
        f"Status: total={total}  ready={counts['ready']}  meshed={counts['meshed']}  "
        f"running={counts['running']}  complete={counts['complete']}  "
        f"failed={counts['failed']}"
    )
    return counts


# ── Main loop ──────────────────────────────────────────────────────────────────

def run_loop(
    generator: "OpenFOAMCaseGenerator",
    job_threshold: int,
    low_water_mark: int,
    mesh_batch: int,
    setup_batch: int,
    check_interval: int,
    dry_run: bool,
    mesh_workers: int,
) -> None:
    account      = generator.hpc_defaults.get("account", "")
    cluster_host = generator.cluster_host

    _log(
        f"Loop started — job_threshold={job_threshold}, mesh_workers={mesh_workers}, "
        f"mesh_batch={mesh_batch}, check_interval={check_interval}s"
        + ("  [DRY RUN]" if dry_run else "")
    )

    while True:
        # ── 1. Count cluster jobs and determine available submission slots ────
        running_jobs = count_cluster_jobs(cluster_host, account)
        if running_jobs is None:
            _log("⚠  Cluster unreachable — skipping submission this cycle")
            slots = 0
        else:
            slots = max(0, job_threshold - running_jobs)
            _log(f"Cluster: {running_jobs} job(s) running, {slots} slot(s) free")

        # ── 2. Submit meshed cases into available slots ────────────────────────
        if slots > 0:
            ready = generator.list_ready_cases()[:slots]
            if ready:
                _log(f"Submitting {len(ready)} case(s)…")
                for case_path in ready:
                    _log(f"  → {Path(case_path).name}")
                    if not dry_run:
                        try:
                            generator.copy_and_submit(case_path)
                        except Exception as exc:
                            _log(f"    ✗ {exc}")
                slots -= len(ready)

        # ── 3. Mesh pending case dirs ──────────────────────────────────────────
        unmeshed = generator.list_cases_by_status(mesh_status=MeshStatus.NOT_RUN)
        if unmeshed:
            batch = unmeshed[:mesh_batch]
            _log(f"Meshing {len(batch)} case(s) ({len(unmeshed)} total pending)…")
            if not dry_run:
                generator.mesh_cases_parallel(batch, n_workers=mesh_workers)
            else:
                for p in batch:
                    _log(f"  [dry-run] would mesh {Path(p).name}")

        # ── 3b. Immediately submit newly-meshed cases into remaining slots ─────
        if slots > 0:
            newly_ready = generator.list_ready_cases()[:slots]
            if newly_ready:
                _log(f"Submitting {len(newly_ready)} newly-meshed case(s)…")
                for case_path in newly_ready:
                    _log(f"  → {Path(case_path).name}")
                    if not dry_run:
                        try:
                            generator.copy_and_submit(case_path)
                        except Exception as exc:
                            _log(f"    ✗ {exc}")

        # ── 4. Set up new case dirs when the queue runs low ───────────────────
        unmeshed_now = generator.list_cases_by_status(mesh_status=MeshStatus.NOT_RUN)
        if len(unmeshed_now) < low_water_mark:
            _log(
                f"Unmeshed queue ({len(unmeshed_now)}) below low-water mark "
                f"({low_water_mark}) — setting up new cases…"
            )
            created = setup_pending_cases(generator, dry_run, setup_batch)
            if not created:
                _log("  No new inputs available in Data/")

        # ── 5. Decide whether to continue or exit ─────────────────────────────
        counts = print_status(generator)
        no_local_work = counts["ready"] == 0 and counts["meshed"] == 0

        # Check for inputs in Data/ not yet in a case dir
        sig_to_num, _ = _load_known_signatures(generator)
        pending_inputs = [
            i for i in generator.find_cases()
            if _input_signature(i) not in sig_to_num
        ]

        if no_local_work and not pending_inputs:
            if counts["running"] > 0:
                _log(
                    f"All local work done. {counts['running']} job(s) still on cluster."
                    "  Use status_archive.ipynb to monitor."
                )
            elif counts["failed"] > 0:
                _log(
                    f"Pipeline complete — all cases submitted. "
                    f"{counts['failed']} case(s) failed; inspect manually."
                )
            else:
                _log("Pipeline complete. All cases submitted and completed.")
            break

        _log(f"Sleeping {check_interval}s…\n")
        time.sleep(check_interval)


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run",      action="store_true",
                        help="Show planned actions without making any changes")
    parser.add_argument("--audit-only",   action="store_true",
                        help="Run startup audit (refresh job statuses) then exit")
    parser.add_argument("--status",       action="store_true",
                        help="Print current pipeline counts then exit")
    parser.add_argument("--job-threshold", type=int, default=None,
                        help="Override max concurrent cluster jobs from config")
    args = parser.parse_args()

    generator = OpenFOAMCaseGenerator(
        template_path=str(TEMPLATE_PATH),
        input_dir=str(INPUT_DATA_DIR),
        output_dir=str(CASES_DIR),
        cluster_path=CLUSTER_PATH,
        config_path=str(CONFIG_PATH),
    )

    with open(ORCH_CONFIG_PATH) as fh:
        orch = yaml.safe_load(fh) or {}
    job_threshold  = orch.get("job_threshold", 15) if args.job_threshold is None else args.job_threshold
    low_water_mark = orch.get("low_water_mark", 5)
    setup_batch    = orch.get("setup_batch", 10)
    mesh_batch     = orch.get("mesh_batch", 8)
    check_interval = orch.get("check_interval_seconds", 60)
    mesh_workers   = generator.parallel_defaults.get("mesh_workers", 2)

    _log(
        f"CFD Pipeline Orchestrator"
        + ("  [DRY RUN]" if args.dry_run else "")
        + ("  [AUDIT ONLY]" if args.audit_only else "")
    )
    _log(
        f"Config: job_threshold={job_threshold}, mesh_workers={mesh_workers}, "
        f"mesh_batch={mesh_batch}, setup_batch={setup_batch}, "
        f"check_interval={check_interval}s"
    )

    if args.status:
        print_status(generator)
        return

    run_audit(generator, dry_run=args.dry_run)

    if args.audit_only:
        print_status(generator)
        return

    run_loop(
        generator=generator,
        job_threshold=job_threshold,
        low_water_mark=low_water_mark,
        mesh_batch=mesh_batch,
        setup_batch=setup_batch,
        check_interval=check_interval,
        dry_run=args.dry_run,
        mesh_workers=mesh_workers,
    )


if __name__ == "__main__":
    main()
