#!/usr/bin/env python3
"""
Migrate existing case_status.json files into the SQLite registry.

Reads every case_status.json under openFoamCases/, detects whether bulk
solution data is local or on an archive drive, and upserts one row per case.
JSON files are never modified.

Usage
-----
    # dry run first — no DB written
    python state/migrate.py --dry-run

    # real run, external drive mounted at /mnt/d/CFD_dataset
    python state/migrate.py --archive-root /mnt/d/CFD_dataset

    # also mark which cases have been post-processed (fields.npz exists)
    python state/migrate.py --archive-root /mnt/d/CFD_dataset --npz-root /path/to/dataset
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from state.registry import DEFAULT_DB, export_csv, open_registry, upsert_case

CASES_DIR = REPO_ROOT / "openFoamCases"


def _parse_case_name(name: str) -> tuple[str | None, float | None]:
    terrain = re.search(r"(terrain_\d+)", name)
    rotation = re.search(r"_(\d+)deg$", name)
    return (
        terrain.group(1) if terrain else None,
        float(rotation.group(1)) if rotation else None,
    )


def _find_solution_dir(
    case_dir: Path, last_timestep: int | None, archive_root: Path | None
) -> tuple[str | None, bool]:
    """Return (path_str, is_archived).  Checks local first, then archive."""
    if not last_timestep:  # None or 0 (failed case with no solver output)
        return None, False
    local = case_dir / str(last_timestep)
    if local.exists():
        return str(local), False
    if archive_root:
        remote = archive_root / case_dir.name / str(last_timestep)
        if remote.exists():
            return str(remote), True
    return None, False


def _find_npz(case_name: str, npz_root: Path | None) -> str | None:
    if npz_root is None:
        return None
    candidate = npz_root / case_name / "fields.npz"
    return str(candidate) if candidate.exists() else None


def migrate(
    cases_dir: Path,
    archive_root: Path | None,
    npz_root: Path | None,
    dry_run: bool,
) -> None:
    status_files = sorted(cases_dir.rglob("case_status.json"))
    if not status_files:
        print(f"No case_status.json files found under {cases_dir}")
        return

    print(f"Found {len(status_files)} case(s)")
    if dry_run:
        print("DRY RUN — no changes written\n")
    else:
        print(f"Writing to {DEFAULT_DB}\n")

    conn = None if dry_run else open_registry(DEFAULT_DB)
    ok = errors = 0

    for status_file in status_files:
        case_dir = status_file.parent
        case_name = case_dir.name

        try:
            with open(status_file) as fh:
                status = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  ✗ {case_name}: {exc}")
            errors += 1
            continue

        terrain_id, rotation_deg = _parse_case_name(case_name)
        last_ts = status.get("last_fetched_timestep")
        solution_dir, is_archived = _find_solution_dir(case_dir, last_ts, archive_root)
        npz_path = _find_npz(case_name, npz_root)

        fields = {
            "terrain_id"            : terrain_id,
            "rotation_deg"          : rotation_deg,
            "mesh_status"           : status.get("mesh_status"),
            "mesh_ok"               : int(status["mesh_ok"]) if status.get("mesh_ok") is not None else None,
            "copied_to_hpc"         : int(status["copied_to_hpc"]) if status.get("copied_to_hpc") is not None else None,
            "submitted"             : int(status["submitted"]) if status.get("submitted") is not None else None,
            "job_id"                : status.get("job_id"),
            "job_status"            : status.get("job_status"),
            "results_fetched"       : int(status["results_fetched"]) if status.get("results_fetched") is not None else None,
            "last_fetched_timestep" : last_ts,
            "last_checked"          : status.get("last_checked"),
            "case_dir"              : str(case_dir),
            "solution_dir"          : solution_dir,
            "npz_path"              : npz_path,
            "archived"              : int(is_archived),
            "archive_root"          : str(archive_root) if is_archived and archive_root else None,
            "postprocessed"         : int(npz_path is not None),
        }

        tags = []
        if is_archived:
            tags.append("archived")
        if solution_dir:
            tags.append(f"sol={Path(solution_dir).name}")
        else:
            tags.append("no-solution")
        if npz_path:
            tags.append("postprocessed")

        label = f"  {'○' if dry_run else '✓'} {case_name}  [{', '.join(tags)}]"

        if dry_run:
            print(label)
        else:
            try:
                upsert_case(conn, case_name, **fields)
                print(label)
                ok += 1
            except Exception as exc:
                print(f"  ✗ {case_name}: insert failed: {exc}")
                errors += 1

    if not dry_run:
        csv_path = DEFAULT_DB.parent / "pipeline_registry.csv"
        export_csv(conn, csv_path)
        conn.close()
        print(f"\n{ok} inserted/updated, {errors} errors")
        print(f"Registry : {DEFAULT_DB}")
        print(f"CSV view : {csv_path}")
    else:
        print(f"\nDry run complete — no changes written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Migrate case JSON files into SQLite registry.")
    ap.add_argument("--cases-dir", type=Path, default=CASES_DIR,
                    help=f"openFoamCases directory (default: {CASES_DIR})")
    ap.add_argument("--archive-root", type=Path, default=None,
                    help="Root of external drive, e.g. /mnt/d/CFD_dataset")
    ap.add_argument("--npz-root", type=Path, default=None,
                    help="Root of batch_process_npz output (dataset/) to detect postprocessed cases")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print what would be inserted without writing the DB")
    args = ap.parse_args()
    migrate(args.cases_dir, args.archive_root, args.npz_root, args.dry_run)
