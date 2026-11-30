#!/usr/bin/env python3
"""LR (4x) pipeline orchestrator: orchestrator.py (verbatim HR copy) with LR settings.

Differences from HR, everything else (loop, audit, submission) is orchestrator.py:
  - inputs   /mnt/d/CFD_dataset_LR/Data          (generateInputs_lr.py)
  - cases    /mnt/d/CFD_dataset_LR/openFoamCases
  - cluster  /projects/F202511947CPCAA2/2_CFD_Dataset_LR
  - configs  configs/taskmanager_config_lr.yaml (128 ranks, 02:00:00 walltime),
             configs/orchestrator_config_lr.yaml (300 s poll)
  - registry state/pipeline_lr.db
  - template configs/openfoam_template_lr: sbatch --no-requeue; Allrun reruns the
    solve if log.simpleFoam exists but its last time was never written
  - case numbers: the HR partner's number for the same (terrain, rotation),
    from state/lr_runlist.csv (inputs not in the run list are never set up);
    pending cases are set up in run-list order
  - checkMesh gate: non-orthogonality max > 75 deg is flagged, > 85 deg fails
  - endTime per case = the HR partner's endTime (run-list column hr_end_time)
  - disk: after a successful sbatch the local constant/polyMesh is deleted
    (LR tree only; logged to state/polymesh_deletions.log). The cluster keeps
    its copy; case_status.json keeps tracking the job.

Run with OpenFOAM sourced (local meshing runs Allrun with RUN_STAGE=mesh):
    python orchestrator_lr.py --dry-run | --status | (no args: continuous)
"""
import csv
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

import orchestrator as orch                       # noqa: E402
from taskmanager import MeshStatus, OpenFOAMCaseGenerator   # noqa: E402

LR_ROOT = Path("/mnt/d/CFD_dataset_LR")
RUNLIST = REPO / "state" / "lr_runlist.csv"
POLYMESH_LOG = REPO / "state" / "polymesh_deletions.log"

NONORTHO_FLAG = 75.0
NONORTHO_FAIL = 85.0

orch.INPUT_DATA_DIR = LR_ROOT / "Data"
orch.CASES_DIR = LR_ROOT / "openFoamCases"
orch.CLUSTER_PATH = "/projects/F202511947CPCAA2/2_CFD_Dataset_LR"
orch.TEMPLATE_PATH = REPO / "configs" / "openfoam_template_lr"
orch.CONFIG_PATH = REPO / "configs" / "taskmanager_config_lr.yaml"
orch.ORCH_CONFIG_PATH = REPO / "configs" / "orchestrator_config_lr.yaml"
orch.REGISTRY_DB = REPO / "state" / "pipeline_lr.db"


def nonortho_max(case_path):
    log = Path(case_path) / "log.checkMesh"
    if not log.exists():
        return None
    m = re.search(r"Mesh non-orthogonality Max:\s*([\d.]+)", log.read_text(errors="ignore"))
    return float(m.group(1)) if m else None


class LRCaseGenerator(OpenFOAMCaseGenerator):
    """HR case generator plus a non-orthogonality gate on the checkMesh step;
    case lists (meshing / submission order) follow the run list, not the case number."""

    def list_cases_by_status(self, mesh_status=None, submitted=None):
        cases = super().list_cases_by_status(mesh_status=mesh_status, submitted=submitted)
        pos = _runlist_positions()
        return sorted(cases, key=lambda c: (pos.get(_case_num(c), len(pos)), Path(c).name))

    def mesh_case(self, case_path):
        ok = super().mesh_case(case_path)
        nmax = nonortho_max(case_path)
        if nmax is None:
            return ok
        gate = "fail" if nmax > NONORTHO_FAIL else "flag" if nmax > NONORTHO_FLAG else "ok"
        updates = {"nonortho_max": nmax, "nonortho_gate": gate}
        if ok and gate == "fail":
            print(f"[MESH FAILED] {Path(case_path).name}: non-orthogonality {nmax:.1f} > {NONORTHO_FAIL}")
            updates.update(mesh_status=MeshStatus.FAILED, mesh_ok=False)
            ok = False
        elif gate == "flag":
            print(f"[MESH FLAG] {Path(case_path).name}: non-orthogonality {nmax:.1f} > {NONORTHO_FLAG}")
        self.update_status(case_path, updates)
        return ok

    def setup_case(self, case_info):
        """HR setup_case with this case's endTime (the HR partner's) in controlDict."""
        end_time = case_info.get("_hr_end_time")
        default = self.openfoam_defaults["end_time"]
        if end_time:
            self.openfoam_defaults["end_time"] = int(end_time)
        try:
            return super().setup_case(case_info)
        finally:
            self.openfoam_defaults["end_time"] = default

    def copy_and_submit(self, case):
        """HR copy_and_submit, then free local disk: once sbatch has returned a job
        id, delete the local constant/polyMesh (the cluster has its own copy)."""
        super().copy_and_submit(case)
        status = self.get_status(case) or {}
        if status.get("submitted") and status.get("job_id"):
            delete_local_polymesh(case, status["job_id"])


def delete_local_polymesh(case_path, job_id):
    """Remove <case>/constant/polyMesh of a submitted case. LR cases dir only."""
    case_path = Path(case_path).resolve()
    if case_path.parent != orch.CASES_DIR.resolve():
        raise RuntimeError(f"refusing to delete outside {orch.CASES_DIR}: {case_path}")
    mesh = case_path / "constant" / "polyMesh"
    if not mesh.is_dir():
        return False
    shutil.rmtree(mesh)
    line = f"{datetime.now().isoformat(timespec='seconds')} deleted {mesh} (job {job_id})"
    print(f"[POLYMESH DELETED] {case_path.name} (job {job_id})")
    with open(POLYMESH_LOG, "a") as fh:
        fh.write(line + "\n")
    return True


def _case_num(case_path):
    m = re.match(r"case_(\d+)", Path(case_path).name)
    return int(m.group(1)) if m else None


def _runlist_positions():
    """HR case number -> position in the run list."""
    with open(RUNLIST) as fh:
        return {int(r["case_num"]): pos for pos, r in enumerate(csv.DictReader(fh))}


def _hr_case_numbers():
    """(terrain_id, rotation) -> (HR case number, position in the run list, HR endTime)."""
    with open(RUNLIST) as fh:
        return {(r["terrain_id"], int(r["rotation_deg"])): (int(r["case_num"]), pos, int(r["hr_end_time"]))
                for pos, r in enumerate(csv.DictReader(fh))}


def setup_pending_cases(generator, dry_run, batch_size):
    """orchestrator.setup_pending_cases, but numbered by the HR partner case and
    set up in run-list order (new-boundary-treatment partners first)."""
    hr_num = _hr_case_numbers()
    template = generator.input_format["case_name_template"]
    sig_to_num, _ = orch._load_known_signatures(generator)

    pending = []
    for info in generator.find_cases():
        sig = orch._input_signature(info)
        if sig in sig_to_num:
            continue
        if sig not in hr_num:
            orch._log(f"  ⚠ {info['case_dir']} not in {RUNLIST.name} — skipped")
            continue
        info["case_num"], info["_runlist_pos"], info["_hr_end_time"] = hr_num[sig]
        pending.append(info)
    pending.sort(key=lambda i: i["_runlist_pos"])

    created = []
    for info in pending[:batch_size]:
        orch._log(f"  setup → {template.format(**info)}")
        if not dry_run:
            try:
                created.append(Path(generator.setup_case(info)))
            except Exception as exc:
                orch._log(f"    ✗ setup failed: {exc}")
    return created


orch.OpenFOAMCaseGenerator = LRCaseGenerator
orch.setup_pending_cases = setup_pending_cases


if __name__ == "__main__":
    if "--status" not in sys.argv and not os.environ.get("WM_PROJECT_DIR"):
        sys.exit("Source OpenFOAM first (local meshing runs Allrun): "
                 ". /usr/lib/openfoam/openfoam2512/etc/bashrc")
    orch.CASES_DIR.mkdir(parents=True, exist_ok=True)
    orch.main()
