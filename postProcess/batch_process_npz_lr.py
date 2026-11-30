#!/usr/bin/env python3
"""LR (4x) post-processing: batch_process_npz.py (verbatim HR copy) with LR defaults
and extra per-case metadata in maps.npz.

LR defaults:
    --nz 61               (1 terrain-normal + 34 bottom + 26 top levels)
    --aoi-cell-frac 0.17391   (20 buffer cells of 115 -> 75x75 AoI crop)
    --fixed-nk 48         (top cell centre 562 m for a 5000 m column, the smallest LR
                           crop that reaches HR's fixed_nk=64 top, 540 m; both scale
                           with the column height)

Extra metadata (HR keys are unchanged, so 'converged' keeps HR's lenient meaning):
    converged_residualControl, last_iteration     from log.simpleFoam
    logf_<field>_<last|medlog|slope|spread>        log_features.py (convcheck_20261015)
                                                   for Ux Uy Uz p k epsilon cont
    nonortho_max, nonortho_gate, job_id            from case_status.json (orchestrator_lr);
                                                   job_id from slurm-<id>.out if not there
    hr_case, first_cell_height_m, z0_eff_inlet_*, u_star   from lr_inputs.json

Without a LaTeX install (e.g. Deucalion) the diagnostic thumbnail is drawn with
matplotlib's default text and fonts instead of usetex + Computer Modern, which
would otherwise fail (no thumbnail) and flood the log with font warnings.

    python postProcess/batch_process_npz_lr.py /mnt/d/CFD_dataset_LR/openFoamCases -o /mnt/d/CFD_dataset_LR/dataset
    ... --exclude case_00051 case_00792     # skip cases still solving (resume picks them up later)
"""
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_process_npz as bp        # noqa: E402
import log_features as lf             # noqa: E402

LR_NZ = 61
LR_AOI_CELL_FRAC = 0.17391
LR_FIXED_NK = 48

_current = {}
_orig_process_single_case = bp.process_single_case
_orig_build_metadata = bp.build_metadata


def _num(v):
    v = float(v)
    return None if math.isnan(v) else v


def lr_metadata(case_path):
    case_path = Path(case_path)
    extra = {}
    row = lf.one_case(case_path)
    if row and "error" not in row:
        extra["converged_residualControl"] = bool(row["converged"])
        extra["last_iteration"] = int(row["last_iter"])
        extra["logf_window"] = int(row["n_window"])
        for f in lf.FIELDS + ("cont",):
            for s in ("last", "medlog", "slope", "spread"):
                extra[f"logf_{f}_{s}"] = _num(row[f"{f}_{s}"])
    elif row:
        extra["log_features_error"] = row["error"]

    status = case_path / "case_status.json"
    if status.exists():
        st = json.loads(status.read_text())
        for k in ("nonortho_max", "nonortho_gate", "job_id"):
            if k in st:
                extra[k] = st[k]
    if not extra.get("job_id"):
        # on the cluster case_status.json is the pre-sbatch copy; the job id is in slurm-<id>.out
        ids = sorted(f.name[6:-4] for f in case_path.glob("slurm-*.out"))
        if ids:
            extra["job_id"] = ids[-1]

    inputs = case_path / "lr_inputs.json"
    if inputs.exists():
        li = json.loads(inputs.read_text())
        for k in ("hr_case", "first_cell_height_m", "z0_eff_inlet_lr_own", "z0_eff_inlet_hr",
                  "z0_eff_inlet_used", "u_star", "terrain_mesh_rev"):
            if k in li:
                extra[k] = li[k]
    return extra


def process_single_case(case_path, *args, **kwargs):
    _current["case_path"] = case_path
    try:
        return _orig_process_single_case(case_path, *args, **kwargs)
    finally:
        _current.clear()


def build_metadata(*args, **kwargs):
    metadata = _orig_build_metadata(*args, **kwargs)
    if "case_path" in _current:
        metadata.update(lr_metadata(_current["case_path"]))
    return metadata


class _NoTexRcParams:
    """rcParams view whose update() drops LaTeX / Computer Modern settings."""
    _DROP = ("text.usetex", "font.family", "font.serif")

    def __init__(self, rc):
        self._rc = rc

    def update(self, values=(), **kw):
        self._rc.update({k: v for k, v in dict(values, **kw).items() if k not in self._DROP})

    def __getattr__(self, name):
        return getattr(self._rc, name)

    def __getitem__(self, key):
        return self._rc[key]

    def __setitem__(self, key, value):
        self._rc[key] = value


class _MplNoTex:
    """matplotlib module stand-in for batch_process_npz (only rcParams differs)."""

    def __init__(self, mpl):
        self._mpl = mpl
        self.rcParams = _NoTexRcParams(mpl.rcParams)

    def __getattr__(self, name):
        return getattr(self._mpl, name)


bp.process_single_case = process_single_case
bp.build_metadata = build_metadata
if shutil.which("latex") is None:
    bp.mpl = _MplNoTex(bp.mpl)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases_dir")
    ap.add_argument("--output", "-o", required=True)
    ap.add_argument("--z-max", type=float, default=500.0)
    ap.add_argument("--nz", type=int, default=LR_NZ)
    ap.add_argument("--aoi-cell-frac", type=float, default=LR_AOI_CELL_FRAC)
    ap.add_argument("--fixed-nk", type=int, default=LR_FIXED_NK, help="0 = use --z-max")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--exclude", nargs="+", default=[], metavar="CASE",
                    help="case dir names (or case_NNNNN prefixes) to leave out of this run, "
                         "e.g. cases still solving; a later run without them picks them up")
    a = ap.parse_args()
    if a.exclude:
        _discover = bp.discover_cases

        def discover_cases(cases_dir):
            keep, dropped = [], []
            for c in _discover(cases_dir):
                name = os.path.basename(c)
                (dropped if any(name.startswith(x) for x in a.exclude) else keep).append(c)
            print(f"--exclude: leaving out {len(dropped)} case(s): {[os.path.basename(c) for c in dropped]}")
            return keep
        bp.discover_cases = discover_cases
    bp.run_batch(cases_dir=a.cases_dir, output_dir=a.output, nz_total=a.nz, z_max_m=a.z_max,
                 aoi_cell_frac=a.aoi_cell_frac, fixed_nk=a.fixed_nk if a.fixed_nk > 0 else None,
                 dry_run=a.dry_run)


if __name__ == "__main__":
    main()
