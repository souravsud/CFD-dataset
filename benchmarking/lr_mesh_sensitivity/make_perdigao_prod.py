"""Perdigão LR cases built the way the production LR dataset was built.

B2sig (make_variants.py) predates two production changes: roughness smoothed in
log space, and LR boundary treatment matched to the HR partner (legacy for HR
cases meshed before terrain_mesh 1.1.0). The Perdigão HR reference
(Validation/baseline_Z0map) is such a case; its terrain is reproduced bit-exact
by boundary_treatment: legacy with its own settings.

    P_log   B2sig + log roughness smoothing (1.1.0 boundary, as B2sig)
    P_prod  P_log + legacy boundary = what generateInputs_lr.py builds for an
            old_boundary HR partner

Both go through generateInputs_lr.build_case (production code path: ceiling
override = HR domain height, first cell 0.04*H/49, inlet z0_eff pinned to HR).

    ~/miniconda3/envs/cfd_dataset/bin/python make_perdigao_prod.py P_log P_prod
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import generateInputs_lr as gi          # noqa: E402  (puts lr-patches terrain_mesh first)
import make_variants as mv              # noqa: E402

HR = mv.BASELINE
HR_H = 5071.0                            # HR domain_height_m (pipeline_metadata.json)
HR_BOUNDARY = {                          # HR baseline_Z0map boundary block (1.0.0 keys)
    "boundary_treatment": "legacy",
    "aoi_fraction": 0.3, "boundary_mode": "directional",
    "flat_boundary_thickness_fraction": 0.08, "enabled_boundaries": ["east", "west"],
    "smoothing_method": "mean", "kernel_progression": "exponential",
    "base_kernel_size": 4, "max_kernel_size": None, "progression_rate": 36,
    "boundary_flatness_mode": "blend_target", "uniform_elevation": None,
}
CASES = {"P_log": "0", "P_prod": "1"}    # old_boundary flag
N_PROCS = 10                             # 2 cores left for the HR redo pipeline's blockMesh


def build(name):
    final = mv.RUNS / name
    if final.exists():
        shutil.rmtree(final)
    stage = mv.RUNS / f"_build_{name}"
    if stage.exists():
        shutil.rmtree(stage)
    # build_case reads the HR inletFaceInfo from <terrain_dir>/rotatedTerrain_225_deg
    fake_hr = stage / "hr"
    fake_hr.mkdir(parents=True)
    (fake_hr / "rotatedTerrain_225_deg").symlink_to(HR)
    row = {
        "case_name": name, "hr_case": "baseline_Z0map", "terrain_id": "perdigao",
        "rotation_deg": str(mv.ROTATION_DEG), "domain_height_m": str(HR_H),
        "first_cell_height_m": str(0.04 * HR_H / 49), "old_boundary": CASES[name],
        "terrain_dir": str(fake_hr), "dem_path": str(mv.DEM), "rmap_path": str(mv.RMAP),
    }
    gi.legacy_boundary = lambda hr_case: dict(HR_BOUNDARY)
    _, status, err = gi.build_case(row, out_root=stage / "out", pin_z0_hr=True)
    if status != "built":
        raise SystemExit(f"{name}: {status}\n{err}")
    gi.case_dir(row, stage / "out").rename(final)
    shutil.rmtree(stage)
    mv.N_PROCS = N_PROCS
    mv.assemble_case(final)
    print(f"{name}: built {final}")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        build(n)
