#!/usr/bin/env python3
"""Generate LR (4x) mesh + inlet inputs for the HR partner cases in state/lr_runlist.csv.

Per case: terrain_mesh (lr-patches) with configs/terrain_config_lr.yaml, the HR
partner's rotation and domain height (domain_height_override = HR domain_height_m,
first_cell_height = 0.04*H/49), then abl_bc_generator for the inlet. Run-list rows
with old_boundary=1 (HR partner meshed with terrain_mesh 1.0.0) use
boundary_treatment: legacy with the HR partner's own boundary settings. Rasters are
read from the HR Data tree (read-only); output goes to a separate LR tree:

    <out>/terrain_<id>/rotatedTerrain_<rot>_deg/   (picked up by orchestrator_lr.py)

Each case is built in a .tmp dir and renamed when complete, so a crash never
leaves a half-built input with a pipeline_metadata.json. Existing cases are skipped.

    python generateInputs_lr.py --cases case_00001_... case_00002_...
    python generateInputs_lr.py --all --workers 6
"""
import argparse
import copy
import csv
import json
import os
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

REPO = Path(__file__).resolve().parent
TM_LR = Path("/home/sourav/1_CFD_Dataset/terrain_following_mesh_generator_lr")   # branch lr-patches
sys.path.insert(0, str(TM_LR))
sys.path.insert(0, str(REPO))

import terrain_mesh as tm                                     # noqa: E402
from abl_bc_generator import generate_inlet_data_workflow     # noqa: E402
from generateInputs import load_abl_config                    # noqa: E402

assert Path(tm.__file__).resolve().is_relative_to(TM_LR), f"wrong terrain_mesh: {tm.__file__}"

RUNLIST = REPO / "state" / "lr_runlist.csv"
TERRAIN_CONFIG = REPO / "configs" / "terrain_config_lr.yaml"
ABL_CONFIG = REPO / "configs" / "abl_bc_config.yaml"
BC_TEMPLATE = REPO / "configs" / "openfoam_template" / "0"
OUT_ROOT = Path("/mnt/d/CFD_dataset_LR/Data")
HR_META = Path("/mnt/d/CFD_dataset_LR/hr_cluster_meta/cases")   # HR pipeline_metadata.json (cluster copies)
LEGACY_BOUNDARY_KEYS = ("aoi_fraction", "boundary_mode", "flat_boundary_thickness_fraction",
                        "enabled_boundaries", "smoothing_method", "kernel_progression",
                        "base_kernel_size", "max_kernel_size", "progression_rate",
                        "boundary_flatness_mode", "uniform_elevation")


def _git_rev(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _read_z0_eff(info_file):
    for line in Path(info_file).read_text().splitlines():
        if line.startswith("z0_eff_atInlet="):
            return float(line.split("=", 1)[1])
    return None


def _pin_z0_eff(info_file, value):
    lines = [f"z0_eff_atInlet={value:.6f}" if l.startswith("z0_eff_atInlet=") else l
             for l in Path(info_file).read_text().splitlines()]
    Path(info_file).write_text("\n".join(lines) + "\n")


def legacy_boundary(hr_case):
    """The HR partner's 1.0.0 boundary settings, as a boundary_treatment: legacy block."""
    b = json.loads((HR_META / hr_case / "pipeline_metadata.json").read_text())["configurations"]["boundary"]
    return {"boundary_treatment": "legacy", **{k: b[k] for k in LEGACY_BOUNDARY_KEYS}}


def case_dir(row, out_root=OUT_ROOT):
    return out_root / f"terrain_{row['terrain_id']}" / f"rotatedTerrain_{int(row['rotation_deg']):03d}_deg"


def build_case(row, out_root=OUT_ROOT, pin_z0_hr=False):
    final = case_dir(row, out_root)
    if (final / "pipeline_metadata.json").exists():
        return row["case_name"], "exists", None
    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)            # leftover of an interrupted build (LR tree only)
    tmp.mkdir(parents=True)
    try:
        H = float(row["domain_height_m"])
        rot = int(row["rotation_deg"])
        cfg = yaml.safe_load(TERRAIN_CONFIG.read_text())
        cfg["terrain"]["rotation_deg"] = rot
        cfg["mesh"]["adjust_ceiling_for_terrain"] = False
        cfg["mesh"]["domain_height_override"] = H
        cfg["mesh"]["first_cell_height"] = float(row["first_cell_height_m"])
        legacy = row.get("old_boundary") == "1"
        if legacy:
            cfg["boundary"] = legacy_boundary(row["hr_case"])
        cfg_path = tmp / "lr_terrain_config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

        res = tm.TerrainMeshPipeline().run(
            dem_path=row["dem_path"], rmap_path=row["rmap_path"] or None,
            output_dir=str(tmp), **tm.load_config(str(cfg_path)))
        if abs(res["domain_height"] - H) > 1e-6:
            raise RuntimeError(f"domain height {res['domain_height']} != {H}")

        info = tmp / "0" / "include" / "inletFaceInfo.txt"
        z0_lr = _read_z0_eff(info)
        hr_info = Path(row["terrain_dir"]) / f"rotatedTerrain_{rot:03d}_deg" / "0" / "include" / "inletFaceInfo.txt"
        z0_hr = _read_z0_eff(hr_info) if hr_info.exists() else None
        if pin_z0_hr:
            if z0_hr is None:
                raise RuntimeError(f"--pin-z0-hr: no HR inletFaceInfo at {hr_info}")
            _pin_z0_eff(info, z0_hr)

        abl = load_abl_config(str(ABL_CONFIG))
        abl.atmospheric.wind_dir_met = float(rot)
        generate_inlet_data_workflow(str(tmp), abl, template_dir=str(BC_TEMPLATE))

        (tmp / "lr_inputs.json").write_text(json.dumps({
            "hr_case": row["hr_case"],
            "domain_height_m": H,
            "first_cell_height_m": float(row["first_cell_height_m"]),
            "rotation_deg": rot,
            "z0_eff_inlet_lr_own": z0_lr,
            "z0_eff_inlet_hr": z0_hr,
            "z0_eff_inlet_used": z0_hr if pin_z0_hr else z0_lr,
            "u_star": float(abl.atmospheric.u_star),
            "boundary_treatment": "legacy" if legacy else "smooth_step",
            "roughness_smoothing_space": cfg["terrain"].get("roughness_smoothing_space", "linear"),
            "terrain_mesh_rev": _git_rev(TM_LR),
            "cfd_dataset_4x_rev": _git_rev(REPO),
        }, indent=2))
        tmp.rename(final)
        return row["case_name"], "built", None
    except Exception:
        return row["case_name"], "failed", traceback.format_exc()
    finally:
        plt.close("all")   # abl_bc_generator's 300-dpi inlet plot is never closed (~0.3-0.4 GB/case leak)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--cases", nargs="+", help="HR/LR case names from the run list")
    sel.add_argument("--all", action="store_true")
    ap.add_argument("--runlist", type=Path, default=RUNLIST)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pin-z0-hr", action="store_true",
                    help="use the HR partner's inlet z0_eff (default: LR's own, from the sigma=4 roughness)")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.runlist)))
    if a.cases:
        by_name = {r["case_name"]: r for r in rows}
        missing = [c for c in a.cases if c not in by_name]
        if missing:
            raise SystemExit(f"not in run list: {missing}")
        rows = [by_name[c] for c in a.cases]

    n_existing = len(rows)
    rows = [r for r in rows if not (case_dir(r, a.out) / "pipeline_metadata.json").exists()]
    n_existing -= len(rows)
    print(f"{n_existing} cases already built, {len(rows)} to build", flush=True)

    if a.workers > 1:
        # no max_tasks_per_child: on Python 3.12 the pool hung once workers retired
        with ProcessPoolExecutor(a.workers) as ex:
            results = list(ex.map(build_case, rows, [a.out] * len(rows), [a.pin_z0_hr] * len(rows)))
    else:
        results = [build_case(r, a.out, a.pin_z0_hr) for r in rows]

    n_fail = 0
    for name, status, err in results:
        print(f"{status:7s} {name}")
        if err:
            n_fail += 1
            print(err)
    print(f"{len(results)} cases: {sum(s == 'built' for _, s, _ in results)} built, "
          f"{n_existing} existed, {n_fail} failed")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
