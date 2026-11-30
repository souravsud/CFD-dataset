#!/usr/bin/env python3
"""Phase 3 checks: LR case vs its HR partner. Prints PASS/FAIL per check.

    python verify_lr_pairs.py LR_CASE_DIR [LR_CASE_DIR ...]
        [--hr-meta /mnt/d/CFD_dataset_LR/hr_cluster_meta/cases]
        [--hr-data /mnt/d/CFD_dataset/Data]          (HR maps/terrain_map.npz, read-only)
        [--lr-npz DIR/data] [--hr-npz DIR/data]      (post-processed maps.npz/fields.npz)
        [--ranks 128] [--n-cases 1342]

Checks (inputs side need only the LR case dir; run side needs log.simpleFoam):
  geometry   LR domain height == HR domain_height_m (0.1 m), first layer == 0.04*H/49,
             checkMesh zmax == H
  rotation   identical
  aoi        LR AoI vertices (20..95) vs HR AoI vertices (30..330 step 4): x/y offset,
             elevation RMS/max diff, correlation (> 0.99), best index shift == 0
  npz        LR 75x75xNk vs HR 300x300x64 and same AoI corners (crop indices + vertex corners)
  run        converged, last iteration, wall time, core-hours -> cost for n-cases
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

LR_AOI = (20, 96)          # vertex index range of the 75-cell AoI on the 116 grid
HR_AOI = (30, 331)         # vertex index range of the 300-cell AoI on the 361 grid


def _status(ok):
    return "PASS" if ok else "FAIL"


def _inlet_param(case, key):
    f = case / "0" / "include" / "inletFaceInfo.txt"
    for line in f.read_text().splitlines():
        if line.startswith(key + "="):
            return float(line.split("=", 1)[1])
    return None


def check_geometry(case, hr_meta, out):
    lr_meta = json.loads((case / "pipeline_metadata.json").read_text())
    H_hr = float(hr_meta["configurations"]["mesh"]["domain_height_m"])
    H_lr = float(lr_meta["configurations"]["mesh"]["domain_height_m"])
    f_lr = _inlet_param(case, "first_cell_height")
    f_want = 0.04 * H_hr / 49
    ok = abs(H_lr - H_hr) <= 0.1 and f_lr is not None and abs(f_lr - f_want) < 1e-6
    msg = f"H lr {H_lr:.3f} hr {H_hr:.3f}; first layer {f_lr} vs 0.04H/49 {f_want:.6f}"
    cm = case / "log.checkMesh"
    if cm.exists():
        m = re.search(r"bounding box \(.*?\) \(\S+ \S+ (\S+)\)", cm.read_text())
        if m:
            zmax = float(m.group(1))
            ok &= abs(zmax - H_hr) <= max(0.1, 1e-5 * H_hr)   # checkMesh prints 6 sig. digits
            msg += f"; checkMesh zmax {zmax}"
    out.append(("geometry", ok, msg))
    rot_lr = lr_meta["configurations"]["terrain"]["rotation_deg"]
    rot_hr = hr_meta["configurations"]["terrain"]["rotation_deg"]
    out.append(("rotation", int(rot_lr) == int(rot_hr), f"lr {rot_lr} hr {rot_hr}"))


def check_aoi(case, hr_map_path, out):
    lr = np.load(case / "maps" / "terrain_map.npz")
    hr = np.load(hr_map_path)
    sl_lr = slice(*LR_AOI)
    sl_hr = slice(HR_AOI[0], HR_AOI[1], 4)
    xl, yl, zl = (lr[k][sl_lr, sl_lr] for k in ("x", "y", "elevation"))
    xh, yh, zh = (hr[k][sl_hr, sl_hr] for k in ("x", "y", "elevation"))
    dxy = np.hypot(xl - xh, yl - yh)
    dz = zl - zh
    corr = float(np.corrcoef(zl.ravel(), zh.ravel())[0, 1])
    # best integer shift of the LR window against HR (detects shift/rotation errors)
    best, best_s = np.inf, None
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            zs = lr["elevation"][LR_AOI[0] + di:LR_AOI[1] + di, LR_AOI[0] + dj:LR_AOI[1] + dj]
            r = float(np.sqrt(np.mean((zs - zh) ** 2)))
            if r < best:
                best, best_s = r, (di, dj)
    corners_lr = [(float(lr["x"][i, j]), float(lr["y"][i, j])) for i in (20, 95) for j in (20, 95)]
    corners_hr = [(float(hr["x"][i, j]), float(hr["y"][i, j])) for i in (30, 330) for j in (30, 330)]
    corner_off = max(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(corners_lr, corners_hr))
    ok = dxy.max() < 1.0 and corr > 0.99 and best_s == (0, 0)
    out.append(("aoi", ok, f"xy offset max {dxy.max():.3f} m; dz RMS {np.sqrt(np.mean(dz**2)):.2f} m, "
                           f"max |dz| {np.abs(dz).max():.1f} m, mean {dz.mean():+.2f} m; corr {corr:.4f}; "
                           f"best shift {best_s}; AoI corner offset {corner_off:.3f} m"))


def _npz_meta(d):
    m = np.load(Path(d) / "maps.npz")
    f = np.load(Path(d) / "fields.npz")
    return json.loads(str(m["metadata"])), {k: f[k].shape for k in f.files}


def check_npz(name, hr_name, lr_npz, hr_npz, out):
    if not (lr_npz and hr_npz):
        return
    if not (Path(lr_npz) / name / "maps.npz").exists():
        out.append(("npz", False, f"no LR npz in {lr_npz} (post-processed yet?)"))
        return
    lm, ls = _npz_meta(Path(lr_npz) / name)
    if not (Path(hr_npz) / hr_name / "maps.npz").exists():
        # HR npz not produced for every case: check LR against HR's fixed layout only
        ok = ls["Ux"][:2] == (75, 75) and (lm["crop_i_start"], lm["crop_i_end"]) == (20, 95)
        out.append(("npz", ok, f"LR {ls['Ux']}, crop {lm['crop_i_start']}:{lm['crop_i_end']} "
                               f"(LR only: no HR npz for {hr_name})"))
        return
    hm, hs = _npz_meta(Path(hr_npz) / hr_name)
    shape_ok = ls["Ux"][:2] == (75, 75) and hs["Ux"] == (300, 300, 64)
    crop_ok = (lm["crop_i_start"], lm["crop_i_end"]) == (20, 95) and (hm["crop_i_start"], hm["crop_i_end"]) == (30, 330)
    out.append(("npz", shape_ok and crop_ok,
                f"LR {ls['Ux']} HR {hs['Ux']}; crops LR {lm['crop_i_start']}:{lm['crop_i_end']} "
                f"HR {hm['crop_i_start']}:{hm['crop_i_end']}"))


def check_run(case, ranks, n_cases, out):
    log = case / "log.simpleFoam"
    if not log.exists():
        return None
    txt = log.read_text(errors="ignore")
    its = re.findall(r"^Time = (\d+)", txt, re.M)
    clock = re.findall(r"ClockTime = ([\d.]+) s", txt)
    conv = "SIMPLE solution converged" in txt
    last = int(its[-1]) if its else -1
    wall = float(clock[-1]) if clock else float("nan")
    ch = wall * ranks / 3600
    out.append(("run", True, f"converged {conv}; iterations {last}; wall {wall/60:.1f} min; "
                             f"{ch:.1f} core-h -> x{n_cases} = {ch*n_cases:,.0f} core-h"))
    return ch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="+", type=Path)
    ap.add_argument("--hr-meta", type=Path, default=Path("/mnt/d/CFD_dataset_LR/hr_cluster_meta/cases"))
    ap.add_argument("--hr-data", type=Path, default=Path("/mnt/d/CFD_dataset/Data"))
    ap.add_argument("--lr-npz")
    ap.add_argument("--hr-npz")
    ap.add_argument("--ranks", type=int, default=128)
    ap.add_argument("--n-cases", type=int, default=1342)
    a = ap.parse_args()

    all_ok, costs = True, []
    for case in a.cases:
        li = json.loads((case / "lr_inputs.json").read_text())
        hr_case = li["hr_case"]
        hr_meta = json.loads((a.hr_meta / hr_case / "pipeline_metadata.json").read_text())
        m = re.match(r"^case_\d+_terrain_(.+)_(\d{3})deg$", hr_case)
        hr_map = a.hr_data / f"terrain_{m.group(1)}" / f"rotatedTerrain_{m.group(2)}_deg" / "maps" / "terrain_map.npz"
        out = []
        check_geometry(case, hr_meta, out)
        check_aoi(case, hr_map, out)
        check_npz(case.name, hr_case, a.lr_npz, a.hr_npz, out)
        ch = check_run(case, a.ranks, a.n_cases, out)
        if ch is not None:
            costs.append(ch)
        print(f"== {case.name}  (HR {hr_case}, terrain_mesh {hr_meta['software']['version']})")
        for name, ok, msg in out:
            print(f"   {_status(ok)}  {name:9s} {msg}")
            all_ok &= ok
    if costs:
        mean = float(np.mean(costs))
        print(f"\nmean {mean:.1f} core-h/case -> {mean*a.n_cases:,.0f} core-h for {a.n_cases} cases")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
