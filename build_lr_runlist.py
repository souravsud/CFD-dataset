#!/usr/bin/env python3
"""Build the LR run list from what HR actually ran on the cluster.

Inputs (small files rsynced read-only from Deucalion, see overnight_report.md):
    <meta>/convcheck_20261015/{census,features,log_features}.csv
    <meta>/cases/<hr_case>/pipeline_metadata.json

One row per HR case with has_fields == 1, paired on (terrain_id, rotation_deg).
Rotation, domain height and input rasters come from the HR case's metadata,
never from generate_directions(). The LR case keeps the HR case number.

    python build_lr_runlist.py [--meta /mnt/d/CFD_dataset_LR/hr_cluster_meta]
                               [--hr-data /mnt/d/CFD_dataset/Data]
                               [--out state/lr_runlist.csv]
"""
import argparse
import csv
import json
import re
from pathlib import Path

FIRST_LAYER_FRAC = 0.04 / 49      # HR first terrain-normal layer / domain height

COLUMNS = [
    "case_num", "case_name", "hr_case", "terrain_id", "rotation_deg",
    "domain_height_m", "first_cell_height_m", "hr_min_elev_m", "hr_ceiling_excess_m", "doubled",
    "hr_tm_version", "hr_converged", "hr_last_iter", "hr_nonortho", "frac_water",
    "elev_std", "terrain_dir", "dem_path", "rmap_path",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", type=Path, default=Path("/mnt/d/CFD_dataset_LR/hr_cluster_meta"))
    ap.add_argument("--hr-data", type=Path, default=Path("/mnt/d/CFD_dataset/Data"))
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "state" / "lr_runlist.csv")
    a = ap.parse_args()

    cc = a.meta / "convcheck_20261015"
    census = {r["case"]: r for r in csv.DictReader(open(cc / "census.csv"))}
    feats = {r["case"]: r for r in csv.DictReader(open(cc / "features.csv"))}

    rows, problems = [], []
    for hr_case, c in sorted(census.items()):
        if c["has_fields"] != "1":
            continue
        m = re.match(r"^case_(\d+)_terrain_(.+)_(\d{3})deg$", hr_case)
        meta = json.loads((a.meta / "cases" / hr_case / "pipeline_metadata.json").read_text())
        cfg = meta["configurations"]
        rot = int(round(float(cfg["terrain"]["rotation_deg"])))
        if rot != int(m.group(3)):
            problems.append(f"{hr_case}: metadata rotation {rot} != name")
        terrain_id = m.group(2)
        tdir = a.hr_data / f"terrain_{terrain_id}"
        dem = tdir / meta["input_files"]["dem_filename"]
        rmap_name = meta["input_files"].get("roughness_filename")
        rmap = tdir / rmap_name if rmap_name else None   # HR ran without a roughness map
        for p in (dem, rmap):
            if p is not None and not p.exists():
                problems.append(f"{hr_case}: missing {p}")
        H = float(cfg["mesh"]["domain_height_m"])
        f = feats.get(hr_case, {})
        min_elev = float(cfg["mesh"]["min_terrain_elevation_m"])
        # Ceiling excess over the intended 5000 m (+ min elevation if >= 0). The
        # features.csv 'doubled' column is wrong for tiles with min_elev < 0.
        excess = H - (5000.0 + max(min_elev, 0.0))
        rows.append({
            "case_num": int(m.group(1)),
            "case_name": hr_case,           # LR case dir keeps the HR name
            "hr_case": hr_case,
            "terrain_id": terrain_id,
            "rotation_deg": rot,
            "domain_height_m": repr(H),
            "first_cell_height_m": repr(FIRST_LAYER_FRAC * H),
            "hr_min_elev_m": min_elev,
            "hr_ceiling_excess_m": round(excess, 3),
            "doubled": int(excess > 1.0),
            "hr_tm_version": meta["software"]["version"],
            "hr_converged": c["converged"],
            "hr_last_iter": c["last_iter"],
            "hr_nonortho": f.get("nonortho", ""),
            "frac_water": f.get("frac_water", ""),
            "elev_std": f.get("elev_std", ""),
            "terrain_dir": str(tdir),
            "dem_path": str(dem),
            "rmap_path": str(rmap) if rmap else "",
        })

    keys = [(r["terrain_id"], r["rotation_deg"]) for r in rows]
    if len(set(keys)) != len(keys):
        problems.append("duplicate (terrain_id, rotation_deg) pairs")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} cases")
    for p in problems:
        print("  !", p)
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
