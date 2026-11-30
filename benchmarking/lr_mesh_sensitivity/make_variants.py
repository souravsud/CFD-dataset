"""LR (120 m AoI) mesh sensitivity study — variant case generation.

Plain-script version of the deep-merge logic in grid_independence_test.ipynb.
Each variant is the current HR terrain config (CFD-dataset/configs) with
grid/mesh overrides, run through terrain_mesh + abl_bc_generator and assembled
into a runnable case.

Run with the cfd_dataset conda env (terrain_mesh >= 1.1.0): the variants use
the HR dataset's current boundary treatment (smooth-step blend, clamp_target).
The Validation/baseline_Z0map reference predates it (generator commit e379ca5),
so its buffer terrain differs from the variants'; the AoI terrain does not.

    python make_variants.py A1 A2 A3          # Group A (buffer grading)
    python make_variants.py B2 B3 --winner A1 # Group B on the Group A winner
    python make_variants.py HRcheck           # HR surface only, no case
"""
import copy
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml
from jinja2 import Template

import terrain_mesh as tm
from terrain_mesh.utils import create_blockMesh_spacing
from abl_bc_generator import (
    generate_inlet_data_workflow,
    ABLConfig,
    AtmosphericConfig,
    TurbulenceConfig,
    MeshConfig,
    OpenFOAMConfig,
)

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/sourav/1_CFD_Dataset")
BASELINE = ROOT / "Validation" / "baseline_Z0map"          # HR reference case
TERRAIN_DIR = ROOT / "fetchData" / "out" / "terrain_0001_N39_711_W007_735"
DEM = TERRAIN_DIR / "terrain_0001_glo_30_N39_711_W007_735_50km.tif"
RMAP = TERRAIN_DIR / "roughness_0001_worldcover_N39_711_W007_735_50km.tif"
BASE_CONFIG = ROOT / "CFD-dataset" / "configs" / "terrain_config.yaml"   # HR mesh + boundary
ABL_CONFIG = ROOT / "CFD-dataset" / "configs" / "abl_bc_config.yaml"   # HR BCs
TEMPLATE = HERE.parents[1] / "configs" / "openfoam_template"            # == HR template
RUNS = HERE / "runs"

ROTATION_DEG = 225
# Tower / pRefPoint taken from the HR baseline controlDict (domain centre).
TOWER_XY = (608450.3136074714, 4396468.146645667)
# Inlet effective roughness pinned to the HR baseline value so u_star is
# identical in every variant (otherwise it changes with the inlet face sampling).
Z0_EFF_HR = 0.117857
END_TIME = 15000
WRITE_INTERVAL = 5000
N_PROCS = 12

DOMAIN_M = 30000.0
AOI_CELLS = 75           # 9 km / 120 m
HR_Z_BOTTOM_FRAC = 0.04  # bottom block = 200 m of 5000 m
HR_Z_TOP_CELLS = 26
HR_Z_TOP_EXP = 180.0


def horizontal_grading(n_buffer: int, expansion: float):
    """3-block grading with exact cell fractions for n_buffer | 75 | n_buffer."""
    total = 2 * n_buffer + AOI_CELLS
    fb, fa = n_buffer / total, AOI_CELLS / total
    grading = [[0.35, fb, 1.0 / expansion], [0.30, fa, 1.0], [0.35, fb, expansion]]
    assert abs(sum(g[1] for g in grading) - 1.0) < 1e-6
    counts = np.round(np.array([fb, fa, fb]) * total).astype(int)
    assert list(counts) == [n_buffer, AOI_CELLS, n_buffer], counts
    return total + 1, grading      # nx is VERTICES


def hr_first_cell_fraction():
    """First-cell height / domain height exactly as terrain_mesh computes it for HR."""
    z = create_blockMesh_spacing(76, [(0.04, 0.658, 1.0), (0.96, 0.342, 180.0)])
    return z[1] - z[0]


def vertical_grading(n_levels: int, n_bottom: int):
    """z_grading with a stretched bottom block and an unchanged first cell.

    n_bottom counts the terrain-normal layer. The bottom-block expansion is
    solved so terrain_mesh's own first-cell formula returns the HR height.
    """
    cf = [n_bottom / n_levels, HR_Z_TOP_CELLS / n_levels]
    assert n_bottom + HR_Z_TOP_CELLS == n_levels
    target = hr_first_cell_fraction()

    def first(exp):
        z = create_blockMesh_spacing(
            n_levels, [(HR_Z_BOTTOM_FRAC, cf[0], exp), (1 - HR_Z_BOTTOM_FRAC, cf[1], HR_Z_TOP_EXP)]
        )
        return z[1] - z[0]

    lo, hi = 1.0 + 1e-5, 500.0
    for _ in range(200):               # first() decreases monotonically with exp
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if first(mid) > target else (lo, mid)
    exp = 0.5 * (lo + hi)
    if n_bottom == n_levels - HR_Z_TOP_CELLS and exp < 1.0 + 1e-3:
        # uniform bottom (B1 = HR layout): keep the HR top section unchanged
        return [[HR_Z_BOTTOM_FRAC, cf[0], exp], [1 - HR_Z_BOTTOM_FRAC, cf[1], HR_Z_TOP_EXP]]

    # Top section: same 26 cells and domain top, expansion solved so its first
    # cell = last bottom cell x bottom per-cell ratio (no size jump at the
    # interface). Both sections scale with the column, so solve with D = 1.
    def interface(top_exp):
        v = vertical_report({"total_z_cells": n_levels,
                             "z_grading": [[HR_Z_BOTTOM_FRAC, cf[0], exp],
                                           [1 - HR_Z_BOTTOM_FRAC, cf[1], top_exp]]}, 1.0)
        return v["top_first"] / (v["bottom_last"] * v["bottom_ratio"])

    lo, hi = 1.0 + 1e-5, 1e4
    for _ in range(200):               # interface() decreases monotonically with top_exp
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if interface(mid) > 1.0 else (lo, mid)
    return [[HR_Z_BOTTOM_FRAC, cf[0], exp], [1 - HR_Z_BOTTOM_FRAC, cf[1], 0.5 * (lo + hi)]]


def _grid(n_buffer, expansion):
    nx, g = horizontal_grading(n_buffer, expansion)
    return {"nx": nx, "ny": nx, "x_grading": g, "y_grading": copy.deepcopy(g)}


def _mesh(n_levels, n_bottom):
    return {"total_z_cells": n_levels, "z_grading": vertical_grading(n_levels, n_bottom)}


def variants(group_a_winner=None):
    v = {
        "HRcheck": {},
        "A1": {"grid": _grid(20, 11.4)},
        "A2": {"grid": _grid(15, 20.0)},
        "A3": {"grid": _grid(28, 6.0)},
    }
    if group_a_winner:
        base = v[group_a_winner]
        v["B2"] = {**base, "mesh": _mesh(61, 35)}
        v["B3"] = {**base, "mesh": _mesh(51, 25)}
    # LR terrain sampling: Gaussian sigma ~ 120 m box average (in raster px).
    sig = {"terrain": {"smoothing_sigma": 1.2, "roughness_smoothing_sigma": 4.0}}
    v["A1sig"] = {**v["A1"], **sig}
    v["B2sig"] = {**v["A1"], **sig, "mesh": _mesh(61, 35)}
    return v


def _deep_merge(base: dict, overrides: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _deep_update(base: dict, updates: dict) -> dict:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_abl_config(yaml_path) -> ABLConfig:
    cfg = asdict(ABLConfig())
    with open(yaml_path, "r", encoding="utf-8") as fh:
        cfg = _deep_update(cfg, yaml.safe_load(fh) or {})
    return ABLConfig(
        atmospheric=AtmosphericConfig(**cfg["atmospheric"]),
        turbulence=TurbulenceConfig(**cfg["turbulence"]),
        mesh=MeshConfig(**cfg["mesh"]),
        openfoam=OpenFOAMConfig(**cfg["openfoam"]),
    )


def pin_inlet_z0(case_dir: Path) -> float:
    """Replace z0_eff_atInlet with the HR value; return the mesh-derived one."""
    f = case_dir / "0" / "include" / "inletFaceInfo.txt"
    lines, own = [], None
    for line in f.read_text().splitlines():
        if line.startswith("z0_eff_atInlet="):
            own = float(line.split("=")[1])
            line = f"z0_eff_atInlet={Z0_EFF_HR:.6f}"
        lines.append(line)
    f.write_text("\n".join(lines) + "\n")
    return own


def assemble_case(case_dir: Path):
    """Copy template (never 0/, never clobber) and render the .j2 dictionaries."""
    for src in TEMPLATE.rglob("*"):
        rel = src.relative_to(TEMPLATE)
        if rel.parts[0] == "0" or rel.name == "openfoam.sh.j2":
            continue
        dst = case_dir / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        elif not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    ctx = {
        "end_time": END_TIME,
        "write_interval": WRITE_INTERVAL,
        "n_procs": N_PROCS,
        "easting": TOWER_XY[0],
        "northing": TOWER_XY[1],
    }
    for name in ("controlDict", "decomposeParDict", "fvSolution"):
        j2 = case_dir / "system" / f"{name}.j2"
        (case_dir / "system" / name).write_text(Template(j2.read_text()).render(**ctx))
        j2.unlink()


def horizontal_report(case_dir: Path) -> dict:
    """Actual cell sizes measured on the generated surface grid."""
    m = np.load(case_dir / "maps" / "terrain_map.npz")
    x, y = m["x"], m["y"]
    d = np.hypot(np.diff(x[0]), np.diff(y[0]))          # along index i
    n = len(d)
    nb = (n - AOI_CELLS) // 2
    aoi = d[nb:nb + AOI_CELLS] if n != 360 else d[30:330]
    buf = d[:nb] if n != 360 else d[:30]
    return {
        "cells": n,
        "buffer_cells": len(buf),
        "aoi_dx_min": float(aoi.min()),
        "aoi_dx_max": float(aoi.max()),
        "buffer_outer_dx": float(buf[0]),
        "buffer_inner_dx": float(buf[-1]),
        "buffer_ratio": float((buf[0] / buf[-1]) ** (1 / (len(buf) - 1))),
        "jump_at_aoi": float(buf[-1] / aoi[0]),
        "domain_m": float(d.sum()),
    }


def vertical_report(mesh_cfg: dict, domain_height: float) -> dict:
    """Cell heights as blockMesh will build them (mirrors _calculate_z_grading_spec)."""
    n, zg = mesh_cfg["total_z_cells"], [tuple(s) for s in mesh_cfg["z_grading"]]
    z = create_blockMesh_spacing(n, zg)
    first = (z[1] - z[0]) * domain_height
    ratio = first / ((z[2] - z[1]) * domain_height)
    (lf1, cf1, e1), (lf2, cf2, e2) = zg
    nb = int(round(cf1 * n - 1))
    nt = int(round(cf2 * n))
    hb = lf1 * domain_height - first

    def sizes(length, count, exp):
        if abs(exp - 1) < 1e-9:
            return np.full(count, length / count)
        r = exp ** (1 / (count - 1))
        return length * (r - 1) / (r ** count - 1) * r ** np.arange(count)

    b, t = sizes(hb, nb, e1 * ratio), sizes(lf2 * domain_height, nt, e2)
    return {
        "levels": 1 + nb + nt,
        "first_cell": float(first),
        "bottom_cells": 1 + nb,
        "bottom_second": float(b[0]),
        "bottom_last": float(b[-1]),
        "bottom_ratio": float(b[1] / b[0]) if nb > 1 else 1.0,
        "top_first": float(t[0]),
        "top_last": float(t[-1]),
        "top_ratio": float(t[1] / t[0]),
    }


def build(name: str, overrides: dict):
    case_dir = RUNS / name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    cfg = _deep_merge(yaml.safe_load(BASE_CONFIG.read_text()), overrides)
    cfg["terrain"]["rotation_deg"] = ROTATION_DEG
    cfg["visualization"]["create_plots"] = False
    cfg_path = case_dir / "variant_terrain_config.yaml"
    cfg_path.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False))

    # Fresh config objects per variant: pipeline.run() mutates domain_height.
    mesh_config = tm.load_config(str(cfg_path))
    tm.TerrainMeshPipeline().run(
        dem_path=str(DEM), rmap_path=str(RMAP), output_dir=str(case_dir), **mesh_config
    )
    domain_height = float(mesh_config["mesh_config"].domain_height)

    report = {"name": name, "domain_height": domain_height}
    report["horizontal"] = horizontal_report(case_dir)
    report["vertical"] = vertical_report(cfg["mesh"], domain_height)
    report["z0_eff_own"] = pin_inlet_z0(case_dir)

    if name != "HRcheck":
        abl = load_abl_config(ABL_CONFIG)
        abl.atmospheric.wind_dir_met = float(ROTATION_DEG)
        generate_inlet_data_workflow(str(case_dir), abl, template_dir=str(TEMPLATE / "0"))
        report["u_star"] = float(abl.atmospheric.u_star)
        assemble_case(case_dir)

    h, v = report["horizontal"], report["vertical"]
    report["n_cells"] = h["cells"] ** 2 * v["levels"]
    (case_dir / "variant_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    args = sys.argv[1:]
    winner = None
    if "--winner" in args:
        i = args.index("--winner")
        winner = args[i + 1]
        del args[i:i + 2]
    RUNS.mkdir(exist_ok=True)
    (RUNS / ".gitignore").write_text("*\n")
    all_variants = variants(winner)
    for name in args:
        build(name, all_variants[name])
