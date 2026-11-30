#!/usr/bin/env python3
"""
Audit the domain-ceiling bug across a finished dataset.

Bug: TerrainMeshPipeline.run() does `mesh_config.domain_height += min_elevation`
on the shared config object, so every later rotation of the same terrain gets
the earlier rotations' minimum elevation added again.  The intended ceiling is

    D_int = base_height + min_elev   (if min_elev >= 0, adjust_ceiling_for_terrain)
    D_int = base_height              (otherwise)

Mesh consequences (terrain_mesh 1.1.0, z_grading [[0.04,0.658,1],[0.96,0.342,180]],
76 z-cells, terrain-normal first layer):
  * first-layer height  f = D * dz1_frac  (dz1_frac = 1/1225 -> 4.08 m at 5000 m),
    applied everywhere, so it scales directly with D;
  * every column (ceiling - terrain) is stretched, so all vertical cells coarsen.

Only stdlib is needed; plots are written if matplotlib is importable.
Mesh files are not needed: uses pipeline_metadata.json, log.checkMesh,
log.simpleFoam, case_status.json and the time directories.

Usage:
    python3 audit_domain_height.py <dataset_root> [-o OUTDIR] [-j NPROC]
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from collections import defaultdict
from multiprocessing import Pool

CASE_RE = re.compile(r"case_(\d+)_terrain_(\d+)_.*_(\d{3})deg$")
BBOX_RE = re.compile(r"Overall domain bounding box \(([^)]*)\) \(([^)]*)\)")
CELLS_RE = re.compile(r"^\s*cells:\s+(\d+)", re.M)
NONORTH_RE = re.compile(r"Mesh non-orthogonality Max:\s*([\d.eE+-]+)")
SKEW_RE = re.compile(r"Max skewness = ([\d.eE+-]+)")
TIME_RE = re.compile(r"^Time = ([\d.eE+-]+)", re.M)
RES_RE = re.compile(r"Solving for (\w+), Initial residual = ([\d.eE+-]+)")

# Mesh constants of the HR dataset (derived from terrain_mesh 1.1.0 utils).
DZ1_FRAC = 0.04 / 49          # first-layer height / domain_height
BOTTOM_FRAC = 0.04            # bottom (uniform) region fraction of domain_height
BOTTOM_CELLS = 49             # cells in the bottom region after the first layer


def find_cases(root):
    """Directories containing pipeline_metadata.json (no descent into them)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        if "pipeline_metadata.json" in filenames:
            out.append(dirpath)
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames
                       if not d.startswith(("processor", "postProcessing", "."))]
    return sorted(out)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def tail(path, nbytes=200_000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def column_metrics(D, z_t):
    """First layer, bottom-region cell size and bottom-region top (AGL) at terrain height z_t."""
    f = D * DZ1_FRAC
    col = D - z_t - f
    bottom = (BOTTOM_FRAC * D - f) / (D - f) * col
    return f, bottom / BOTTOM_CELLS, f + bottom


def audit_case(path):
    name = os.path.basename(path)
    r = {"case": name, "path": path}
    m = CASE_RE.match(name)
    r["case_id"] = int(m.group(1)) if m else -1
    r["terrain_id"] = int(m.group(2)) if m else -1
    r["rotation_deg"] = int(m.group(3)) if m else -1

    try:
        with open(os.path.join(path, "pipeline_metadata.json")) as fh:
            meta = json.load(fh)
        mesh = meta["configurations"]["mesh"]
        r["D_actual"] = fnum(mesh.get("domain_height_m"))
        r["min_elev"] = fnum(mesh.get("min_terrain_elevation_m"))
        r["total_z_cells"] = mesh.get("total_z_cells")
        r["mesh_version"] = meta.get("software", {}).get("version", "")
        es = meta.get("processing_results", {}).get("elevation_statistics", {})
        tr = es.get("treated") or es.get("original") or {}
        r["elev_mean"] = fnum(tr.get("mean"))
        r["elev_max"] = fnum(tr.get("max"))
        r["elev_std"] = fnum(tr.get("std"))
    except Exception as e:  # noqa: BLE001
        r["error"] = f"metadata: {e}"
        return r

    # checkMesh: the ceiling actually meshed (zmax) + quality
    cm = tail(os.path.join(path, "log.checkMesh"), 2_000_000)
    b = BBOX_RE.search(cm)
    r["zmax_checkMesh"] = fnum(b.group(2).split()[2]) if b else float("nan")
    c = CELLS_RE.search(cm)
    r["cells"] = int(c.group(1)) if c else ""
    n = NONORTH_RE.search(cm)
    r["max_nonortho"] = fnum(n.group(1)) if n else float("nan")
    s = SKEW_RE.search(cm)
    r["max_skewness"] = fnum(s.group(1)) if s else float("nan")
    r["checkMesh_ok"] = ("Mesh OK" in cm) if cm else ""

    # solver state
    log = tail(os.path.join(path, "log.simpleFoam"))
    t = TIME_RE.findall(log)
    r["last_iter"] = fnum(t[-1]) if t else float("nan")
    r["converged"] = "reached convergence criteria" in log or "SIMPLE solution converged" in log
    r["solver_ended"] = "\nEnd" in log
    res = {}
    for fld, val in RES_RE.findall(log[-20000:]):
        res[fld] = fnum(val)
    r["final_res_p"] = res.get("p", float("nan"))
    r["final_res_Ux"] = res.get("Ux", float("nan"))
    times = [d for d in os.listdir(path) if re.fullmatch(r"\d+(\.\d+)?", d) and d != "0"]
    r["latest_time_dir"] = max(times, key=float) if times else ""
    try:
        with open(os.path.join(path, "case_status.json")) as fh:
            r["job_status"] = json.load(fh).get("job_status", "")
    except Exception:  # noqa: BLE001
        r["job_status"] = ""
    return r


def add_bug_metrics(rows, base):
    by_terrain = defaultdict(list)
    for r in rows:
        if "D_actual" in r:
            by_terrain[r["terrain_id"]].append(r)
    for tid, rs in by_terrain.items():
        rs.sort(key=lambda r: r["case_id"])
        prev_mins = 0.0
        for k, r in enumerate(rs):
            zmin, D = r["min_elev"], r["D_actual"]
            D_int = base + (zmin if zmin >= 0 else 0.0)
            r["rotation_order"] = k
            r["D_intended"] = D_int
            r["excess_m"] = D - D_int
            r["ratio"] = D / D_int
            # hypothesis check: excess == sum of earlier rotations' (non-negative) minima
            r["excess_minus_prev_mins"] = r["excess_m"] - prev_mins
            prev_mins += zmin if zmin >= 0 else 0.0
            r["zmax_minus_D"] = r["zmax_checkMesh"] - D

            for tag, z_t in (("min", zmin), ("mean", r["elev_mean"])):
                if math.isnan(z_t):
                    continue
                fa, dza, ha = column_metrics(D, z_t)
                fi, dzi, hi = column_metrics(D_int, z_t)
                if tag == "min":
                    r["first_layer_actual_m"], r["first_layer_intended_m"] = fa, fi
                r[f"dz_bottom_at_{tag}_actual_m"] = dza
                r[f"dz_bottom_at_{tag}_intended_m"] = dzi
                r[f"fine_zone_top_at_{tag}_actual_m"] = ha
                r[f"fine_zone_top_at_{tag}_intended_m"] = hi
            r["affected"] = abs(r["excess_m"]) > 1.0


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def describe(xs):
    xs = [x for x in xs if not math.isnan(x)]
    if not xs:
        return "n=0"
    return (f"n={len(xs)} mean={statistics.mean(xs):.4g} median={pct(xs,50):.4g} "
            f"p90={pct(xs,90):.4g} p99={pct(xs,99):.4g} max={max(xs):.4g}")


def write_summary(rows, errors, out, base, top):
    ok = [r for r in rows if "excess_m" in r]
    aff = [r for r in ok if r["affected"]]
    L = []
    p = L.append
    p(f"Domain-ceiling bug audit   base domain_height = {base} m")
    p(f"cases found: {len(rows) + len(errors)}   parsed: {len(ok)}   errors: {len(errors)}")
    p(f"affected (|excess| > 1 m): {len(aff)} ({100*len(aff)/max(len(ok),1):.1f}%)")
    p(f"terrains: {len({r['terrain_id'] for r in ok})}   "
      f"terrains with >=1 affected case: {len({r['terrain_id'] for r in aff})}")
    p("")
    p("Root-cause check: excess == sum of earlier rotations' min elevations (same terrain)")
    mism = [r for r in ok if abs(r["excess_minus_prev_mins"]) > 1.0]
    p(f"  cases NOT explained by that rule: {len(mism)}")
    for r in mism[:20]:
        p(f"    {r['case']}  excess={r['excess_m']:.1f}  unexplained={r['excess_minus_prev_mins']:.1f}")
    zm = [r for r in ok if not math.isnan(r["zmax_minus_D"]) and abs(r["zmax_minus_D"]) > 1.0]
    nz = sum(1 for r in ok if not math.isnan(r["zmax_checkMesh"]))
    p(f"  checkMesh zmax available for {nz} cases; zmax != metadata domain_height in {len(zm)}")
    for r in zm[:10]:
        p(f"    {r['case']}  zmax={r['zmax_checkMesh']:.1f}  D={r['D_actual']:.1f}")
    p("")
    p("By rotation order within terrain (0 = first rotation generated):")
    orders = sorted({r["rotation_order"] for r in ok})
    for k in orders:
        g = [r for r in ok if r["rotation_order"] == k]
        a = [r for r in g if r["affected"]]
        p(f"  order {k}: {len(g)} cases, {len(a)} affected; excess_m {describe([r['excess_m'] for r in a])}")
    p("")
    p("Affected cases:")
    p(f"  excess [m]           {describe([r['excess_m'] for r in aff])}")
    p(f"  D_actual/D_intended  {describe([r['ratio'] for r in aff])}")
    p(f"  first layer actual [m] (intended {base*DZ1_FRAC:.2f} + min_elev/1225) "
      f"{describe([r['first_layer_actual_m'] for r in aff])}")
    p(f"  bottom-region dz at mean terrain, actual [m]  "
      f"{describe([r.get('dz_bottom_at_mean_actual_m', float('nan')) for r in aff])}")
    for thr in (1.05, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0):
        n = sum(1 for r in aff if r["ratio"] >= thr)
        p(f"  ratio >= {thr:<4}: {n:5d} cases ({100*n/max(len(ok),1):.1f}% of all)")
    for thr in (250, 500, 1000, 1500, 2000, 3000):
        n = sum(1 for r in aff if r["excess_m"] >= thr)
        p(f"  excess >= {thr:>4} m: {n:5d} cases")
    p("")
    p("Solver status of affected cases:")
    for key in ("converged", "solver_ended"):
        p(f"  {key}: {sum(1 for r in aff if r[key] is True)}/{len(aff)}")
    p("")
    p(f"Top {top} worst cases by D_actual/D_intended:")
    p(f"  {'case':<55} {'min_z':>7} {'D_int':>8} {'D_act':>8} {'excess':>7} {'ratio':>6} "
      f"{'f_int':>5} {'f_act':>5} {'dz_mean':>8} {'conv':>5} latest")
    for r in sorted(aff, key=lambda r: -r["ratio"])[:top]:
        p(f"  {r['case']:<55} {r['min_elev']:7.0f} {r['D_intended']:8.0f} {r['D_actual']:8.0f} "
          f"{r['excess_m']:7.0f} {r['ratio']:6.3f} {r['first_layer_intended_m']:5.2f} "
          f"{r['first_layer_actual_m']:5.2f} {r.get('dz_bottom_at_mean_actual_m', float('nan')):8.2f} "
          f"{str(r['converged']):>5} {r['latest_time_dir']}")
    if errors:
        p("")
        p("Unparsed cases:")
        for r in errors[:50]:
            p(f"  {r['case']}: {r['error']}")
    text = "\n".join(L)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


def make_plots(ok, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: skipping plots")
        return
    aff = [r for r in ok if r["affected"]]
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    ax[0, 0].hist([r["ratio"] for r in aff], bins=60)
    ax[0, 0].set(xlabel="D_actual / D_intended", ylabel="cases", title=f"Affected cases (n={len(aff)})")
    ax[0, 1].hist([r["excess_m"] for r in aff], bins=60)
    ax[0, 1].set(xlabel="excess ceiling height [m]", ylabel="cases")
    ax[1, 0].scatter([r["min_elev"] for r in ok], [r["ratio"] for r in ok], s=4,
                     c=[r["rotation_order"] for r in ok], cmap="viridis")
    ax[1, 0].set(xlabel="min terrain elevation [m]", ylabel="D_actual / D_intended",
                 title="colour = rotation order in terrain")
    ax[1, 1].hist([r["first_layer_actual_m"] for r in aff], bins=60, alpha=0.7, label="actual")
    ax[1, 1].hist([r["first_layer_intended_m"] for r in aff], bins=60, alpha=0.7, label="intended")
    ax[1, 1].set(xlabel="first-layer height [m]", ylabel="cases")
    ax[1, 1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ceiling_bug_overview.png"), dpi=130)
    print(f"plot: {os.path.join(out, 'ceiling_bug_overview.png')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("-o", "--out", default="domain_height_audit")
    ap.add_argument("-j", "--nproc", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--base-height", type=float, default=5000.0,
                    help="domain_height in terrain_config.yaml before terrain adjustment")
    ap.add_argument("--top", type=int, default=50)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    print(f"scanning {a.root} ...", flush=True)
    cases = find_cases(a.root)
    print(f"{len(cases)} cases; auditing with {a.nproc} processes", flush=True)
    with Pool(a.nproc) as pool:
        rows = pool.map(audit_case, cases, chunksize=8)
    errors = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    add_bug_metrics(rows, a.base_height)

    rows.sort(key=lambda r: -r.get("ratio", 0))
    keys = []
    for r in rows + errors:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(a.out, "cases.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows + errors:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(a.out, "affected_case_list.txt"), "w") as fh:
        for r in rows:
            if r.get("affected"):
                fh.write(f"{r['case']}\t{r['ratio']:.4f}\t{r['excess_m']:.1f}\n")

    write_summary(rows, errors, a.out, a.base_height, a.top)
    make_plots([r for r in rows if "ratio" in r], a.out)
    print(f"\nwrote {a.out}/cases.csv, summary.txt, affected_case_list.txt")


if __name__ == "__main__":
    sys.exit(main())
