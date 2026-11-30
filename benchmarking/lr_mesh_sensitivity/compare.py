"""LR mesh sensitivity study — AoI comparison of variants against a reference.

    python compare.py --ref A3 A1 A2 A3

Writes report/<ref>_metrics.json and PNG figures, prints markdown tables.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from foam_fields import load_case, at_agl

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "report"
HR_CACHE = RUNS / "HR_structured_9314.npz"

U_REF = 10.0            # inlet speed at 100 m (abl_bc_config: U_ref, z_ref)
Z0_EFF = 0.117857
KAPPA, CMU = 0.4, 0.033
U_STAR = U_REF * KAPPA / np.log(1.0 + 100.0 / Z0_EFF)
HEIGHTS = (50.0, 100.0, 150.0)
TOWER_HEIGHTS = (10.0, 20.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0)
AOI_CELLS = 75
# Attached / wake split: a point is "attached" where the REFERENCE |U| at that
# height is at least this fraction of the inlet log-law speed at the same height.
ATTACHED_FRAC = 0.7

INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6f6e68", "#e4e3de", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # fixed order
DIVERGING = LinearSegmentedColormap.from_list("div", ["#184f95", "#e9e8e3", "#b7302f"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "legend.frameon": False,
})


class Case:
    def __init__(self, name, data):
        self.name = name
        self.agl = data["agl"]
        self.ground = data["ground"]
        self.speed = np.linalg.norm(data["U"], axis=3)
        self.k = data["k"]
        self.eps = data["epsilon"]
        self.n = self.agl.shape[0]
        self.per_aoi = (self.n - 60) // 300 if self.n == 360 else 1
        self.nb = 30 if self.n == 360 else (self.n - AOI_CELLS) // 2
        self.aoi = slice(self.nb, self.n - self.nb)

    def aoi_map(self, field, height):
        """Field at a height AGL on the 75x75 LR AoI grid (HR is block-averaged 4x4)."""
        m = at_agl(field, self.agl, height)[self.aoi, self.aoi]
        if m.shape[0] != AOI_CELLS:
            f = m.shape[0] // AOI_CELLS
            m = m.reshape(AOI_CELLS, f, AOI_CELLS, f).mean(axis=(1, 3))
        return m

    def tower(self, field, heights):
        """Centre-of-domain column profile interpolated to heights AGL."""
        c = self.n // 2
        cols = [(c, c)] if self.n % 2 else [(j, i) for j in (c - 1, c) for i in (c - 1, c)]
        return np.mean([np.interp(heights, self.agl[j, i], field[j, i]) for j, i in cols], axis=0)

    def row_profile(self, field, row, heights):
        """Lateral mean (over the AoI width) of a field at one streamwise row."""
        return np.array([at_agl(field, self.agl, h)[row, self.aoi].mean() for h in heights])


def load(name):
    if name == "HR":
        return Case("HR", dict(np.load(HR_CACHE)))
    nz = json.loads((RUNS / name / "variant_report.json").read_text())["vertical"]["levels"]
    return Case(name, load_case(RUNS / name, nz))


def run_stats(name):
    """Final state from the last solver log. Runs restarted with resume_variant.sh
    have log.simpleFoam.resume_*; s/iter is measured on that segment only, so
    variants are compared at the same rank count (12 cores)."""
    case = RUNS / name
    resumes = sorted(case.glob("log.simpleFoam.resume_*"))
    log_path = resumes[-1] if resumes else case / "log.simpleFoam"
    log = log_path.read_text()
    res = {}
    for field in ("Ux", "Uy", "Uz", "p", "k", "epsilon"):
        hits = re.findall(rf"Solving for {field}, Initial residual = ([0-9.e+-]+)", log)
        res[field] = float(hits[-3 if field == "p" else -1])   # first p solve of the last iteration
    rep = json.loads((case / "variant_report.json").read_text())
    times = [int(t) for t in re.findall(r"^Time = (\d+)", log, re.M)]
    clock = float(re.findall(r"ClockTime = ([0-9.]+)", log)[-1])
    nproc = re.search(r"^nProcs\s*:\s*(\d+)", log, re.M)
    s_per_iter = clock / len(times)
    return {
        "cells": rep["n_cells"],
        "iterations": times[-1],
        "segment": f"{log_path.name}: {times[0]}-{times[-1]}",
        "nprocs": int(nproc.group(1)) if nproc else None,
        "s_per_iter": s_per_iter,
        "clock_s": s_per_iter * times[-1],      # estimated full run at this rank count
        "converged": "SIMPLE solution converged" in log,
        "residuals": res,
    }


def pct(x):
    return 100.0 * x / U_REF


def inlet_law(h):
    return U_STAR / KAPPA * np.log(1.0 + np.asarray(h) / Z0_EFF)


def attached_mask(ref, h):
    return ref.aoi_map(ref.speed, h) >= ATTACHED_FRAC * inlet_law(h)


def _stats(d):
    if d.size == 0:
        return {k: float("nan") for k in ("rms_pct", "max_pct", "bias_pct", "p99_pct")}
    return {"rms_pct": pct(np.sqrt((d ** 2).mean())), "max_pct": pct(np.abs(d).max()),
            "bias_pct": pct(d.mean()), "p99_pct": pct(np.percentile(np.abs(d), 99))}


def field_metrics(case, ref):
    out = {}
    for h in HEIGHTS:
        d = case.aoi_map(case.speed, h) - ref.aoi_map(ref.speed, h)
        att = attached_mask(ref, h)
        out[f"{h:.0f}"] = {**_stats(d), "attached": _stats(d[att]), "wake": _stats(d[~att]),
                           "wake_area_pct": 100.0 * (~att).mean()}
    return out


def tower_metrics(case, ref):
    h = np.array(TOWER_HEIGHTS)
    out = {"heights": list(TOWER_HEIGHTS)}
    out["speed_diff_pct"] = list(pct(case.tower(case.speed, h) - ref.tower(ref.speed, h)))
    for key in ("k", "eps"):
        a, b = case.tower(getattr(case, key), h), ref.tower(getattr(ref, key), h)
        out[f"{key}_rel_pct"] = list(100.0 * (a - b) / b)
    return out


def homogeneity(case):
    h = np.array(HEIGHTS)
    inlet_law = U_STAR / KAPPA * np.log(1.0 + h / Z0_EFF)
    out = {"heights": list(HEIGHTS)}
    for label, row in (("inlet_row", 0), ("aoi_entrance", case.nb), ("aoi_centre", case.n // 2)):
        s = case.row_profile(case.speed, row, h)
        out[label] = {"speed": list(s), "dev_from_inlet_law_pct": list(pct(s - inlet_law)),
                      "k_100": float(case.row_profile(case.k, row, [100.0])[0])}
    out["k_inlet_law"] = U_STAR ** 2 / np.sqrt(CMU)
    return out


def style_for(name, order):
    if name == "HR":
        return {"color": INK, "linestyle": (0, (1, 1.5)), "linewidth": 1.6}
    return {"color": SERIES[order.index(name)], "linestyle": "-"}


def plot_tower(cases, order, tag):
    z = np.geomspace(3, 1000, 120)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for ax, (attr, label) in zip(axes, (("speed", "|U| (m/s)"), ("k", "k (m²/s²)"), ("eps", "ε (m²/s³)"))):
        for c in cases:
            ax.plot(c.tower(getattr(c, attr), z), z, label=c.name, **style_for(c.name, order))
        ax.set_xlabel(label)
        ax.set_yscale("log")
        if attr == "eps":
            ax.set_xscale("log")
    axes[0].set_ylabel("height above ground (m)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Centre tower profiles", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}_tower_profiles.png", dpi=150)
    plt.close(fig)


def plot_tower_diff(cases, ref, order, tag):
    z = np.geomspace(3, 1000, 120)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.axvspan(-1, 1, color=GRID, alpha=0.6, lw=0)
    ax.text(0, 3.3, "±1 %", color=MUTED, ha="center", fontsize=9)
    for c in cases:
        if c.name in (ref.name, "HR"):
            continue
        ax.plot(pct(c.tower(c.speed, z) - ref.tower(ref.speed, z)), z, label=c.name, **style_for(c.name, order))
    ax.set_yscale("log")
    ax.set_xlabel(f"|U| difference vs {ref.name} (% of {U_REF:.0f} m/s inlet speed)")
    ax.set_ylabel("height above ground (m)")
    ax.set_title(f"Centre tower: variant − {ref.name}", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}_tower_diff.png", dpi=150)
    plt.close(fig)


def plot_homogeneity(cases, order, tag):
    z = np.geomspace(5, 1000, 60)
    law = U_STAR / KAPPA * np.log(1.0 + z / Z0_EFF)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True, sharex=True)
    for ax, (title, key) in zip(axes, (("Inlet cell row", "inlet"), ("First AoI row (10.5 km fetch)", "aoi"))):
        ax.plot(law, z, color=MUTED, linestyle="--", linewidth=1.4, label="inlet log law")
        for c in cases:
            row = 0 if key == "inlet" else c.nb
            ax.plot(c.row_profile(c.speed, row, z), z, label=c.name, **style_for(c.name, order))
        ax.set_title(title, loc="left")
        ax.set_xlabel("lateral-mean |U| (m/s)")
        ax.set_yscale("log")
    axes[0].set_ylabel("height above ground (m)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}_abl_homogeneity.png", dpi=150)
    plt.close(fig)


def plot_maps(cases, ref, tag):
    others = [c for c in cases if c.name != ref.name]
    if not others:
        return
    diffs = [pct(c.aoi_map(c.speed, 100.0) - ref.aoi_map(ref.speed, 100.0)) for c in others]
    fig, axes = plt.subplots(1, len(others), figsize=(4.3 * len(others), 4.4), squeeze=False)
    for ax, c, d in zip(axes[0], others, diffs):
        lim = 20.0 if c.name == "HR" else 3.0
        im = ax.imshow(d, origin="lower", cmap=DIVERGING, vmin=-lim, vmax=lim, extent=(0, 9, 0, 9))
        g = np.linspace(0, 9, AOI_CELLS + 1)
        g = 0.5 * (g[1:] + g[:-1])
        ax.contour(g, g, attached_mask(ref, 100.0).astype(float), levels=[0.5], colors=INK, linewidths=0.8)
        ax.set_title(f"{c.name} − {ref.name}", loc="left")
        ax.set_xlabel("cross-stream (km)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.8, label="% of inlet speed")
    axes[0][0].set_ylabel("streamwise (km), inlet at bottom")
    fig.suptitle(f"|U| difference at 100 m above ground, AoI (black: wake boundary, ref |U| < {ATTACHED_FRAC:.0%} inlet law)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}_diff_maps_100m.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--no-hr", action="store_true")
    ap.add_argument("--clean-top", type=float, default=None,
                    help="heights AGL above this (m) are marked context-only: the grids being compared "
                         "are not uniformly coarser/finer there (Group B: 250, B2/B3 finer than B1 above ~313/354 m)")
    ap.add_argument("variants", nargs="+")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    tag = f"ref{args.ref}_" + "".join(v for v in args.variants)

    order = list(args.variants)
    cases = [load(v) for v in order]
    if not args.no_hr and HR_CACHE.exists():
        cases.append(load("HR"))
    ref = next(c for c in cases if c.name == args.ref)

    metrics = {"ref": args.ref, "u_star": U_STAR, "cases": {}, "clean_top_m": args.clean_top}
    for c in cases:
        m = {"vs_ref": field_metrics(c, ref), "tower_vs_ref": tower_metrics(c, ref), "homogeneity": homogeneity(c)}
        if c.name != "HR":
            m["run"] = run_stats(c.name)
        metrics["cases"][c.name] = m
    (OUT / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    plot_tower(cases, order, tag)
    plot_tower_diff(cases, ref, order, tag)
    plot_homogeneity(cases, order, tag)
    plot_maps(cases, ref, tag)

    print(f"\n### |U| in AoI vs {args.ref} (% of {U_REF:.0f} m/s)\n")
    print("| Case | " + " | ".join(f"{h:.0f} m RMS | {h:.0f} m max | {h:.0f} m bias" for h in HEIGHTS) + " |")
    print("|---|" + "---|" * (3 * len(HEIGHTS)))
    for name, m in metrics["cases"].items():
        cells = " | ".join("{rms_pct:.2f} | {max_pct:.2f} | {bias_pct:+.2f}".format(**m["vs_ref"][f"{h:.0f}"]) for h in HEIGHTS)
        print(f"| {name} | {cells} |")

    print(f"\n### Attached flow vs wake (attached: ref |U| >= {ATTACHED_FRAC:.0%} of inlet law at that height; % of {U_REF:.0f} m/s)\n")
    print("| Case | height | wake area | attached RMS | attached p99 | attached bias | wake RMS | wake p99 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, m in metrics["cases"].items():
        if name == args.ref:
            continue
        for h in HEIGHTS:
            v = m["vs_ref"][f"{h:.0f}"]
            a, w = v["attached"], v["wake"]
            print(f"| {name} | {h:.0f} m | {v['wake_area_pct']:.0f}% | {a['rms_pct']:.2f} | {a['p99_pct']:.2f} | "
                  f"{a['bias_pct']:+.2f} | {w['rms_pct']:.2f} | {w['p99_pct']:.2f} |")

    print(f"\n### Centre tower vs {args.ref}\n")
    ctx = lambda h: args.clean_top is not None and h > args.clean_top
    print("| Case | quantity | " + " | ".join(f"{h:.0f} m" + (" †" if ctx(h) else "") for h in TOWER_HEIGHTS) + " |")
    print("|---|---|" + "---|" * len(TOWER_HEIGHTS))
    for name, m in metrics["cases"].items():
        t = m["tower_vs_ref"]
        for key, label in (("speed_diff_pct", "Δ|U| % inlet"), ("k_rel_pct", "Δk %"), ("eps_rel_pct", "Δε %")):
            print(f"| {name} | {label} | " + " | ".join(f"{v:+.2f}" for v in t[key]) + " |")
    if args.clean_top is not None:
        print(f"\n† context only, not convergence evidence: above {args.clean_top:.0f} m AGL the compared grids "
              "are not uniformly coarser/finer than the reference.")

    print("\n### ABL homogeneity: lateral-mean |U| deviation from inlet log law (% of inlet speed)\n")
    print("| Case | station | " + " | ".join(f"{h:.0f} m" for h in HEIGHTS) + " | k at 100 m |")
    print("|---|---|" + "---|" * (len(HEIGHTS) + 1))
    for name, m in metrics["cases"].items():
        for st in ("inlet_row", "aoi_entrance"):
            s = m["homogeneity"][st]
            print(f"| {name} | {st} | " + " | ".join(f"{v:+.2f}" for v in s["dev_from_inlet_law_pct"]) + f" | {s['k_100']:.3f} |")
    print(f"\ninlet law: u* = {U_STAR:.4f} m/s, k = {metrics['cases'][args.ref]['homogeneity']['k_inlet_law']:.3f} m²/s²")

    print("\n### Runs\n")
    print("| Case | cells | ranks | iterations | converged | s/iter | est. wall-clock (h) | final residuals Ux / p / k / ε |")
    print("|---|---|---|---|---|---|---|---|")
    for name, m in metrics["cases"].items():
        if "run" not in m:
            continue
        r = m["run"]
        res = r["residuals"]
        print(f"| {name} | {r['cells']:,} | {r['nprocs']} | {r['iterations']} | {'yes' if r['converged'] else 'no'} | "
              f"{r['s_per_iter']:.2f} | {r['clock_s'] / 3600:.2f} | "
              f"{res['Ux']:.1e} / {res['p']:.1e} / {res['k']:.1e} / {res['epsilon']:.1e} |")


if __name__ == "__main__":
    main()
