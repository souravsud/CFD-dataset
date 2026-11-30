"""Mesh terrain of every variant vs HR, in physical (rotated-frame) coordinates.

    python terrain_compare.py A1 A2 A3 [--hr HRcheck]

The vertex grids are tensor-product in the rotated frame (streamwise s depends on
the row only, cross-stream c on the column only), so any physical point maps to
fractional (row, col) indices and the mesh surface (bilinear between vertices)
is evaluated exactly. All axes are in metres with equal scaling (no exaggeration).

Writes
  report/terrain_profiles_1to1.png  ridge-zone sections at true scale + difference vs HR
  report/terrain_plan.png           plan view of each mesh surface (graded cells visible)
                                    and its difference vs HR, whole domain
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy.ndimage import map_coordinates

from compare import DIVERGING, GRID, INK, MUTED, OUT, RUNS, SERIES

OFFSETS_KM = (-2.0, 0.0, 2.0)
ZOOM_KM = (2.5, 6.5)          # ridge zone, AoI streamwise coordinates


class Surface:
    def __init__(self, name, frame=None):
        t = np.load(RUNS / name / "maps" / "terrain_map.npz")
        self.name = name
        self.z = t["elevation"].astype(float)
        x, y = t["x"], t["y"]
        n = self.z.shape[0]
        if frame is None:
            c = (n - 1) // 2
            es = np.array([x[c + 1, c] - x[c, c], y[c + 1, c] - y[c, c]])
            ec = np.array([x[c, c + 1] - x[c, c], y[c, c + 1] - y[c, c]])
            centre = np.array([x[c, c], y[c, c]]) if n % 2 else np.array([x[c:c + 2, c:c + 2].mean(),
                                                                          y[c:c + 2, c:c + 2].mean()])
            frame = (centre, es / np.linalg.norm(es), ec / np.linalg.norm(ec))
        centre, es, ec = frame
        self.frame = frame
        dx, dy = x - centre[0], y - centre[1]
        self.S = dx * es[0] + dy * es[1]          # streamwise (m), 0 = domain centre
        self.C = dx * ec[0] + dy * ec[1]          # cross-stream (m)
        self.s_rows = self.S[:, n // 2]
        self.c_cols = self.C[n // 2, :]
        assert np.abs(self.S - self.s_rows[:, None]).max() < 1e-3 * 1000
        assert np.abs(self.C - self.c_cols[None, :]).max() < 1e-3 * 1000

    def at(self, s, c):
        j = np.interp(s, self.s_rows, np.arange(len(self.s_rows)))
        i = np.interp(c, self.c_cols, np.arange(len(self.c_cols)))
        return map_coordinates(self.z, [j, i], order=1)

    def vertices_on_line(self, c, lo, hi):
        k = (self.s_rows >= lo) & (self.s_rows <= hi)
        s = self.s_rows[k]
        return s, self.at(s, np.full_like(s, c))


def style(name, names):
    if name == "HR":
        return dict(color=INK, lw=1.3)
    return dict(color=SERIES[names.index(name)], lw=1.6)


def profiles(hr, lrs, names):
    aoi0 = -4500.0
    lo, hi = aoi0 + ZOOM_KM[0] * 1000, aoi0 + ZOOM_KM[1] * 1000
    s = np.arange(lo, hi + 1, 5.0)
    zh_all = [hr.at(s, np.full_like(s, off * 1000)) for off in OFFSETS_KM]
    zmin = min(z.min() for z in zh_all) - 20
    zmax = max(z.max() for z in zh_all) + 20
    width_in = 15.0
    prof_h = width_in * (zmax - zmin) / (hi - lo)          # true 1:1 height in inches
    fig, axes = plt.subplots(2 * len(OFFSETS_KM), 1, figsize=(width_in + 1.5, len(OFFSETS_KM) * (prof_h + 2.2) + 0.8),
                             gridspec_kw=dict(height_ratios=[prof_h, 1.6] * len(OFFSETS_KM)), sharex=True)
    rows = []
    for k, off in enumerate(OFFSETS_KM):
        ax, axd = axes[2 * k], axes[2 * k + 1]
        c = np.full_like(s, off * 1000)
        zh = zh_all[k]
        ax.fill_between((s - aoi0) / 1000 * 1000, zmin, zh, color=GRID, lw=0)
        ax.plot(s - aoi0, zh, label="HR (30 m)", **style("HR", names))
        for lr in lrs:
            z = lr.at(s, c)
            ax.plot(s - aoi0, z, label=f"{lr.name} (120 m)", **style(lr.name, names))
            sv, zv = lr.vertices_on_line(off * 1000, lo, hi)
            ax.plot(sv - aoi0, zv, "o", ms=2.5, color=style(lr.name, names)["color"])
            axd.plot(s - aoi0, z - zh, **style(lr.name, names))
            rows.append((off, lr.name, np.sqrt(((z - zh) ** 2).mean()), np.abs(z - zh).max()))
        ax.set_aspect("equal")
        ax.set_ylim(zmin, zmax)
        ax.set_ylabel("z (m ASL)")
        ax.set_title(f"{off:+.0f} km cross-stream — true scale (1:1)", loc="left")
        axd.axhline(0, color=MUTED, lw=0.8)
        axd.set_ylabel("Δz vs HR (m)")
        axd.set_title("difference vs HR (vertical axis NOT 1:1)", loc="left", fontsize=9, color=MUTED,
                      fontweight="normal")
    axes[0].legend(loc="upper left", ncol=len(lrs) + 1)
    axes[-1].set_xlabel("streamwise distance in AoI (m), wind left → right")
    axes[-1].set_xlim(lo - aoi0, hi - aoi0)
    fig.suptitle("Mesh terrain through the Perdigão ridges vs HR (dots = LR mesh vertices; A1, A2, A3 share the 120 m AoI grid, so their lines coincide)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "terrain_profiles_1to1.png", dpi=150)
    plt.close(fig)
    return rows


def grid_lines(ax, surf, every=1, color="white", lw=0.25, alpha=0.5):
    S, C = surf.S, surf.C
    segs = [np.c_[C[j, :], S[j, :]] for j in range(0, S.shape[0], every)]
    segs += [np.c_[C[:, i], S[:, i]] for i in range(0, S.shape[1], every)]
    ax.add_collection(LineCollection([sg / 1000 for sg in segs], colors=color, linewidths=lw, alpha=alpha))


def plan(hr, lrs, names):
    surfs = [hr] + lrs
    zmin = min(s.z.min() for s in surfs)
    zmax = max(s.z.max() for s in surfs)
    n = len(surfs)
    fig, ax = plt.subplots(2, n, figsize=(4.6 * n, 9.6), squeeze=False)
    for k, sf in enumerate(surfs):
        a = ax[0, k]
        pm = a.pcolormesh(sf.C / 1000, sf.S / 1000, sf.z, cmap="terrain", vmin=zmin, vmax=zmax,
                          shading="gouraud")
        if sf is not hr:
            grid_lines(a, sf)
        a.add_patch(plt.Rectangle((-4.5, -4.5), 9, 9, fill=False, ec="black", lw=0.8, ls="--"))
        a.set_title(f"{sf.name}" + ("  (30 m AoI)" if sf is hr else f"  ({sf.z.shape[0] - 1} cells/side)"),
                    loc="left")
        a.set_aspect("equal")
        a.grid(False)
    fig.colorbar(pm, ax=ax[0].tolist(), shrink=0.8, label="elevation (m ASL)")
    lim = 30.0
    ax[1, 0].set_visible(False)
    for k, sf in enumerate(lrs, start=1):
        a = ax[1, k]
        d = sf.z - hr.at(sf.S, sf.C)               # LR vertices vs HR surface at the same points
        im = a.pcolormesh(sf.C / 1000, sf.S / 1000, d, cmap=DIVERGING, vmin=-lim, vmax=lim, shading="gouraud")
        a.add_patch(plt.Rectangle((-4.5, -4.5), 9, 9, fill=False, ec="black", lw=0.8, ls="--"))
        a.set_title(f"{sf.name} − HR at {sf.name} vertices", loc="left")
        a.set_aspect("equal")
        a.grid(False)
    fig.colorbar(im, ax=ax[1].tolist(), shrink=0.8, label="Δz (m)")
    for a in ax.ravel():
        a.set_xlabel("cross-stream (km)")
    ax[0, 0].set_ylabel("streamwise (km), wind from bottom")
    fig.suptitle("Mesh terrain, whole 30 km domain (equal axes; AoI dashed)", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(OUT / "terrain_plan.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hr", default="HRcheck")
    ap.add_argument("variants", nargs="+")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    hr = Surface(a.hr)
    hr.name = "HR"
    lrs = [Surface(v, hr.frame) for v in a.variants]
    for lr in lrs:   # same frame → AoI vertices must coincide with HR's
        print(f"{lr.name}: domain s {lr.s_rows.min():.0f}..{lr.s_rows.max():.0f} m, "
              f"outer cell {np.diff(lr.s_rows)[0]:.0f} m, AoI cell {np.diff(lr.s_rows)[len(lr.s_rows)//2]:.1f} m")
    names = list(a.variants)
    rows = profiles(hr, lrs, names)
    plan(hr, lrs, names)

    print("\n### Section terrain vs HR in the ridge zone\n")
    print("| section | variant | RMS Δz (m) | max |Δz| (m) |\n|---|---|---|---|")
    for off, n, rms, mx in rows:
        print(f"| {off:+.0f} km | {n} | {rms:.1f} | {mx:.1f} |")
    print("\n### Whole-domain terrain vs HR (at each variant's vertices)\n")
    print("| variant | region | RMS Δz (m) | max |Δz| (m) |\n|---|---|---|---|")
    for lr in lrs:
        d = lr.z - hr.at(lr.S, lr.C)
        inside = (np.abs(lr.S) <= 4500) & (np.abs(lr.C) <= 4500)
        for lab, m in (("AoI", inside), ("buffer", ~inside)):
            print(f"| {lr.name} | {lab} | {np.sqrt((d[m] ** 2).mean()):.1f} | {np.abs(d[m]).max():.1f} |")
    print("\nwrote report/terrain_profiles_1to1.png, report/terrain_plan.png")


if __name__ == "__main__":
    main()
