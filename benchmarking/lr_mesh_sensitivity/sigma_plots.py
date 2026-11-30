"""Figures for the LR terrain sampling test: point-sampled (A1) vs sigma 1.2/4.0 (A1sig, B2sig).

    python sigma_plots.py

Writes
  report/sigma_terrain_sections.png  DEM / HR / A1 / A1sig along the 3 streamwise sections
  report/sigma_terrain_maps.png      A1 − HR, A1sig − HR, A1sig − A1 elevation; slope A1 / A1sig
  report/sigma_flow_maps.png         |U| at 50/100/150 m AGL: HR, A1, A1sig, B2sig
  report/sigma_flow_diff_maps.png    differences at 50/100/150 m AGL (incl. the noise floor)
and prints |U| RMS vs HR (does the smoothing move LR towards HR?).
For vertical sections run: python sections.py --ref A1 A1 A1sig B2sig
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates

from compare import (ATTACHED_FRAC, DIVERGING, HEIGHTS, INK, OUT, SERIES, U_REF, AOI_CELLS,
                     inlet_law, load, pct)
from terrain_resolution import HR_NB, aoi, dem_sampler, slope

EXT = (0, 9, 0, 9)
CELL = np.linspace(0, 9, AOI_CELLS + 1)
CELL = 0.5 * (CELL[1:] + CELL[:-1])


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(False)
    ax.set_aspect("equal")


def terrain():
    xh, yh, zh = aoi("HRcheck", HR_NB)
    m = zh.shape[0]
    dxh = 9000.0 / (m - 1)
    jj, ii = np.meshgrid(np.arange(m) / 4.0, np.arange(m) / 4.0, indexing="ij")
    lr = {n: aoi(n, 20)[2] for n in ("A1", "A1sig")}
    on_h = {n: map_coordinates(z, [jj, ii], order=1) for n, z in lr.items()}
    sample, dem_res = dem_sampler()

    # sections
    offsets = (-2.0, 0.0, 2.0)
    fig, grid = plt.subplots(len(offsets), 2, figsize=(16, 3.3 * len(offsets)), width_ratios=[2.6, 1])
    axes = grid[:, 0]
    s_h = np.arange(m) * dxh / 1000.0
    for ax, ins, off in zip(axes, grid[:, 1], offsets):
        i0 = int(round((m - 1) / 2 + off * 1000.0 / dxh))
        t = np.linspace(0, m - 1, 9000 // 5 + 1)
        zf = sample(np.interp(t, np.arange(m), xh[:, i0]), np.interp(t, np.arange(m), yh[:, i0]))
        ax.plot(t * dxh / 1000.0, zf, color="#b5b2a8", lw=3.0, label=f"DEM ({dem_res:.0f} m px)")
        ax.plot(s_h, zh[:, i0], color=INK, lw=1.1, label="HR mesh (30 m)")
        ax.plot(s_h, on_h["A1"][:, i0], color=SERIES[0], lw=1.7, label="LR A1, point-sampled")
        ax.plot(s_h, on_h["A1sig"][:, i0], color=SERIES[1], lw=1.7, label="LR A1σ, σ=1.2 px")
        ax.set_ylabel("elevation (m ASL)")
        ax.set_title(f"{off:+.0f} km cross-stream (wind left → right)", loc="left")
        # zoom inset on the ridges
        k = (s_h >= 3.0) & (s_h <= 5.8)
        kf = (t * dxh / 1000.0 >= 3.0) & (t * dxh / 1000.0 <= 5.8)
        ins.plot(t[kf] * dxh / 1000.0, zf[kf], color="#b5b2a8", lw=2.5)
        ins.plot(s_h[k], zh[k, i0], color=INK, lw=1.0)
        ins.plot(s_h[k], on_h["A1"][k, i0], color=SERIES[0], lw=1.4)
        ins.plot(s_h[k], on_h["A1sig"][k, i0], color=SERIES[1], lw=1.4)
        ins.set_title("ridges zoom, 3.0–5.8 km", loc="left")
        ins.set_ylim(zh[k, i0].min() - 10, zf[kf].max() + 10)
    axes[0].legend(loc="upper left", fontsize=9, ncol=2)
    axes[-1].set_xlabel("streamwise distance in AoI (km)")
    axes[-1].set_xlim(0, 9)
    grid[-1, 1].set_xlabel("streamwise distance in AoI (km)")
    fig.suptitle("AoI terrain: point-sampled vs σ=1.2 sampling (LR 120 m)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "sigma_terrain_sections.png", dpi=150)
    plt.close(fig)

    # maps
    e1, e2 = on_h["A1"] - zh, on_h["A1sig"] - zh
    lim = np.percentile(np.abs(np.r_[e1.ravel(), e2.ravel()]), 99.5)
    fig, ax = plt.subplots(1, 5, figsize=(24, 4.8))
    for a, d, t in ((ax[0], e1, "A1 − HR elevation"), (ax[1], e2, "A1σ − HR elevation"),
                    (ax[2], on_h["A1sig"] - on_h["A1"], "A1σ − A1 elevation")):
        im = a.imshow(d, origin="lower", cmap=DIVERGING, vmin=-lim, vmax=lim, extent=EXT)
        _style(a, f"{t}  (RMS {np.sqrt((d ** 2).mean()):.2f} m)")
        fig.colorbar(im, ax=a, shrink=0.8, label="m")
    for a, n in zip(ax[3:], ("A1", "A1sig")):
        s = slope(lr[n], 120.0)
        im = a.imshow(s, origin="lower", cmap="magma_r", vmin=0, vmax=0.7, extent=EXT)
        a.contour(np.linspace(0, 9, s.shape[1]), np.linspace(0, 9, s.shape[0]), s, levels=[0.3],
                  colors=SERIES[1], linewidths=0.8)
        _style(a, f"slope {n.replace('sig', 'σ')}  ({100 * (s > 0.3).mean():.1f}% > 0.3)")
        fig.colorbar(im, ax=a, shrink=0.8, label="|∇z|")
    for a in ax:
        a.set_xlabel("cross-stream (km)")
    ax[0].set_ylabel("streamwise (km), inlet at bottom")
    fig.suptitle("AoI terrain error vs the HR 30 m surface (LR evaluated at every HR vertex)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "sigma_terrain_maps.png", dpi=150)
    plt.close(fig)


def flow():
    names = ["HR", "A1", "A1sig", "B2sig", "A1_fromA3"]
    cases = {n: load(n) for n in names}
    maps = {n: {h: c.aoi_map(c.speed, h) for h in HEIGHTS} for n, c in cases.items()}
    label = {"HR": "HR (30 m, 4×4 avg)", "A1": "A1 point-sampled", "A1sig": "A1σ", "B2sig": "B2σ"}

    # absolute |U|
    cols = ["HR", "A1", "A1sig", "B2sig"]
    fig, axes = plt.subplots(len(HEIGHTS), len(cols), figsize=(4.2 * len(cols), 4.0 * len(HEIGHTS)),
                             sharex=True, sharey=True)
    for r, h in enumerate(HEIGHTS):
        vmax = np.percentile(maps["HR"][h], 99.5)
        lv = np.linspace(0, vmax, 25)
        for c, n in enumerate(cols):
            a = axes[r, c]
            cf = a.contourf(CELL, CELL, maps[n][h], levels=lv, cmap="viridis", extend="max")
            a.contour(CELL, CELL, (maps[n][h] >= ATTACHED_FRAC * inlet_law(h)).astype(float),
                      levels=[0.5], colors="white", linewidths=0.8)
            _style(a, f"{label[n]} — {h:.0f} m AGL")
        fig.colorbar(cf, ax=axes[r].tolist(), shrink=0.85, label="|U| (m/s)")
        axes[r, 0].set_ylabel("streamwise (km), inlet at bottom")
    for a in axes[-1]:
        a.set_xlabel("cross-stream (km)")
    fig.suptitle(f"|U| above ground in the AoI (white: |U| = {ATTACHED_FRAC:.0%} of inlet law)", x=0.01,
                 ha="left", fontweight="bold")
    fig.savefig(OUT / "sigma_flow_maps.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # differences
    pairs = [("A1sig", "A1", "A1σ − A1 (sampling effect)"),
             ("B2sig", "A1sig", "B2σ − A1σ (decision)"),
             ("A1_fromA3", "A1", "A1_fromA3 − A1 (noise)"),
             ("A1", "HR", "A1 − HR"),
             ("A1sig", "HR", "A1σ − HR"),
             ("B2sig", "HR", "B2σ − HR")]
    fig, axes = plt.subplots(len(HEIGHTS), len(pairs), figsize=(4.6 * len(pairs), 4.2 * len(HEIGHTS)),
                             sharex=True, sharey=True)
    lim = 20.0
    lv = np.linspace(-lim, lim, 41)
    for r, h in enumerate(HEIGHTS):
        for c, (a_, b_, t) in enumerate(pairs):
            ax = axes[r, c]
            d = pct(maps[a_][h] - maps[b_][h])
            cf = ax.contourf(CELL, CELL, d, levels=lv, cmap=DIVERGING, extend="both")
            ax.contour(CELL, CELL, (maps[b_][h] >= ATTACHED_FRAC * inlet_law(h)).astype(float),
                       levels=[0.5], colors=INK, linewidths=0.7)
            for y in (1.8, 3.6, 5.8):
                ax.axhline(y, color=INK, lw=0.5, ls=":")
            _style(ax, f"{t}\n{h:.0f} m AGL, RMS {np.sqrt((d ** 2).mean()):.2f} %")
        axes[r, 0].set_ylabel("streamwise (km), inlet at bottom")
    fig.colorbar(cf, ax=axes.ravel().tolist(), shrink=0.6, label=f"Δ|U| (% of {U_REF:.0f} m/s)")
    for a in axes[-1]:
        a.set_xlabel("cross-stream (km)")
    fig.suptitle("|U| differences in the AoI (black: wake boundary of the 2nd case; dotted: entrance / upstream / "
                 "ridges / lee bands)", x=0.01, ha="left", fontweight="bold")
    fig.savefig(OUT / "sigma_flow_diff_maps.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    print(f"\n### |U| RMS vs HR (% of {U_REF:.0f} m/s; HR block-averaged 4x4 onto the LR AoI cells)\n")
    print("| case | " + " | ".join(f"{h:.0f} m all | {h:.0f} m bias" for h in HEIGHTS) + " |")
    print("|---|" + "---|" * 2 * len(HEIGHTS))
    for n in ("A1", "A1sig", "B2sig"):
        cells = []
        for h in HEIGHTS:
            d = pct(maps[n][h] - maps["HR"][h])
            cells += [f"{np.sqrt((d ** 2).mean()):.2f}", f"{d.mean():+.2f}"]
        print(f"| {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    terrain()
    flow()
    print("\nwrote report/sigma_terrain_sections.png, sigma_terrain_maps.png, sigma_flow_maps.png, "
          "sigma_flow_diff_maps.png")
