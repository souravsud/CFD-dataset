"""How much does the 120 m LR mesh deform the AoI terrain vs the 30 m HR mesh and the DEM?

    python terrain_resolution.py [--lr A3] [--hr HRcheck]

terrain_mesh samples the DEM bilinearly at mesh vertices (grid_generator.py,
map_coordinates order=1), so the mesh surface is the piecewise-bilinear surface
through those point samples. HR AoI vertex 30+4k coincides with LR vertex nb+k.

Writes report/terrain_sections.png, report/terrain_maps.png and prints stats.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy.ndimage import map_coordinates

from compare import DIVERGING, INK, OUT, RUNS, SERIES

DEM = ("/home/sourav/1_CFD_Dataset/fetchData/out/terrain_0001_N39_711_W007_735/"
       "terrain_0001_glo_30_N39_711_W007_735_50km.tif")
HR_NB = 30
SLOPE_SEP = 0.3   # ~17 deg: rough threshold above which RANS lee-side separation is expected


def aoi(case, nb):
    t = np.load(RUNS / case / "maps" / "terrain_map.npz")
    n = t["elevation"].shape[0]
    s = slice(nb, n - nb)
    return t["x"][s, s], t["y"][s, s], t["elevation"][s, s]


def slope(z, dx):
    gy, gx = np.gradient(z, dx)
    return np.hypot(gx, gy)


def dem_sampler():
    src = rasterio.open(DEM)
    z = src.read(1).astype(float)
    tr = src.transform

    def sample(x, y):
        return map_coordinates(z, [(y - tr.f) / tr.e, (x - tr.c) / tr.a], order=1)
    return sample, src.res[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", default="A3")
    ap.add_argument("--hr", default="HRcheck")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    lr_n = np.load(RUNS / a.lr / "maps" / "terrain_map.npz")["elevation"].shape[0]
    lr_nb = (lr_n - 76) // 2
    xh, yh, zh = aoi(a.hr, HR_NB)            # 301 x 301 vertices, 30 m
    xl, yl, zl = aoi(a.lr, lr_nb)            # 76 x 76 vertices, 120 m
    assert np.allclose(xh[::4, ::4], xl) and np.allclose(zh[::4, ::4], zl)
    m = zh.shape[0]
    dxh = 9000.0 / (m - 1)
    dxl = 9000.0 / (zl.shape[0] - 1)

    # LR surface evaluated at every HR vertex (bilinear in index space = mesh surface)
    jj, ii = np.meshgrid(np.arange(m) / 4.0, np.arange(m) / 4.0, indexing="ij")
    zl_on_h = map_coordinates(zl, [jj, ii], order=1)
    err = zl_on_h - zh

    sample, dem_res = dem_sampler()
    zdem = sample(xh, yh)                    # DEM at HR vertices (should equal zh)

    sh, sl = slope(zh, dxh), slope(zl, dxl)
    print(f"DEM pixel {dem_res:.1f} m; HR vs DEM at HR vertices: max |diff| {np.abs(zdem - zh).max():.2f} m")
    print("\n### AoI terrain: LR (120 m) surface vs HR (30 m) surface\n")
    print(f"| metric | value |\n|---|---|")
    print(f"| RMS elevation difference | {np.sqrt((err ** 2).mean()):.1f} m |")
    print(f"| mean (bias) | {err.mean():+.1f} m |")
    print(f"| p99 abs / max abs | {np.percentile(np.abs(err), 99):.1f} / {np.abs(err).max():.1f} m |")
    print(f"| HR AoI relief (max-min) | {zh.max() - zh.min():.0f} m |")
    print(f"| AoI max elevation HR / LR | {zh.max():.1f} / {zl.max():.1f} m |")
    print(f"| max slope HR / LR | {sh.max():.2f} / {sl.max():.2f} |")
    print(f"| p95 slope HR / LR | {np.percentile(sh, 95):.3f} / {np.percentile(sl, 95):.3f} |")
    print(f"| area with slope > {SLOPE_SEP} HR / LR | {100 * (sh > SLOPE_SEP).mean():.1f}% / "
          f"{100 * (sl > SLOPE_SEP).mean():.1f}% |")

    # ---- sections along the streamwise direction (rows), same lines as sections.py
    offsets = (-2.0, 0.0, 2.0)
    fig, axes = plt.subplots(len(offsets), 1, figsize=(12, 3.2 * len(offsets)), sharex=True)
    print("\n### Ridge crests on the sections (max elevation of each ridge)\n")
    print("| section | ridge | DEM (5 m sampling) | HR mesh | LR mesh | LR − DEM |")
    print("|---|---|---|---|---|---|")
    for ax, off in zip(axes, offsets):
        ic = (m - 1) / 2 + off * 1000.0 / dxh
        i0 = int(round(ic))
        s_h = np.arange(m) * dxh / 1000.0
        # fine DEM line along the same vertex column
        t = np.linspace(0, m - 1, 9000 // 5 + 1)
        xf = np.interp(t, np.arange(m), xh[:, i0])
        yf = np.interp(t, np.arange(m), yh[:, i0])
        zf = sample(xf, yf)
        sf = t * dxh / 1000.0
        z_lr_line = zl_on_h[:, i0]
        ax.plot(sf, zf, color="#b5b2a8", lw=3.0, label=f"DEM ({dem_res:.0f} m pixels, sampled every 5 m)")
        ax.plot(s_h, zh[:, i0], color=INK, lw=1.2, label="HR mesh surface (30 m)")
        ax.plot(s_h, z_lr_line, color=SERIES[0], lw=1.8, label="LR mesh surface (120 m)")
        if i0 % 4 == 0:
            ax.plot(s_h[::4], zh[::4, i0], "o", ms=3, color=SERIES[0])
        ax.set_ylabel("elevation (m ASL)")
        ax.set_title(f"{off:+.0f} km cross-stream (wind left → right)", loc="left")
        for name, lo, hi in (("ridge 1", 3.0, 4.2), ("ridge 2", 4.6, 5.6)):
            kf, kh = (sf >= lo) & (sf <= hi), (s_h >= lo) & (s_h <= hi)
            d, hmax, lmax = zf[kf].max(), zh[kh, i0].max(), z_lr_line[kh].max()
            print(f"| {off:+.0f} km | {name} | {d:.1f} | {hmax:.1f} | {lmax:.1f} | {lmax - d:+.1f} m |")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[-1].set_xlabel("streamwise distance in AoI (km)")
    axes[-1].set_xlim(0, 9)
    fig.suptitle("AoI terrain along the flow sections: DEM vs HR vs LR mesh", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "terrain_sections.png", dpi=150)
    plt.close(fig)

    # ---- maps: elevation error, slopes, slope histograms
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
    ext = (0, 9, 0, 9)
    lim = np.percentile(np.abs(err), 99.5)
    im = ax[0].imshow(err, origin="lower", cmap=DIVERGING, vmin=-lim, vmax=lim, extent=ext)
    fig.colorbar(im, ax=ax[0], shrink=0.85, label="LR − HR elevation (m)")
    ax[0].set_title("Elevation error of the 120 m surface", loc="left")
    vmax = max(sh.max(), 0.6)
    for k, (s, title) in enumerate(((sh, "Slope, HR 30 m"), (sl, "Slope, LR 120 m")), start=1):
        im = ax[k].imshow(s, origin="lower", cmap="magma_r", vmin=0, vmax=vmax, extent=ext)
        ax[k].contour(np.linspace(0, 9, s.shape[1]), np.linspace(0, 9, s.shape[0]), s,
                      levels=[SLOPE_SEP], colors=SERIES[1], linewidths=0.8)
        ax[k].set_title(title + f"  (orange: slope {SLOPE_SEP})", loc="left")
        fig.colorbar(im, ax=ax[k], shrink=0.85, label="|∇z|")
    for k in range(3):
        ax[k].set_xlabel("cross-stream (km)")
        ax[k].grid(False)
    ax[0].set_ylabel("streamwise (km), inlet at bottom")
    bins = np.linspace(0, vmax, 50)
    ax[3].hist(sh.ravel(), bins=bins, density=True, histtype="step", color=INK, lw=1.6, label="HR 30 m")
    ax[3].hist(sl.ravel(), bins=bins, density=True, histtype="step", color=SERIES[0], lw=1.6, label="LR 120 m")
    ax[3].axvline(SLOPE_SEP, color=SERIES[1], lw=1, ls="--")
    ax[3].set_yscale("log")
    ax[3].set_xlabel("slope |∇z|")
    ax[3].set_ylabel("density")
    ax[3].legend()
    ax[3].set_title("Slope distribution in AoI", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "terrain_maps.png", dpi=150)
    plt.close(fig)
    print("\nwrote report/terrain_sections.png, report/terrain_maps.png")


if __name__ == "__main__":
    main()
