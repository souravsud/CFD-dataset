"""LR terrain sampling test (sigma 1.2 DEM px / 4.0 roughness px): A1sig, B2sig.

    python sigma_compare.py terrain          # needs only the meshes' terrain maps
    python sigma_compare.py flow             # needs converged A1, A1_fromA3, A1sig, B2sig (+ B2)

flow: AoI |U| difference RMS (% of U_REF) at 50/100/150 m AGL per streamwise band
(AoI rows 0-15 entrance, 15-30 upstream, 30-48 ridges, 48-75 lee; = check_convergence.py
bands 0-1.8/1.8-3.6/3.6-5.8/5.8-9 km), all points and attached points (reference |U| >=
0.7 x inlet log law). Decision: B2sig - A1sig vs the noise floor A1_fromA3 - A1.
"""
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from compare import ATTACHED_FRAC, HEIGHTS, U_REF, U_STAR, KAPPA, Z0_EFF, load, run_stats
from terrain_resolution import HR_NB, aoi, dem_sampler, slope

BANDS = {"entrance 0-15": (0, 15), "upstream 15-30": (15, 30), "ridges 30-48": (30, 48), "lee 48-75": (48, 75)}
PAIRS = [  # (label, a, b, reference for the attached mask)
    ("noise floor A1_fromA3 − A1", "A1_fromA3", "A1", "A1"),
    ("**B2σ − A1σ** (decision)", "B2sig", "A1sig", "A1sig"),
    ("B2 − A1 (point-sampled, Group B)", "B2", "A1", "A1"),
    ("A1σ − A1 (terrain effect)", "A1sig", "A1", "A1"),
]


def terrain():
    xh, yh, zh = aoi("HRcheck", HR_NB)
    m = zh.shape[0]
    dxh = 9000.0 / (m - 1)
    jj, ii = np.meshgrid(np.arange(m) / 4.0, np.arange(m) / 4.0, indexing="ij")
    sample, _ = dem_sampler()
    surf = {}
    for name in ("A1", "A1sig"):
        xl, yl, zl = aoi(name, 20)
        assert np.allclose(xh[::4, ::4], xl), "AoI vertices must coincide"
        surf[name] = (zl, map_coordinates(zl, [jj, ii], order=1))
    print("### AoI terrain vs HR 30 m mesh surface (LR surface bilinear at every HR vertex)\n")
    print("| metric | A1 (point-sampled) | A1σ (σ=1.2 px) |\n|---|---|---|")
    rows = []
    for name in ("A1", "A1sig"):
        zl, zoh = surf[name]
        e = zoh - zh
        rows.append((np.sqrt((e ** 2).mean()), e.mean(), np.percentile(np.abs(e), 99), np.abs(e).max(),
                     zl.max(), slope(zl, 120.0).max(), 100 * (slope(zl, 120.0) > 0.3).mean()))
    labels = ["RMS LR−HR (m)", "mean LR−HR (m)", "p99 |LR−HR| (m)", "max |LR−HR| (m)",
              f"AoI max elevation (HR {zh.max():.1f}) (m)", f"max slope (HR {slope(zh, dxh).max():.2f})",
              f"area slope > 0.3 (HR {100 * (slope(zh, dxh) > 0.3).mean():.1f}%) (%)"]
    for k, lab in enumerate(labels):
        print(f"| {lab} | {rows[0][k]:.2f} | {rows[1][k]:.2f} |")

    print("\n### Ridge crests on the 3 streamwise sections (m ASL; lowering = LR − DEM)\n")
    print("| section | ridge | DEM (5 m) | HR mesh | A1 | A1σ | A1 lowering | A1σ lowering |")
    print("|---|---|---|---|---|---|---|---|")
    for off in (-2.0, 0.0, 2.0):
        i0 = int(round((m - 1) / 2 + off * 1000.0 / dxh))
        s_h = np.arange(m) * dxh / 1000.0
        t = np.linspace(0, m - 1, 9000 // 5 + 1)
        zf = sample(np.interp(t, np.arange(m), xh[:, i0]), np.interp(t, np.arange(m), yh[:, i0]))
        sf = t * dxh / 1000.0
        for rname, lo, hi in (("ridge 1", 3.0, 4.2), ("ridge 2", 4.6, 5.6)):
            kf, kh = (sf >= lo) & (sf <= hi), (s_h >= lo) & (s_h <= hi)
            d = zf[kf].max()
            a, b = surf["A1"][1][kh, i0].max(), surf["A1sig"][1][kh, i0].max()
            print(f"| {off:+.0f} km | {rname} | {d:.1f} | {zh[kh, i0].max():.1f} | {a:.1f} | {b:.1f} | "
                  f"{a - d:+.1f} | {b - d:+.1f} |")


def flow():
    names = sorted({n for _, a, b, r in PAIRS for n in (a, b, r)})
    cases = {n: load(n) for n in names}
    inlet = {h: U_STAR / KAPPA * np.log(1.0 + h / Z0_EFF) for h in HEIGHTS}
    maps = {n: {h: c.aoi_map(c.speed, h) for h in HEIGHTS} for n, c in cases.items()}
    results = {}
    for mode in ("all", "attached"):
        print(f"\n### |U| difference RMS, % of {U_REF:.0f} m/s — {mode} points\n")
        print("| pair | height | " + " | ".join(BANDS) + " | AoI |")
        print("|---|---|" + "---|" * (len(BANDS) + 1))
        for label, a, b, ref in PAIRS:
            for h in HEIGHTS:
                d = maps[a][h] - maps[b][h]
                mask = np.ones_like(d, bool) if mode == "all" else maps[ref][h] >= ATTACHED_FRAC * inlet[h]
                vals = []
                for lo, hi in BANDS.values():
                    sel = d[lo:hi][mask[lo:hi]]
                    vals.append(100 * np.sqrt(np.mean(sel ** 2)) / U_REF if sel.size else np.nan)
                vals.append(100 * np.sqrt(np.mean(d[mask] ** 2)) / U_REF)
                results[(mode, a, b, h)] = vals
                print(f"| {label} | {h:.0f} m | " + " | ".join(f"{v:.2f}" for v in vals) + " |")

    print("\n### Decision table: B2σ−A1σ | noise floor A1_fromA3−A1 | accepted Group B B2−A1 (RMS % of U_REF)")
    print("✓ = B2σ−A1σ ≤ noise floor; otherwise the quadrature excess sqrt(d²−noise²) is shown, and ≤B2 marks"
          " 'no worse than the point-sampled B2 you accepted' (within 0.25 %).")
    strict, vs_b2 = True, True
    for mode in ("all", "attached"):
        print(f"\n{mode}:\n\n| height | " + " | ".join(BANDS) + " |\n|---|" + "---|" * len(BANDS))
        for h in HEIGHTS:
            dec = results.get((mode, "B2sig", "A1sig", h))
            noise = results[(mode, "A1_fromA3", "A1", h)]
            b2 = results.get((mode, "B2", "A1", h))
            if dec is None:
                continue
            cells = []
            for d, n, g in zip(dec[:-1], noise[:-1], b2[:-1]):
                ok = d <= n
                strict &= ok
                no_worse = d <= g + 0.25
                vs_b2 &= no_worse
                tag = "✓" if ok else f"+{np.sqrt(d * d - n * n):.2f}" + (" ≤B2" if no_worse else " >B2")
                cells.append(f"{d:.2f} / {n:.2f} / {g:.2f} {tag}")
            print(f"| {h:.0f} m | " + " | ".join(cells) + " |")
    print(f"\nStrict verdict (every band/height at or below the noise floor): {'PASS' if strict else 'FAIL'}")
    print(f"Relative verdict (every band/height no worse than accepted B2−A1 + 0.25 %): {'PASS' if vs_b2 else 'FAIL'}")

    print("\n### Runs\n\n| variant | cells | iterations | converged | s/iter (12 ranks) | est. wall (h) |\n|---|---|---|---|---|---|")
    for n in [n for n in ("A1", "A1sig", "B2", "B2sig") if n in cases]:
        s = run_stats(n)
        print(f"| {n} | {s['cells']:,} | {s['iterations']} | {s['converged']} | {s['s_per_iter']:.2f} | {s['clock_s'] / 3600:.2f} |")


if __name__ == "__main__":
    {"terrain": terrain, "flow": flow}[sys.argv[1]]()
