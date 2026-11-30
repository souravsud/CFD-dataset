"""Streamwise vertical sections through the AoI (across the Perdigão ridges).

    python sections.py --ref A3 A1 A2 A3 [--offsets -2 0 2]

For each cross-stream offset (km from the AoI centre line) writes
  report/sec<off>_contours.png  |U| sections per case + differences vs ref
  report/sec<off>_profiles.png  |U| at 50 m AGL along the line + |U| and k
                                profiles at upstream / crest / valley / crest / lee
Sections are in (streamwise distance, height ASL); all cases are interpolated
to the reference's AoI cell rows and to fixed heights AGL before differencing.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from compare import DIVERGING, GRID, MUTED, OUT, U_REF, load, pct, style_for

AOI_KM = 9.0
AGL = np.concatenate([np.linspace(0, 100, 41), np.linspace(102.5, 1000, 360)])
PROFILE_TOP = 500.0


class Line:
    """One streamwise column line of a case, on the case's own AoI rows."""

    def __init__(self, case, offset_m):
        n = case.n
        aoi_n = n - 2 * case.nb
        dx = AOI_KM * 1000.0 / aoi_n
        # cross-stream index (columns are cross-stream, rows streamwise)
        ic = (n - 1) / 2 + offset_m / dx
        i0 = int(np.floor(ic))
        w = ic - i0
        rows = np.arange(case.nb, n - case.nb)
        self.s = (rows - case.nb + 0.5) * dx / 1000.0        # km from AoI entrance

        def col(f):
            return (1 - w) * f[rows, i0] + w * f[rows, i0 + 1]

        self.agl = col(case.agl)
        self.ground = col(case.ground)
        self.speed = col(case.speed)
        self.k = col(case.k)

    def on_agl(self, field, at_wall=None):
        """(ns, nz) -> (ns, len(AGL)); optional value imposed at the ground."""
        out = np.empty((len(self.s), len(AGL)))
        for j in range(len(self.s)):
            z, f = self.agl[j], field[j]
            if at_wall is not None:
                z, f = np.r_[0.0, z], np.r_[at_wall, f]
            out[j] = np.interp(AGL, z, f)
        return out

    def resample(self, s_new):
        """Interpolate the AGL-gridded speed/k and ground to other streamwise points."""
        sp, kk = self.on_agl(self.speed, 0.0), self.on_agl(self.k)
        f = lambda a: np.stack([np.interp(s_new, self.s, a[:, m]) for m in range(a.shape[1])], 1)
        return f(sp), f(kk), np.interp(s_new, self.s, self.ground)


def stations(s, ground):
    """Upstream, crest 1, valley, crest 2, lee — from the reference terrain."""
    mid = (s > 1.5) & (s < 7.5)
    peaks = [j for j in range(1, len(s) - 1)
             if mid[j] and ground[j] >= ground[j - 1] and ground[j] >= ground[j + 1]]
    peaks = sorted(peaks, key=lambda j: -ground[j])
    c1 = peaks[0]
    c2 = next(j for j in peaks[1:] if abs(s[j] - s[c1]) > 0.8)
    c1, c2 = sorted((c1, c2))
    valley = c1 + int(np.argmin(ground[c1:c2 + 1]))
    up = int(np.argmin(np.abs(s - (s[c1] - 1.5))))
    lee = int(np.argmin(np.abs(s - (s[c2] + 1.0))))
    return [("upstream", up), ("crest 1", c1), ("valley", valley), ("crest 2", c2), ("lee", lee)]


def contour_figure(lines, ref, order, off_km, tag):
    names = list(lines)
    others = [n for n in names if n != ref]
    s_ref = lines[ref].s
    ref_sp = lines[ref].on_agl(lines[ref].speed, 0.0)
    g_ref = lines[ref].ground
    zmax = g_ref.max() + 700

    fig, axes = plt.subplots(2, len(names), figsize=(4.4 * len(names), 7.4),
                             sharex=True, sharey=True, squeeze=False)
    levels = np.linspace(0, 14, 29)
    for ax, n in zip(axes[0], [ref] + others):
        L = lines[n]
        sp = L.on_agl(L.speed, 0.0)
        S, A = np.meshgrid(L.s, AGL, indexing="ij")
        cf = ax.contourf(S, A + L.ground[:, None], sp, levels=levels, cmap="viridis", extend="max")
        ax.contour(S, A + L.ground[:, None], sp, levels=[2, 4, 6, 8, 10, 12], colors="white",
                   linewidths=0.5, alpha=0.6)
        ax.fill_between(L.s, 0, L.ground, color="#8a8478", zorder=3)
        ax.set_title(n, loc="left")
        ax.grid(False)
    fig.colorbar(cf, ax=axes[0].tolist(), shrink=0.9, label="|U| (m/s)")

    lim = 20.0
    for ax, n in zip(axes[1], [None] + others):
        if n is None:
            ax.set_visible(False)
            continue
        sp, _, _ = lines[n].resample(s_ref)
        d = pct(sp - ref_sp)
        S, A = np.meshgrid(s_ref, AGL, indexing="ij")
        im = ax.contourf(S, A + g_ref[:, None], d, levels=np.linspace(-lim, lim, 41), cmap=DIVERGING,
                         extend="both")
        ax.fill_between(s_ref, 0, g_ref, color="#8a8478", zorder=3)
        ax.set_title(f"{n} − {ref}", loc="left")
        ax.grid(False)
    fig.colorbar(im, ax=axes[1].tolist(), shrink=0.9, label=f"Δ|U| (% of {U_REF:.0f} m/s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("height ASL (m)")
    for ax in axes[1]:
        ax.set_xlabel("streamwise distance in AoI (km)")
    axes[0, 0].set_ylim(max(g_ref.min() - 50, 0), zmax)
    axes[0, 0].set_xlim(0, AOI_KM)
    fig.suptitle(f"Streamwise section, {off_km:+.0f} km cross-stream from AoI centre (wind left → right)",
                 x=0.01, ha="left", fontweight="bold")
    fig.savefig(OUT / f"{tag}_contours.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def profile_figure(lines, ref, order, off_km, tag):
    s_ref, g_ref = lines[ref].s, lines[ref].ground
    st = stations(s_ref, g_ref)
    names = [ref] + [n for n in lines if n != ref]
    resampled = {n: lines[n].resample(s_ref) for n in names}

    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(3, len(st), height_ratios=[1.0, 1.4, 1.4], hspace=0.38)
    ax0 = fig.add_subplot(gs[0, :])
    ia = int(np.argmin(np.abs(AGL - 50.0)))
    for n in names:
        ax0.plot(s_ref, resampled[n][0][:, ia], label=n, **style_for(n, order))
    axt = ax0.twinx()
    axt.fill_between(s_ref, g_ref.min() - 20, g_ref, color=GRID, zorder=0)
    axt.set_ylabel("terrain (m ASL)", color=MUTED)
    axt.grid(False)
    ax0.set_zorder(axt.get_zorder() + 1)
    ax0.patch.set_visible(False)
    for label, j in st:
        ax0.axvline(s_ref[j], color=MUTED, lw=0.8, ls=":")
        ax0.text(s_ref[j], 1.02, label, transform=ax0.get_xaxis_transform(), ha="center",
                 fontsize=9, color=MUTED)
    ax0.set_xlim(0, AOI_KM)
    ax0.set_xlabel("streamwise distance in AoI (km)")
    ax0.set_ylabel("|U| at 50 m AGL (m/s)")
    ax0.legend(ncol=len(names), loc="lower left")

    top = AGL <= PROFILE_TOP
    for c, (label, j) in enumerate(st):
        for r, (key, xl) in enumerate(((0, "|U| (m/s)"), (1, "k (m²/s²)"))):
            ax = fig.add_subplot(gs[r + 1, c])
            for n in names:
                ax.plot(resampled[n][key][j, top], AGL[top], label=n, **style_for(n, order))
            ax.set_xlabel(xl)
            if c == 0:
                ax.set_ylabel("height AGL (m)")
            if r == 0:
                ax.set_title(f"{label}  (s = {s_ref[j]:.2f} km, {g_ref[j]:.0f} m)", loc="left", fontsize=10)
    fig.suptitle(f"Profiles along the {off_km:+.0f} km section", x=0.01, ha="left", fontweight="bold")
    fig.savefig(OUT / f"{tag}_profiles.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # numbers: |U| difference vs ref at the stations, 10/50/100 m AGL
    rows = []
    for label, j in st:
        for h in (10.0, 50.0, 100.0):
            m = int(np.argmin(np.abs(AGL - h)))
            ref_v = resampled[ref][0][j, m]
            rows.append((label, h, ref_v,
                         {n: pct(resampled[n][0][j, m] - ref_v) for n in names if n != ref}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--offsets", type=float, nargs="+", default=[-2.0, 0.0, 2.0], help="km")
    ap.add_argument("--no-hr", action="store_true")
    ap.add_argument("variants", nargs="+")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    order = list(dict.fromkeys(a.variants))
    names = order + ([] if a.no_hr else ["HR"])
    cases = {n: load(n) for n in names}
    for off in a.offsets:
        tag = f"sec{off:+.0f}km_ref{a.ref}"
        lines = {n: Line(c, off * 1000.0) for n, c in cases.items()}
        contour_figure(lines, a.ref, order, off, tag)
        rows = profile_figure(lines, a.ref, order, off, tag)
        others = [n for n in names if n != a.ref]
        print(f"\n### Section {off:+.0f} km: Δ|U| vs {a.ref} at stations (% of {U_REF:.0f} m/s)\n")
        print(f"| station | AGL | {a.ref} |U| (m/s) | " + " | ".join(others) + " |")
        print("|---|---|---|" + "---|" * len(others))
        for label, h, rv, d in rows:
            print(f"| {label} | {h:.0f} m | {rv:.2f} | " + " | ".join(f"{d[n]:+.1f}" for n in others) + " |")
        print(f"\nwrote report/{tag}_contours.png, report/{tag}_profiles.png")


if __name__ == "__main__":
    main()
