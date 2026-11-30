"""Draw the actual mesh (vertices as blockMesh places them) for variants.

    python mesh_slices.py A1 B2 B3

Vertices come from system/blockMeshDict: ground (n²), first-layer tops (n²),
sky (n²). Each upper block is a straight edge from first-layer top to sky with
points spaced by its multiGrading, which is reproduced here with the same
section/cell rounding as terrain_mesh.utils.create_blockMesh_spacing.

Writes report/mesh_section_<tag>.png  streamwise section through the ridges, 1:1
       report/mesh_closeup_<tag>.png  close-up of crest 2 and the lee, 1:1
       report/mesh_column_<tag>.png   cell height and growth ratio up a flat column
"""
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
from terrain_mesh.utils import create_blockMesh_spacing

from compare import INK, MUTED, OUT, RUNS, SERIES

AOI_CELLS = 75


def read_mesh(name):
    txt = (RUNS / name / "system" / "blockMeshDict").read_text()
    vb = txt[txt.index("vertices"):txt.index("blocks")]
    v = np.array(re.findall(r"\(\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\)", vb), dtype=float)
    n1 = int(round(np.sqrt(len(v) / 3)))
    assert 3 * n1 * n1 == len(v), (len(v), n1)
    ground, top1, sky = (v[k * n1 * n1:(k + 1) * n1 * n1].reshape(n1, n1, 3) for k in range(3))
    m = re.search(r"\(1 1 (\d+)\) multiGrading \(1 1 \((.*?)\)\)\s*$", txt, re.M)
    nup = int(m.group(1))
    spec = [tuple(map(float, s.split())) for s in re.findall(r"\(([^()]*)\)", m.group(2))]
    s = create_blockMesh_spacing(nup + 1, spec)               # 0..1 along each upper edge
    pts = np.concatenate([ground[..., None, :], top1[..., None, :] + s[None, None, :, None] *
                          (sky - top1)[..., None, :]], axis=2)  # (n1, n1, nz+1, 3)
    return pts


def frame(pts):
    n1 = pts.shape[0]
    nb = (n1 - 1 - AOI_CELLS) // 2
    g = pts[..., 0, :2]
    es = g[nb + 1, n1 // 2] - g[nb, n1 // 2]
    es /= np.linalg.norm(es)
    origin = g[nb, n1 // 2]
    return nb, es, origin


def section(pts, frac=0.5):
    """Vertex column line along the flow (rows) at cross-stream fraction of the AoI."""
    nb, es, origin = frame(pts)
    i = nb + int(round(frac * AOI_CELLS))
    line = pts[:, i]                                          # (n1, nz+1, 3)
    s = (line[..., :2] - origin) @ es                         # streamwise metres from AoI entrance
    return s, line[..., 2]


def draw(ax, s, z, color, lw=0.35):
    for k in range(z.shape[1]):
        ax.plot(s[:, k], z[:, k], color=color, lw=lw)
    for j in range(z.shape[0]):
        ax.plot(s[j], z[j], color=color, lw=lw)
    ax.fill_between(s[:, 0], z[:, 0].min() - 200, z[:, 0], color="#c9c5bb", zorder=3, lw=0)
    ax.plot(s[:, 0], z[:, 0], color=INK, lw=0.9, zorder=4)


def main():
    names = sys.argv[1:]
    tag = "".join(names)
    meshes = {n: read_mesh(n) for n in names}
    secs = {n: section(p) for n, p in meshes.items()}

    # --- full ridge zone, true scale
    s0, s1 = 2500.0, 6500.0
    zg = secs[names[0]][1][:, 0]
    sg = secs[names[0]][0][:, 0]
    k = (sg >= s0) & (sg <= s1)
    zlo, zhi = zg[k].min() - 20, zg[k].max() + 450
    w = 16.0
    h = w * (zhi - zlo) / (s1 - s0)
    fig, axes = plt.subplots(len(names), 1, figsize=(w + 1, len(names) * (h + 0.6) + 0.6), sharex=True)
    for ax, n in zip(np.atleast_1d(axes), names):
        s, z = secs[n]
        draw(ax, s, z, SERIES[names.index(n)])
        ax.set_aspect("equal")
        ax.set_xlim(s0, s1)
        ax.set_ylim(zlo, zhi)
        ax.grid(False)
        ax.set_ylabel("z (m ASL)")
        ax.set_title(f"{n}: {z.shape[1] - 1} levels", loc="left")
    np.atleast_1d(axes)[-1].set_xlabel("streamwise distance in AoI (m), wind left → right")
    fig.suptitle("Mesh on the AoI centre line through the ridges — true scale (1:1)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / f"mesh_section_{tag}.png", dpi=170)
    plt.close(fig)

    # --- close-up around crest 2 and its lee, true scale
    crest = sg[k][np.argmax(np.where((sg[k] > 4500) & (sg[k] < 5600), zg[k], -1e9))]
    c0, c1 = crest - 300, crest + 700
    zc = zg[(sg >= c0) & (sg <= c1)]
    zlo, zhi = zc.min() - 10, zc.max() + 280
    fig, axes = plt.subplots(1, len(names), figsize=(5.4 * len(names), 5.4 * (zhi - zlo) / (c1 - c0) + 1.2),
                             sharey=True)
    for ax, n in zip(np.atleast_1d(axes), names):
        s, z = secs[n]
        draw(ax, s, z, SERIES[names.index(n)], lw=0.6)
        ax.set_aspect("equal")
        ax.set_xlim(c0, c1)
        ax.set_ylim(zlo, zhi)
        ax.grid(False)
        ax.set_title(n, loc="left")
        ax.set_xlabel("streamwise (m)")
    np.atleast_1d(axes)[0].set_ylabel("z (m ASL)")
    fig.suptitle("Crest 2 and lee, true scale (1:1)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / f"mesh_closeup_{tag}.png", dpi=170)
    plt.close(fig)

    # --- cell heights up the flattest AoI column
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for n, p in meshes.items():
        nb, _, _ = frame(p)
        g = p[nb:nb + AOI_CELLS + 1, nb:nb + AOI_CELLS + 1, 0, 2]
        rel = np.array([[np.ptp(g[j:j + 2, i:i + 2]) for i in range(AOI_CELLS)] for j in range(AOI_CELLS)])
        j, i = np.unravel_index(rel.argmin(), rel.shape)
        col = p[nb + j, nb + i, :, 2]
        dz = np.diff(col)
        zc = 0.5 * (col[1:] + col[:-1]) - col[0]
        st = dict(color=SERIES[names.index(n)], marker="o", ms=2.5, lw=1.2, label=f"{n} ({len(dz)} levels)")
        a1.plot(dz, zc, **st)
        a2.plot(dz[1:] / dz[:-1], zc[1:], **st)
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlabel("cell height Δz (m)")
    a1.set_ylabel("cell-centre height above ground (m)")
    a1.legend()
    a1.set_title("Cell height, flattest AoI column", loc="left")
    a2.axvspan(1 / 1.1, 1.1, color="#e4e3de", lw=0)
    a2.axvline(1.0, color=MUTED, lw=0.8)
    a2.set_xlabel("Δz(k) / Δz(k−1)   (shaded: within ×1.1)")
    a2.set_title("Growth ratio between adjacent cells", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / f"mesh_column_{tag}.png", dpi=150)
    plt.close(fig)
    print(f"wrote report/mesh_section_{tag}.png, mesh_closeup_{tag}.png, mesh_column_{tag}.png")


if __name__ == "__main__":
    main()
