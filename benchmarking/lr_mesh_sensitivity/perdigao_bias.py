"""Perdigão LR vs HR: signed |U| bias and RMS (m/s) on the 75x75 AoI grid (HR 4x4 block-averaged).

    python perdigao_bias.py B2sig P_log P_prod

B2sig  = the LR the SR model was evaluated on (linear z0 smoothing, 1.1.0 boundary)
P_log  = B2sig + log z0 smoothing (production)
P_prod = P_log + legacy boundary matched to the HR (= production LR for this HR case)
"""
import sys
import numpy as np
from compare import load, inlet_law, ATTACHED_FRAC

HEIGHTS = (10.0, 46.0, 92.0, 184.0)
BANDS = {"entrance 0-15": (0, 15), "upstream 15-30": (15, 30), "ridges 30-48": (30, 48), "lee 48-75": (48, 75)}

hr = load("HR")
names = sys.argv[1:]
cases = {n: load(n) for n in names}
for mode in ("all", "attached"):
    print(f"\n### LR − HR |U|, m/s — {mode} points (bias / RMS)\n")
    print("| case | height | " + " | ".join(BANDS) + " | AoI |\n|---|---|" + "---|" * (len(BANDS) + 1))
    for n in names:
        for h in HEIGHTS:
            ref = hr.aoi_map(hr.speed, h)
            d = cases[n].aoi_map(cases[n].speed, h) - ref
            m = np.ones_like(d, bool) if mode == "all" else ref >= ATTACHED_FRAC * inlet_law(h)
            cells = []
            for lo, hi in list(BANDS.values()) + [(0, 75)]:
                s = d[lo:hi][m[lo:hi]]
                cells.append(f"{s.mean():+.2f} / {np.sqrt((s ** 2).mean()):.2f}")
            print(f"| {n} | {h:.0f} m | " + " | ".join(cells) + " |")
