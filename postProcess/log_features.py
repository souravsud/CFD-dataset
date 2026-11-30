#!/usr/bin/env python3
"""
log_features.py - classify HR cases from their simpleFoam residual histories.

Reads only the tail of every case's log.simpleFoam (no fields, no meshes, no
core-hours) and computes, per field, over the last WINDOW iterations of the run:

  last     final initial residual
  medlog   median log10(initial residual)            -> how low it sits
  slope    trend of log10(residual), decades / 1000 it -> still falling / rising / flat
  spread   std of log10(residual) after removing trend -> how much it oscillates

Fields: Ux Uy Uz p k epsilon (p = first pressure solve of each iteration, the one
residualControl checks) plus the local continuity error.

Then prints the features of the 7 restart-tested cases next to their observed
behaviour (A stationary / B shifted once / C oscillating wake / D still drifting)
and the population quantiles, so you can see whether the logs separate the classes.
No classifier is fitted: 7 labelled cases are far too few for that.

Run on the login node (reads ~2.5 MB per case, a few minutes in total):
    module load SciPy-bundle/2025.06-gfbf-2025a
    python3 log_features.py /projects/F202511947CPCAA2/1_CFD_Dataset --out log_features.csv
"""
import argparse, csv, os, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

WINDOW = 2000                 # iterations at the end of the run
TAIL_BYTES = 3_000_000        # ~1 kB per iteration in these logs -> covers the window
FIELDS = ("Ux", "Uy", "Uz", "p", "k", "epsilon")

LABELS = {                    # from the restart test (convcheck_20261015)
    "case_01358_": "A", "case_01357_": "A",
    "case_01349_": "B", "case_01356_": "B",
    "case_01350_": "C",
    "case_01347_": "D", "case_01355_": "D",
}

RE_TIME = re.compile(r"^Time = (\d+)\s*$")
RE_SOLVE = re.compile(r"Solving for (\w+), Initial residual = ([0-9.eE+-]+)")
RE_CONT = re.compile(r"time step continuity errors : sum local = ([0-9.eE+-]+)")


def read_tail(path, nbytes):
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        fh.seek(max(0, size - nbytes))
        raw = fh.read()
    return raw.replace(b"\x00", b"").decode(errors="ignore")


def parse(text):
    """Return {field: [(iteration, residual)]}, continuity list, converged flag, last iteration."""
    series = {f: [] for f in FIELDS}
    cont = []
    it, p_done, c_done = None, False, False
    for line in text.splitlines():
        m = RE_TIME.match(line)
        if m:
            it, p_done, c_done = int(m.group(1)), False, False
            continue
        if it is None:
            continue                      # partial first iteration in the tail
        m = RE_SOLVE.search(line)
        if m:
            f, v = m.group(1), float(m.group(2))
            if f == "p":
                if p_done:
                    continue              # skip non-orthogonal corrector solves
                p_done = True
            if f in series and v > 0:
                series[f].append((it, v))
            continue
        m = RE_CONT.search(line)
        if m and not c_done:
            c_done = True
            v = float(m.group(1))
            if v > 0:
                cont.append((it, v))
    return series, cont, "SIMPLE solution converged" in text, it


def stats(pairs, last_it):
    pairs = [(i, v) for i, v in pairs if last_it - i < WINDOW]
    if len(pairs) < 20:
        return dict(last=np.nan, medlog=np.nan, slope=np.nan, spread=np.nan)
    x = np.array([i for i, _ in pairs], float)
    y = np.log10([v for _, v in pairs])
    a, b = np.polyfit(x, y, 1)
    resid = y - (a * x + b)
    return dict(last=pairs[-1][1], medlog=float(np.median(y)), slope=float(a * 1000), spread=float(resid.std()))


def one_case(d):
    log = d / "log.simpleFoam"
    if not log.exists():
        return None
    try:
        series, cont, conv, last_it = parse(read_tail(log, TAIL_BYTES))
    except Exception as exc:
        return {"case": d.name, "error": str(exc)}
    if last_it is None:
        return {"case": d.name, "error": "no iterations found"}
    row = {"case": d.name, "converged": int(conv), "last_iter": last_it,
           "n_window": sum(1 for i, _ in series["p"] if last_it - i < WINDOW)}
    for f in FIELDS:
        for k, v in stats(series[f], last_it).items():
            row[f"{f}_{k}"] = v
    for k, v in stats(cont, last_it).items():
        row[f"cont_{k}"] = v
    return row


def label_of(name):
    return next((lab for pre, lab in LABELS.items() if name.startswith(pre)), "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases_root", type=Path)
    ap.add_argument("--out", default="log_features.csv")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    dirs = sorted(p for p in a.cases_root.glob("case_*") if p.is_dir())
    print(f"reading {len(dirs)} case logs ...", file=sys.stderr)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for r in ex.map(one_case, dirs, chunksize=8) if r]
    errs = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    for r in rows:
        r["label"] = label_of(r["case"])

    keys = ["case", "label", "converged", "last_iter", "n_window"] + \
           [f"{f}_{s}" for f in FIELDS + ("cont",) for s in ("last", "medlog", "slope", "spread")]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} cases ({len(errs)} unreadable)", file=sys.stderr)
    for e in errs[:10]:
        print(f"  ! {e['case']}: {e['error']}", file=sys.stderr)

    show = [("p", "medlog"), ("p", "slope"), ("p", "spread"),
            ("k", "medlog"), ("k", "slope"), ("k", "spread"),
            ("Uz", "medlog"), ("Uz", "spread"), ("cont", "medlog")]
    hdr = " ".join(f"{f+'_'+s:>10}" for f, s in show)

    print("\nRestart-tested cases (A stationary | B shifted once | C oscillating wake | D still drifting)")
    print(f"{'case':<14}{'cls':>4}{'conv':>5}{'iter':>7} {hdr}")
    for r in sorted((r for r in rows if r["label"]), key=lambda r: (r["label"], r["case"])):
        vals = " ".join(f"{r[f'{f}_{s}']:10.3f}" for f, s in show)
        print(f"{r['case'][:12]:<14}{r['label']:>4}{r['converged']:>5}{r['last_iter']:>7} {vals}")

    for conv, name in ((1, "converged"), (0, "ran to cap")):
        sub = [r for r in rows if r["converged"] == conv]
        if not sub:
            continue
        print(f"\nPopulation, {name} (n={len(sub)}): 10th / 50th / 90th percentile")
        for f, s in show:
            v = np.array([r[f"{f}_{s}"] for r in sub], float)
            v = v[np.isfinite(v)]
            if v.size:
                q = np.percentile(v, [10, 50, 90])
                print(f"   {f+'_'+s:<14} {q[0]:9.3f} {q[1]:9.3f} {q[2]:9.3f}")


if __name__ == "__main__":
    main()
