#!/usr/bin/env python3
"""Fetch only the small files of finished LR cases: log.* (solver logs), slurm-*.out,
and the cluster's case_status.json. No time steps, no postProcessing/.

The cluster's case_status.json is the copy uploaded before sbatch (Allrun never
updates it), so it is saved as case_status.remote.json: overwriting the local
case_status.json with it would drop submitted/job_id and make the orchestrator
copy and submit the case again.

Job states are refreshed first (squeue/sacct via ssh); by default only cases whose
job has left the queue (COMPLETED, FAILED, TIMEOUT, CANCELLED, ...) are fetched.

    python fetch_lr_logs.py                 # all finished cases in the LR cases dir
    python fetch_lr_logs.py CASE_DIR ...    # these cases, whatever their state
"""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

import orchestrator_lr as lr   # noqa: E402

orch = lr.orch
ACTIVE = ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED")


def generator():
    return lr.LRCaseGenerator(template_path=str(orch.TEMPLATE_PATH), input_dir=str(orch.INPUT_DATA_DIR),
                              output_dir=str(orch.CASES_DIR), cluster_path=orch.CLUSTER_PATH,
                              config_path=str(orch.CONFIG_PATH))


def refresh_state(g, case):
    st = g.get_status(case) or {}
    job_id = st.get("job_id")
    if not job_id:
        return None
    state = str(g.check_job_status(job_id)).upper()
    g.update_status(case, {"job_status": state, "last_checked": datetime.now().isoformat()})
    return state


def fetch_small_files(g, case):
    remote = f"{orch.CLUSTER_PATH}/{case.name}"
    g.fetch_case_results(case, fetch_last_timestep=False, fetch_postprocessing=False,
                         fetch_logs=True, extra_files=["slurm-*.out"])
    r = subprocess.run(["rsync", "-az", f"{g.cluster_host}:{remote}/case_status.json",
                        str(case / "case_status.remote.json")], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"    ⚠ case_status.json not fetched: {r.stderr.strip()}")
    g.update_status(case, {"logs_fetched": True})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", type=Path)
    a = ap.parse_args()
    g = generator()
    explicit = bool(a.cases)
    cases = [c.resolve() for c in a.cases] or sorted(p for p in orch.CASES_DIR.glob("case_*") if p.is_dir())
    n = 0
    for case in cases:
        state = refresh_state(g, case)
        if not explicit and (state is None or state.split()[0] in ACTIVE):
            continue
        print(f"[{state}] {case.name}")
        fetch_small_files(g, case)
        n += 1
    print(f"fetched logs for {n} case(s)")


if __name__ == "__main__":
    main()
