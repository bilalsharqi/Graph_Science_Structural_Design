# -*- coding: utf-8 -*-
"""Run the timing units of one timing run, one after the other and one process at a time.

The units are listed in studies/timing_plan.txt, one per line, as timing.py takes them. A token rep=<k> tells repeated
lines apart. The units that are done are listed in results/timing/<pass>/done.txt and are skipped, and no new unit
starts after <budget> seconds, so a timing run can be made in several sessions.

Records are read and written in the folder named by the environment variable RESULTS_DIR (results by default).
The exit code is 1 when a unit failed, and 0 otherwise.
Usage: python3 studies/timing_runner.py <pass> <budget in seconds>"""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PASS, BUDGET = sys.argv[1], float(sys.argv[2])
plan = [l.strip() for l in (HERE / "studies" / "timing_plan.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
ddir = HERE / os.environ.get("RESULTS_DIR", "results") / "timing" / PASS
ddir.mkdir(parents=True, exist_ok=True)
done_f = ddir / "done.txt"
done = set(done_f.read_text().splitlines()) if done_f.exists() else set()
t0 = time.time()
n_run, failed = 0, False
for unit in plan:
    if unit in done:
        continue
    if time.time() - t0 > BUDGET:
        break
    args = [a for a in unit.split() if not a.startswith("rep=")]      # rep=<k> tells repeated lines apart
    r = subprocess.run([sys.executable, str(HERE / "studies" / "timing.py"), PASS] + args, cwd=HERE,
                       capture_output=True, text=True)
    out = [l for l in (r.stdout + r.stderr).splitlines() if "Warn" not in l]
    print(unit, "|", out[-1] if out else "", flush=True)
    if r.returncode != 0:
        print("\n".join(out[-8:]), flush=True)
        failed = True
        break
    with open(done_f, "a") as f:
        f.write(unit + "\n")
    n_run += 1
left = [u for u in plan if u not in set(done_f.read_text().splitlines() if done_f.exists() else [])]
print(f"ran {n_run} units in {time.time() - t0:.0f} s, {len(left)} left" + (", stopped at a unit that failed" if failed else ""), flush=True)
sys.exit(1 if failed else 0)
