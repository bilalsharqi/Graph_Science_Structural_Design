# -*- coding: utf-8 -*-
"""Run a list of studies, a few at a time.

The list has one task per line with tabs between its parts:
    <record that the task writes>   <command>   <records that the task needs, separated by commas (optional)>
A task whose record exists is skipped, so a list that was interrupted continues where it stopped. A task starts when
the records that it needs exist. The output of each task goes to logs/<results folder>/queue/.

Records are read and written in the folder named by the environment variable RESULTS_DIR (results by default).
The exit code is 1 when a task failed or could not start, and 0 otherwise.
Usage: python3 studies/run_queue.py <list> [number of tasks at a time]"""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RES = HERE / os.environ.get("RESULTS_DIR", "results")
LOGS = HERE / "logs" / RES.name / "queue"
LOGS.mkdir(parents=True, exist_ok=True)
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2

tasks = []                                         # (record, command, needed records)
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.strip() and not line.startswith("#"):
        parts = [p.strip() for p in line.split("\t")]
        needs = [n for n in parts[2].split(",") if n] if len(parts) > 2 else []
        tasks.append((parts[0], parts[1], needs))

waiting = [t for t in tasks if not (RES / t[0]).exists()]
print(f"{len(tasks)} tasks, {len(tasks) - len(waiting)} already done, results in {RES}", flush=True)
running, failed, t0 = [], [], time.time()
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

while waiting or running:
    # start the tasks whose needed records exist
    for task in list(waiting):
        if len(running) >= workers:
            break
        record, command, needs = task
        if all((RES / n).exists() for n in needs):
            log = open(LOGS / (record.replace("/", "__") + ".log"), "w")
            args = command.split()
            if args[0] in ("python", "python3"):
                args[0] = sys.executable                # the python that runs this queue, on every operating system
            running.append((task, subprocess.Popen(args, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT), log))
            waiting.remove(task)
            print(f"[{(time.time() - t0) / 3600:6.2f} h] started   {command}", flush=True)
    # collect the tasks that ended
    for item in list(running):
        task, process, log = item
        if process.poll() is not None:
            running.remove(item)
            log.close()
            ok = process.returncode == 0
            if not ok:
                failed.append(task)
            print(f"[{(time.time() - t0) / 3600:6.2f} h] {'finished ' if ok else 'FAILED   '} {task[1]}", flush=True)
    if not running and not any(all((RES / n).exists() for n in t[2]) for t in waiting):
        break                                      # the tasks left need a record that no task will write
    time.sleep(5)

print(f"\ndone in {(time.time() - t0) / 3600:.2f} h. Failed: {len(failed)}. Not started: {len(waiting)}.")
for task in failed:
    print(f"  failed        {task[1]}   (output in {LOGS / (task[0].replace('/', '__') + '.log')})")
for task in waiting:
    print(f"  not started   {task[1]}   needs {[n for n in task[2] if not (RES / n).exists()]}")
sys.exit(1 if failed or waiting else 0)
