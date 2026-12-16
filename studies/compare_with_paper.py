# -*- coding: utf-8 -*-
"""Compare the records of a rerun with the saved results of the paper.

Every number in a record of the rerun folder is compared with the same number in results/. Times are left out, since
they depend on the computer, and so are the timing runs and the study of other fields, which hold only times.
A number counts as different when it deviates by more than 1e-5 of its value.

While a rerun is under way the comparison reports the records that are there and lists the missing ones. With --final,
for a rerun that has ended, the comparison also covers the arrays of every record (lattices and member areas, NPZ) and
the summary (summary.json, times left out), requires every saved result of the paper to be there with finite numbers,
and ends with exit code 1 when anything is missing or differs.

Usage: python3 studies/compare_with_paper.py <rerun folder> [--final]
for example  python3 studies/compare_with_paper.py results_rerun"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
PAPER = HERE / "results"
FINAL = "--final" in sys.argv[1:]
RERUN = (HERE / [a for a in sys.argv[1:] if not a.startswith("--")][0]).resolve()
TOLERANCE = 1e-5
ONLY_TIMES = ("timing", "10_other_fields")                 # folders that hold only times
# Results that can differ on another processor (docs/rerun_everything.md, step 4): the three screening candidates that
# are mechanisms, which the paper sets aside, and one value close to zero in each of two records.
MECHANISM_CANDIDATES = ("voronoi__06", "voronoi__07", "voronoi__08")
ONE_VALUE = ("02_reference_designs/voronoi__mesh.json", "04_damage_analysis/voronoi__resistance.json")


def expected(folder, name, places):
    return ((folder == "08_candidate_screening" and name.split(".")[0] in MECHANISM_CANDIDATES)
            or (f"{folder}/{name}" in ONE_VALUE and len(places) == 1))


def is_time(key):
    """Fields that hold a time, a date, or a difference at round-off level."""
    return (key in ("provenance", "t", "times_note") or key.startswith("t_") or "wall" in key or "max_diff" in key
            or "reldiff" in key)


def numbers(record, path=""):
    """Every value of a record with its place in the record, times left out."""
    if isinstance(record, dict):
        for key, value in record.items():
            if not is_time(key):
                yield from numbers(value, f"{path}/{key}")
    elif isinstance(record, list):
        for i, value in enumerate(record):
            yield from numbers(value, f"{path}/{i}")
    else:
        yield path, record


def compare(new, old):
    """Number of values compared, largest relative difference, and the places that differ."""
    a, b = dict(numbers(new)), dict(numbers(old))
    largest, different = 0.0, sorted(set(a) ^ set(b))
    for place in set(a) & set(b):
        x, y = a[place], b[place]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            d = abs(x - y) / max(abs(x), abs(y), 1e-300) if x != y else 0.0
            largest = max(largest, d)
            if d > TOLERANCE or (FINAL and not math.isfinite(x) and math.isfinite(y)):
                different.append(place)
        elif x != y:
            different.append(place)
    return len(set(a) & set(b)), largest, different


def compare_arrays(new, old):
    """The arrays of two NPZ files: number of arrays compared, largest relative difference, and the arrays that differ."""
    a, b = np.load(new), np.load(old)
    largest, different = 0.0, sorted(set(a.files) ^ set(b.files))
    for name in sorted(set(a.files) & set(b.files)):
        x, y = np.asarray(a[name]), np.asarray(b[name])
        if x.shape != y.shape or not np.all(np.isfinite(x) | ~np.isfinite(y)):
            different.append(name)
        elif x.size and x.dtype.kind in "fiu":
            scale = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-300)
            d = float(np.nanmax(np.where(x == y, 0.0, np.abs(x.astype(float) - y) / scale)))
            largest = max(largest, d)
            if d > TOLERANCE:
                different.append(name)
        elif x.size and not np.array_equal(x, y):
            different.append(name)
    return len(set(a.files) & set(b.files)), largest, different


print(f"Results of {RERUN.name} against the saved results of the paper\n")
print(f"{'study':40s} {'records':>8s} {'values':>9s} {'largest difference':>19s} {'records that differ':>20s}")
total_different, missing = [], []
for folder in sorted(p for p in PAPER.iterdir() if p.is_dir() and p.name not in ONLY_TIMES and list(p.glob("*.json"))):
    n_records = n_values = 0
    largest, differ = 0.0, []
    for old in sorted(folder.glob("*.json")):
        new = RERUN / folder.name / old.name
        if not new.exists():
            missing.append(f"{folder.name}/{old.name}")
            continue
        n, d, places = compare(json.loads(new.read_text()), json.loads(old.read_text()))
        n_records += 1; n_values += n; largest = max(largest, d)
        if places:
            differ.append((old.name, places))
        old_npz = old.with_suffix(".npz")
        if FINAL and old_npz.exists():
            new_npz = new.with_suffix(".npz")
            if not new_npz.exists():
                missing.append(f"{folder.name}/{old_npz.name}")
                continue
            n, d, places = compare_arrays(new_npz, old_npz)
            n_values += n; largest = max(largest, d)
            if places:
                differ.append((old_npz.name, [f"array {x}" for x in places]))
    print(f"{folder.name:40s} {n_records:8d} {n_values:9d} {largest:19.1e} {len(differ):20d}")
    total_different += [(folder.name, name, places) for name, places in differ]

if FINAL:
    old, new = PAPER / "summary.json", RERUN / "summary.json"
    if not new.exists():
        missing.append("summary.json (python studies/summary.py)")
    else:
        def strip(r):
            """The summary without its times and without the candidates that are mechanisms."""
            r = {k: v for k, v in r.items() if k != "timing"}
            if "p8" in r:
                r["p8"] = {k: v for k, v in r["p8"].items() if k != "all"}
                r["p8"]["rows"] = [x for x in r["p8"]["rows"] if x["mechanisms"] == 0]
            return r
        n, d, places = compare(strip(json.loads(new.read_text())), strip(json.loads(old.read_text())))
        print(f"{'summary.json':40s} {1:8d} {n:9d} {d:19.1e} {int(bool(places)):20d}")
        if places:
            total_different.append((".", "summary.json", places))

as_expected = [x for x in total_different if expected(*x)]
total_different = [x for x in total_different if not expected(*x)]
if as_expected:
    print("\nRecords that may differ on another processor (docs/rerun_everything.md, step 4)")
    for folder, name, places in as_expected:
        print(f"  {folder}/{name}   {len(places)} values")
if total_different:
    print("\nRecords with a value that differs")
    for folder, name, places in total_different:
        print(f"  {folder}/{name}   {len(places)} values, first at {places[0]}")
else:
    print("\nEvery compared value agrees with the paper.")
if missing:
    print(f"\n{len(missing)} saved results of the paper are not in {RERUN.name} yet, for example {missing[0]}")
if FINAL:
    for name in missing:
        print(f"  missing   {name}")
    sys.exit(1 if total_different or missing else 0)
