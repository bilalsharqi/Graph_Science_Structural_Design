# -*- coding: utf-8 -*-
"""Compare the records of a rerun with the saved results of the paper.

Every number in a record of the rerun folder is compared with the same number in results/. Times are left out, since
they depend on the computer, and so are the timing runs and the study of other fields, which hold only times.
A number counts as different when it deviates by more than 1e-5 of its value.

Usage: python3 studies/compare_with_paper.py <rerun folder>      for example  python3 studies/compare_with_paper.py results_rerun"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PAPER = HERE / "results"
RERUN = (HERE / sys.argv[1]).resolve()
TOLERANCE = 1e-5
ONLY_TIMES = ("timing", "10_other_fields")                 # folders that hold only times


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
            if d > TOLERANCE:
                different.append(place)
        elif x != y:
            different.append(place)
    return len(set(a) & set(b)), largest, different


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
    print(f"{folder.name:40s} {n_records:8d} {n_values:9d} {largest:19.1e} {len(differ):20d}")
    total_different += [(folder.name, name, places) for name, places in differ]

if total_different:
    print("\nRecords with a value that differs")
    for folder, name, places in total_different:
        print(f"  {folder}/{name}   {len(places)} values, first at {places[0]}")
else:
    print("\nEvery compared value agrees with the paper.")
if missing:
    print(f"\n{len(missing)} saved results of the paper are not in {RERUN.name} yet, for example {missing[0]}")
