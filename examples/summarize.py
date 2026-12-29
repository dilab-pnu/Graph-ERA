"""Recompute aggregate metrics from Supplementary Data 1, not model judgments."""
import argparse
from collections import defaultdict, Counter
from contextlib import closing

import numpy as np
from openpyxl import load_workbook


M3D_TYPES = {
    f"{level}-{i:02d}": level
    for level in ("L1", "L2", "L3", "L4", "H")
    for i in range(1, 41)
}


def group(sheet):
    methods = defaultdict(dict)
    for qid, level, method, text, *scores in sheet.iter_rows(min_row=2, values_only=True):
        if qid in methods[method] or scores[0] not in (0, 1):
            raise ValueError(f"Invalid or duplicate record: {method} {qid}")
        if not text and any(scores):
            raise ValueError(f"Missing output received credit: {method} {qid}")
        methods[method][qid] = (level, *scores)
    return methods


def report(book):
    print("GRBench: exact matches, EM %, ROUGE-L F1 %")
    for name, rows in group(book["GR responses"]).items():
        if set(rows) != set(range(140)):
            raise ValueError(f"Missing or unexpected GRBench IDs: {name}")
        # Match the published resampling order, not spreadsheet display order.
        order = sorted(rows, key=lambda q: (q in (120, 126), q))
        matches = sum(rows[q][1] for q in order)
        f1 = [rows[q][2] for q in order]
        samples = np.random.RandomState(17).choice(f1, size=(1000, len(f1)))
        rouge = np.median(samples.mean(axis=1))
        print(f"{name}: {matches}/{len(rows)}, {100*matches/len(rows):.2f}, {100*rouge:.2f}")

    print("M3D: correct answers by type, total correct, accuracy %")
    types = Counter(M3D_TYPES.values())
    for name, rows in group(book["M3D responses"]).items():
        if {qid: fields[0] for qid, fields in rows.items()} != M3D_TYPES:
            raise ValueError(f"Missing or unexpected M3D IDs or types: {name}")
        correct = Counter(level for level, score in rows.values() if score)
        total = sum(correct.values())
        detail = ", ".join(f"{k}: {correct[k]}/{types[k]}" for k in types)
        print(f"{name}: {detail}; {total}/{len(rows)}, {100*total/len(rows):.1f}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workbook")
    with closing(load_workbook(cli.parse_args().workbook, read_only=True, data_only=True)) as wb:
        report(wb)
