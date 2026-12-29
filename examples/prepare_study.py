"""Connect the paper's supplementary workbooks to a source checkout."""

import argparse
import csv
import json
from contextlib import closing
from pathlib import Path

from openpyxl import load_workbook

from examples.export_questions import prompts
from examples.summarize import M3D_TYPES, report


PREDICTIONS = Path(__file__).resolve().parents[1] / "predictions" / "extraction_50"


def link_papers(book, root=PREDICTIONS):
    rows = book["Paper crosswalk"].iter_rows(max_col=1, values_only=True)
    if next(rows) != ("Evaluation ID",):
        raise ValueError("Expected Supplementary Data 2: Paper crosswalk / Evaluation ID")
    ids = [row[0] for row in rows]
    if len(ids) != 50 or len(set(ids)) != 50 or not all(ids):
        raise ValueError("Expected 50 unique evaluation IDs in Supplementary Data 2")
    for method in ("final_multi_agent", "text_only_single_pass"):
        path = root / method / "metadata.csv"
        with path.open(encoding="utf-8-sig", newline="") as source:
            records = [row["paper_id"] for row in csv.DictReader(source)]
        if len(records) != len(ids) or set(records) != set(ids):
            raise ValueError(f"Paper IDs do not match {path}")
        print(f"{method}: {len(ids)} paper IDs matched Supplementary Data 2")


def prepare(data1, data2, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    with closing(load_workbook(data1, read_only=True, data_only=True)) as book:
        m3d = prompts(book, False, with_ids=True)
        if m3d.keys() != M3D_TYPES.keys():
            raise ValueError("Unexpected IDs in M3D questions")
        research = prompts(book, True)
        report(book)
    if data2 is not None:
        with closing(load_workbook(data2, read_only=True, data_only=True)) as book:
            link_papers(book)

    # The benchmark runner expects an ID map; graph-era ask accepts a list.
    output.mkdir(parents=True)
    for filename, questions in (
        ("m3d.json", m3d),
        ("m3d-questions.json", list(m3d.values())),
        ("research-questions.json", research),
    ):
        with (output / filename).open("x", encoding="utf-8") as f:
            json.dump(questions, f, ensure_ascii=False, indent=2)
        print(f"{output / filename}: {len(questions)} prompts")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data1", type=Path, default=Path("inputs/Supplementary_Data_1.xlsx"))
    cli.add_argument("--data2", type=Path, help="Optional Supplementary Data 2 workbook")
    cli.add_argument("--output", type=Path, default=Path("outputs/study"))
    args = cli.parse_args()
    prepare(args.data1, args.data2, args.output)
