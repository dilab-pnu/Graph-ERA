"""Export only the question column, in publication order, from Supplementary Data 1."""
import argparse
import json
from pathlib import Path
from contextlib import closing

from openpyxl import load_workbook


def prompts(workbook, research):
    sheet = workbook["Research questions" if research else "M3D questions"]
    column = 5 if research else 3
    rows = sheet.iter_rows(max_col=column, values_only=True)
    header = next(rows)
    if header[0] != "ID" or header[-1] != ("Text" if research else "Question"):
        raise ValueError("Unexpected Supplementary Data 1 format")
    result = {}
    for row in rows:
        if research and row[2] != "Question":
            continue
        if not row[0] or row[0] in result or not isinstance(row[-1], str) or not row[-1].strip():
            raise ValueError("Duplicate ID or missing question")
        result[row[0]] = row[-1]
    if len(result) != (20 if research else 200):
        raise ValueError("Unexpected number of questions")
    return list(result.values())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workbook", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--research", action="store_true")
    args = cli.parse_args()
    with closing(load_workbook(args.workbook, read_only=True, data_only=True)) as book:
        questions = prompts(book, args.research)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)
    print(f"Exported {len(questions)} questions.")
