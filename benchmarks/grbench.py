"""Prepare blind GRBench questions or score a completed run offline."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from graph_era.graph import require


def rouge_summary(rows):
    """HF Evaluate's ROUGE-L mid F1 and the unresampled question mean."""
    if not rows:
        return {"ROUGE_L": None, "ROUGE_L_mean": None}
    values = np.array([r["rougeL"] for r in rows])
    # Same resampling as rouge_score.BootstrapAggregator, without global RNG changes.
    samples = np.random.RandomState(17).choice(values, size=(1000, len(values)))
    return {"ROUGE_L": float(np.median(samples.mean(axis=1))), "ROUGE_L_mean": float(values.mean())}


def read(path):
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = str(row["qid"])
        require(
            qid not in rows and row["question"].strip() and isinstance(row["answer"], str),
            "Invalid or duplicate question: " + qid,
        )
        rows[qid] = row
    require(rows, "Empty benchmark")
    return rows


def blind(rows):
    levels = sorted({r["level"] for r in rows.values()})
    rng = random.Random(17)
    pilot = []
    for level in levels:
        ids = sorted(i for i, r in rows.items() if r["level"] == level)
        pilot.extend(rng.sample(ids, min(2, len(ids))))
    rng.shuffle(pilot)
    rest = sorted(set(rows) - set(pilot))
    rng.shuffle(rest)
    return {i: rows[i]["question"] for i in pilot + rest}


def score(rows, run, missing=False, study_order=False):
    from rouge_score.rouge_scorer import RougeScorer

    scorer = RougeScorer(["rougeL"], use_stemmer=False)
    manifest = json.loads((run / "manifest.json").read_bytes())
    require(
        manifest["dataset"] == "grbench" and manifest["questions"] == blind(rows),
        "Different benchmark questions or subset",
    )
    answers = {}
    for file in run.glob("*.result.json"):
        row = json.loads(file.read_bytes())
        qid = row["qid"]
        require(qid in rows and qid not in answers, "Duplicate or unexpected ID: " + qid)
        answers[qid] = row
    require(answers and (missing or rows.keys() == answers.keys()), "Incomplete run")
    results = []
    for qid, item in rows.items():
        row = answers.get(qid, {"model_answer": "", "status": "missing"})
        pred = row["model_answer"]
        require(
            isinstance(pred, str) and (row["status"] in ("answered", "partial") or not pred),
            "Unexpected output on failed question " + qid,
        )
        gold = item["answer"]
        results.append(
            {
                "qid": qid,
                "status": row["status"],
                "level": item["level"],
                "exact_match": int(bool(pred) and pred == gold),
                "rougeL": scorer.score(gold, pred)["rougeL"].fmeasure,
            }
        )
    matches = sum(r["exact_match"] for r in results)
    samples = results
    if study_order:
        # Spreadsheet publication order differs from the archived resampling order.
        # Reorder F1 values only; never alter questions, predictions, or per-item scores.
        require(set(rows) == {str(i) for i in range(140)}, "Not the Materials Science split")
        samples = sorted(results, key=lambda r: (r["qid"] in ("120", "126"), int(r["qid"])))
    return dict(
        n=len(results),
        matches=matches,
        EM=matches / len(results),
        **rouge_summary(samples),
        bootstrap_order="study" if study_order else "release",
        outcomes=dict(Counter(r["status"] for r in results)),
        scores=results,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release", type=Path, help="Official JSON Lines question file")
    cli.add_argument("output", type=Path)
    cli.add_argument("--score", type=Path, help="Completed run; otherwise export prompts only")
    cli.add_argument("--missing-as-zero", action="store_true")
    cli.add_argument(
        "--study-order",
        action="store_true",
        help="Reproduce the published bootstrap order for Materials Science",
    )
    args = cli.parse_args()
    data = read(args.release)
    result = (
        score(data, args.score, args.missing_as_zero, args.study_order)
        if args.score
        else blind(data)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(
        {k: v for k, v in result.items() if k != "scores"} if args.score else f"{len(data)} prompts"
    )
