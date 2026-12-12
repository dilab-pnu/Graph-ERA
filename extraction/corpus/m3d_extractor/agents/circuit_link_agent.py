from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload, payload_figure_ids
from m3d_extractor.schema.source_schema import CIRCUIT_COLUMNS
from m3d_extractor.vision.image_requests import add_image_request_summary


@dataclass
class CircuitLinkResult:
    paper_id: str
    circuit_rows: list[dict[str, str]]
    link_decisions: list[dict[str, Any]]
    rejected_decisions: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return add_image_request_summary(asdict(self), agent="CircuitAgent")


class CircuitLinkAgent:
    """Select circuit composition only from exact extracted transistor labels."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        planning_context: dict[str, Any] | None = None,
        transistor_rows: list[dict[str, str]] | None = None,
        circuit_rows: list[dict[str, str]] | None = None,
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> CircuitLinkResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        current_rows = [dict(row) for row in (circuit_rows or [])]
        allowed_labels = sorted({
            _clean(row.get("transistor_label", ""))
            for row in (transistor_rows or []) if _clean(row.get("transistor_label", ""))
        })
        allowed = set(allowed_labels)
        unresolved = [row for row in current_rows if not _valid_labels(row, allowed)]
        if not current_rows or not allowed_labels or not unresolved:
            return self._result(paper_id, current_rows, [], [], [], payload, prompt_path)

        inventory = (planning_context or {}).get("circuit_transistor_inventory_rows", []) or []
        prompt = self._build_prompt(paper_id, payload, inventory, current_rows, allowed_labels, unresolved)
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")
        if dry_run:
            return self._result(
                paper_id, current_rows, [], [], ["dry_run_only_no_llm_called"], payload, prompt_path
            )
        if self.llm is None:
            raise RuntimeError("CircuitLinkAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        decisions = parsed.get("link_decisions", []) if isinstance(parsed, dict) else []
        questions = _string_list(parsed.get("missing_questions", [])) if isinstance(parsed, dict) else []
        source = payload.get("full_paper_markdown", "") + "\n" + json.dumps(
            payload.get("figure_contexts", []), ensure_ascii=False
        )
        by_circuit = {_clean(row.get("circuit_label", "")): row for row in current_rows}
        accepted, rejected = [], []
        for decision in decisions if isinstance(decisions, list) else []:
            if not isinstance(decision, dict):
                continue
            circuit_label = _clean(decision.get("circuit_label", ""))
            selected = _string_list(decision.get("selected_transistor_labels", []))
            quote = _clean(decision.get("source_quote", ""))
            audit = {
                "circuit_label": circuit_label,
                "selected_transistor_labels": selected,
                "source_quote": quote,
            }
            row = by_circuit.get(circuit_label)
            if row is None:
                rejected.append({**audit, "reason": "unknown_circuit"})
                continue
            if not selected:
                accepted.append(decision)
                continue
            if any(label not in allowed for label in selected):
                rejected.append({**audit, "reason": "label_outside_allowed_set"})
                continue
            if not quote or not _quote_present(quote, source):
                rejected.append({**audit, "reason": "source_quote_not_found"})
                continue
            row["composed_of_transistor_labels"] = "; ".join(_unique(selected))
            accepted.append(decision)
        return self._result(
            paper_id, sanitize_circuit_rows(current_rows, allowed), accepted, rejected,
            questions, payload, prompt_path
        )

    def _result(self, paper_id, rows, decisions, rejected, questions, payload, prompt_path):
        return CircuitLinkResult(
            paper_id=paper_id,
            circuit_rows=rows,
            link_decisions=decisions,
            rejected_decisions=rejected,
            missing_questions=questions,
            figure_ids=payload_figure_ids(payload),
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if self.llm is not None and hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(self, paper_id, payload, inventory, rows, allowed, unresolved) -> str:
        schema = {
            "paper_id": paper_id,
            "link_decisions": [{
                "circuit_label": "", "selected_transistor_labels": [],
                "source_quote": "", "reason": ""
            }],
            "missing_questions": [],
        }
        return f"""You are CircuitTransistorLinkAgent in a source-grounded M3D extractor.

Resolve only circuit-to-transistor composition. Do not create circuits or transistors and do not change any other field.

Planning relations:
{json.dumps(inventory, ensure_ascii=False, indent=2)}
Current circuit rows:
{json.dumps(rows, ensure_ascii=False, indent=2)}
Rows requiring composition review:
{json.dumps(unresolved, ensure_ascii=False, indent=2)}
Allowed transistor labels:
{json.dumps(allowed, ensure_ascii=False, indent=2)}

Rules:
1. Select labels only by exact copy from Allowed transistor labels. Never generate aliases, abbreviations, generic names, or new labels.
2. Compare all candidates together. Use circuit scope, tier, polarity, role, and explicit T-number to distinguish them.
3. Planning relations are candidates, not proof. A non-empty selection requires a verbatim continuous source_quote that explicitly supports the circuit-device relation. Preserve source spacing and chemical-formula typography; do not paraphrase or insert ellipses.
4. Preserve valid exact links. Add links only to currently blank or invalid composition.
5. If exact physical instances are ambiguous, select nothing. Never map generic p-MOS, n-MOS, or UTB MOSFET aliases across top/bottom candidates without explicit scope.
6. If image pixels are required, select nothing and add a precise FIGURE_NEEDED:circuit:composed_of_transistor_labels:<circuit_label>:<figure_id>: question.

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN
Figure contexts:
{json.dumps(payload.get("figure_contexts", []), ensure_ascii=False, indent=2)}
Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}
Return strict JSON only. No markdown.
"""


def write_circuit_link_result(result: CircuitLinkResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sanitize_circuit_rows(circuit_rows, allowed_transistor_labels):
    cleaned = []
    for row in circuit_rows:
        output = dict(row)
        labels = [
            label for label in _split_labels(output.get("composed_of_transistor_labels", ""))
            if label in allowed_transistor_labels
        ]
        output["composed_of_transistor_labels"] = "; ".join(_unique(labels))
        cleaned.append(output)
    return cleaned


def sanitize_circuit_csv_links(csv_path: Path, allowed_transistor_labels: set[str]) -> dict[str, int]:
    if not csv_path.exists():
        return {"rows": 0, "removed_invalid_labels": 0}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    before = sum(len(_split_labels(row.get("composed_of_transistor_labels", ""))) for row in rows)
    cleaned = sanitize_circuit_rows(rows, allowed_transistor_labels)
    after = sum(len(_split_labels(row.get("composed_of_transistor_labels", ""))) for row in cleaned)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CIRCUIT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({column: row.get(column, "") for column in CIRCUIT_COLUMNS} for row in cleaned)
    return {"rows": len(cleaned), "removed_invalid_labels": max(0, before - after)}


def read_transistor_labels_csv(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {
            _clean(row.get("transistor_label", ""))
            for row in csv.DictReader(handle)
            if _clean(row.get("transistor_label", ""))
        }


def _valid_labels(row, allowed):
    labels = _split_labels(row.get("composed_of_transistor_labels", ""))
    return bool(labels) and all(label in allowed for label in labels)


def _split_labels(value):
    return [_clean(item) for item in re.split(r"[;,]", str(value or "")) if _clean(item)]


def _quote_present(quote, source):
    normalized_quote = _normalize(quote)
    normalized_source = _normalize(source)
    if normalized_quote in normalized_source:
        return True
    compact_quote = "".join(char for char in normalized_quote if char.isalnum())
    compact_source = "".join(char for char in normalized_source if char.isalnum())
    return len(compact_quote) >= 24 and compact_quote in compact_source


def _normalize(value):
    text = unicodedata.normalize("NFKC", str(value))
    for old, new in {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}.items():
        text = text.replace(old, new)
    return " ".join(text.casefold().split())


def _unique(values):
    seen, output = set(), []
    for value in values:
        value = _clean(value)
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return output


def _string_list(value):
    if isinstance(value, list):
        return [_clean(item) for item in value if _clean(item)]
    if isinstance(value, str) and value.strip():
        return [_clean(item) for item in re.split(r"[;,]", value) if _clean(item)]
    return []


def _clean(value):
    return "" if value is None else " ".join(str(value).strip().split())


