from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.vision.image_requests import add_image_request_summary
from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload, payload_figure_ids
from m3d_extractor.schema.source_schema import CIRCUIT_COLUMNS, normalize_rows


@dataclass
class CircuitAgentResult:
    paper_id: str
    circuit_rows: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    planning_context_path: str | None = None
    transistor_context_path: str | None = None
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return add_image_request_summary(asdict(self), agent="CircuitAgent")


class CircuitAgent:
    """Extract circuit.csv after PlanningAgent and TransistorAgent."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        planning_context: dict[str, Any] | None = None,
        planning_context_path: Path | None = None,
        transistor_rows: list[dict[str, str]] | None = None,
        transistor_context_path: Path | None = None,
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> CircuitAgentResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        planning_context = planning_context or {}
        transistor_rows = transistor_rows or []
        prompt = self._build_prompt(paper_id, payload, planning_context, transistor_rows)
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")

        if dry_run:
            return CircuitAgentResult(
                paper_id=paper_id,
                circuit_rows=[],
                missing_questions=["dry_run_only_no_llm_called"],
                figure_ids=payload_figure_ids(payload),
                planning_context_path=str(planning_context_path) if planning_context_path else None,
                transistor_context_path=str(transistor_context_path) if transistor_context_path else None,
                prompt_path=str(prompt_path) if prompt_path else None,
            )
        if self.llm is None:
            raise RuntimeError("CircuitAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        rows = _valid_circuit_rows(
            normalize_rows("circuit", parsed.get("circuit", parsed.get("circuit_rows", [])), paper_id=paper_id),
            allowed_transistor_labels={row.get("transistor_label", "") for row in transistor_rows if row.get("transistor_label")},
        )
        return CircuitAgentResult(
            paper_id=paper_id,
            circuit_rows=rows,
            missing_questions=_string_list(parsed.get("missing_questions", [])),
            figure_ids=payload_figure_ids(payload),
            planning_context_path=str(planning_context_path) if planning_context_path else None,
            transistor_context_path=str(transistor_context_path) if transistor_context_path else None,
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(
        self,
        paper_id: str,
        payload: dict[str, Any],
        planning_context: dict[str, Any],
        transistor_rows: list[dict[str, str]],
    ) -> str:
        transistor_labels = sorted({row.get("transistor_label", "") for row in transistor_rows if row.get("transistor_label")})
        planning_inventory = []
        if isinstance(planning_context, dict):
            planning_inventory = planning_context.get("circuit_transistor_inventory_rows", []) or []
        schema = {
            "paper_id": paper_id,
            "circuit": [_empty_row(CIRCUIT_COLUMNS, paper_id)],
            "missing_questions": [],
        }
        return f"""You are CircuitAgent in the M3D source extraction pipeline.

Goal:
Extract only circuit.csv. Do not extract transistor layers, processes, ILD, or performance rows.

Output columns:
{json.dumps(CIRCUIT_COLUMNS, ensure_ascii=False)}

Planning circuit-transistor inventory:
{json.dumps(planning_inventory, ensure_ascii=False, indent=2)}

Extracted transistor.csv rows:
{json.dumps(transistor_rows, ensure_ascii=False, indent=2)}

Allowed transistor labels:
{json.dumps(transistor_labels, ensure_ascii=False, indent=2)}

Core workflow:
1. Start from PlanningAgent circuit candidates.
2. Verify each candidate against full markdown, captions, tables, or figure-context text.
3. Scan the paper for additional reported M3D circuits/cells/arrays/units that PlanningAgent missed.
4. Output one row per real reported circuit/cell/array/unit.
5. Link only exact labels from the allowed transistor labels list.

Circuit scope:
- Include inverter, logic gate, ring oscillator, amplifier, mixer, memory cell, transistor-containing array, transistor sensor branch, module, or system unit when the paper reports it as a fabricated/measured M3D circuit/cell/unit.
- Include memory cell/array only when transistor access/read/write/load devices are part of the cell or unit.
- Include sensor branch only when transistor devices are part of the branch.
- Exclude standalone transistor families, CFET/device pairs by themselves, material stacks, RRAM-only arrays, capacitor-only cells, passive interconnect networks, processes, and performance metrics.

Row and field rules:
1. paper_id must be "{paper_id}".
2. circuit_label is a concise source-supported name for the reported circuit/cell/array/unit.
3. circuit_type is the circuit class from the paper. Leave empty if unsupported.
4. composed_of_transistor_labels is a semicolon-separated list of exact allowed transistor labels.
5. If a circuit is supported but transistor composition is unresolved, output the circuit row with empty composed_of_transistor_labels and add a plain missing question. If a specific figure likely contains the composition, use the FIGURE_NEEDED format below.
6. Do not invent transistor labels.
7. Merge duplicate PlanningAgent rows for the same circuit into one circuit row.
8. Split circuit variants only when the paper reports distinct fabricated/measured circuit or cell instances, such as read/write, analog/digital, rigid/flexible, top/bottom, or different oscillator stage counts.

Figure fallback:
- Do not read image pixels in this pass. If circuit composition requires image pixels, leave the link empty and add:
  FIGURE_NEEDED:circuit:composed_of_transistor_labels:<circuit_label>:<figure_id>: <direct question for the vision agent>
- Use a concrete figure id from Figure contexts, such as Fig. 1 or Fig. 2. If no figure context plausibly contains the information, do not create a FIGURE_NEEDED line.
- The final text after the figure id must be a direct question telling VisionAgent what composition or label to find and must not be empty.

Before final JSON:
- Remove rows that are only devices, materials, processes, or measurements.
- Ensure every composed_of_transistor_labels item exactly matches an allowed transistor label.
- Ensure missing_questions is a list of plain strings.

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Figure contexts:
{json.dumps(payload.get("figure_contexts", []), ensure_ascii=False, indent=2)}

Return strict JSON only. No markdown.
"""


def write_circuit_agent_result(result: CircuitAgentResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_circuit_csv(result: CircuitAgentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "circuit.csv", CIRCUIT_COLUMNS, result.circuit_rows)


def _valid_circuit_rows(rows: list[dict[str, str]], *, allowed_transistor_labels: set[str]) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        circuit_label = _clean(row.get("circuit_label", ""))
        if not circuit_label:
            continue
        labels = [
            label
            for label in _split_labels(row.get("composed_of_transistor_labels", ""))
            if label in allowed_transistor_labels
        ]
        row["circuit_label"] = circuit_label
        row["composed_of_transistor_labels"] = "; ".join(labels)
        key = (row.get("paper_id", ""), circuit_label)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(row)
    return cleaned


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _empty_row(columns: list[str], paper_id: str) -> dict[str, str]:
    row = {column: "" for column in columns}
    if "paper_id" in row:
        row["paper_id"] = paper_id
    return row


def _split_labels(value: str) -> list[str]:
    return [item.strip() for item in value.split(";") if item.strip()]


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [_clean(item) for item in value if _clean(item)]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())
