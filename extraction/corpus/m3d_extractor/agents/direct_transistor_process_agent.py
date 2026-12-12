from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload, payload_figure_ids
from m3d_extractor.schema.source_schema import TRANSISTOR_PROCESS_COLUMNS, normalize_rows


@dataclass
class DirectTransistorProcessAgentResult:
    paper_id: str
    transistor_process_rows: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DirectTransistorProcessAgent:
    """Extract transistor layer process rows in one schema-guided LLM call."""

    def __init__(self, llm: Any):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        transistor_rows: list[dict[str, str]],
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> DirectTransistorProcessAgentResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = str(payload["paper_id"])
        targets = _target_checklist(transistor_rows)
        if not targets:
            return DirectTransistorProcessAgentResult(
                paper_id=paper_id,
                transistor_process_rows=[],
                missing_questions=[],
                figure_ids=payload_figure_ids(payload),
                prompt_path=str(prompt_path) if prompt_path else None,
            )

        prompt = self._build_prompt(paper_id, payload, targets)
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")
        if dry_run:
            return DirectTransistorProcessAgentResult(
                paper_id=paper_id,
                transistor_process_rows=[],
                missing_questions=["dry_run_only_no_llm_called"],
                figure_ids=payload_figure_ids(payload),
                prompt_path=str(prompt_path) if prompt_path else None,
            )

        parsed = self.llm.generate_json(prompt)
        valid_keys = {(item["transistor_label"], item["layer_label"]) for item in targets}
        rows = [
            row
            for row in normalize_rows(
                "transistor_process",
                parsed.get("transistor_process", []),
                paper_id=paper_id,
            )
            if (row["transistor_label"], row["layer_label"]) in valid_keys
        ]
        return DirectTransistorProcessAgentResult(
            paper_id=paper_id,
            transistor_process_rows=rows,
            missing_questions=_string_list(parsed.get("missing_questions", [])),
            figure_ids=payload_figure_ids(payload),
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(self, paper_id: str, payload: dict[str, Any], targets: list[dict[str, str]]) -> str:
        schema = {
            "paper_id": paper_id,
            "transistor_process": [
                {
                    "transistor_label": "exact checklist value",
                    "layer_label": "exact checklist value",
                    "process_step_order": "1",
                    "process_raw_text": "verbatim or concise source-grounded fabrication clause",
                    "method": "explicit named method/action",
                    "process_temperature": "",
                    "process_time": "",
                    "process_ambient": "",
                }
            ],
            "missing_questions": [],
        }
        return f"""You are the TransistorProcessAgent for an M3D fabrication extractor.

Task:
Extract transistor_process rows for the supplied transistor layer checklist in one pass.

Target layer checklist:
{json.dumps(targets, ensure_ascii=False, indent=2)}

Rules:
- Use transistor_label and layer_label exactly as they appear in the checklist. Do not create labels.
- For each layer, return explicitly stated fabrication methods used to make, deposit, pattern, transfer, etch, treat, or anneal that layer. A layer may have multiple process rows.
- method is the named fabrication method/action written in the paper. Preserve a specific stated variant such as PE-ALD or T-ALD.
- If one sentence names multiple fabrication methods, output one row per method in the source sequence.
- process_raw_text is a short source clause for the reported event.
- process_temperature, process_time, and process_ambient are entered only when stated with that process. Leave them blank otherwise.
- process_ambient is a gas, plasma, solvent, solution, reactant, vacuum, or process medium; it is not the deposited layer material.
- Do not infer process facts from materials or general fabrication knowledge.
- Do not use ILD, passivation, bonding oxide, substrate, via, or interconnect process as gate_dielectric process unless the text explicitly identifies it as the transistor gate dielectric.

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Figure contexts:
{json.dumps(payload.get("figure_contexts", []), ensure_ascii=False, indent=2)}

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

Return strict JSON only. No markdown.
"""


def write_direct_transistor_process_result(result: DirectTransistorProcessAgentResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_direct_transistor_process_csv(result: DirectTransistorProcessAgentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "transistor_process.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRANSISTOR_PROCESS_COLUMNS)
        writer.writeheader()
        writer.writerows(result.transistor_process_rows)


def _target_checklist(transistor_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    targets: list[dict[str, str]] = []
    for row in transistor_rows:
        transistor_label = str(row.get("transistor_label", "")).strip()
        layer_label = str(row.get("layer_label", "")).strip()
        key = (transistor_label, layer_label)
        if not transistor_label or not layer_label or key in seen:
            continue
        seen.add(key)
        targets.append(
            {
                "transistor_label": transistor_label,
                "layer_label": layer_label,
                "layer_type": str(row.get("layer_type", "")).strip(),
                "layer_material": str(row.get("layer_material", "")).strip(),
                "layer_thickness": str(row.get("layer_thickness", "")).strip(),
            }
        )
    return targets


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]
