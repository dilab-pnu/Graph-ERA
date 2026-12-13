from __future__ import annotations

import ast
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.vision.image_requests import add_image_request_summary
from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload, payload_figure_ids
from m3d_extractor.schema.source_schema import PAPER_STACK_COLUMNS, normalize_rows


@dataclass
class StackAgentResult:
    paper_id: str
    paper_stack_rows: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    planning_context_path: str | None = None
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return add_image_request_summary(asdict(self), agent="StackAgent")


class StackAgent:
    """Extract stack-level CSVs that are not bibliographic metadata."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        planning_context: dict[str, Any] | None = None,
        planning_context_path: Path | None = None,
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> StackAgentResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        prompt = self._build_prompt(paper_id, payload, planning_context or {})
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")

        if dry_run:
            return StackAgentResult(
                paper_id=paper_id,
                paper_stack_rows=[],
                missing_questions=["dry_run_only_no_llm_called"],
                figure_ids=payload_figure_ids(payload),
                planning_context_path=str(planning_context_path) if planning_context_path else None,
                prompt_path=str(prompt_path) if prompt_path else None,
            )
        if self.llm is None:
            raise RuntimeError("StackAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        return self._normalize_result(
            paper_id,
            parsed,
            figure_ids=payload_figure_ids(payload),
            planning_context_path=planning_context_path,
            prompt_path=prompt_path,
        )

    def _normalize_result(
        self,
        paper_id: str,
        parsed: dict[str, Any],
        *,
        figure_ids: list[str],
        planning_context_path: Path | None,
        prompt_path: Path | None,
    ) -> StackAgentResult:
        return StackAgentResult(
            paper_id=paper_id,
            paper_stack_rows=normalize_rows("paper_stack", parsed.get("paper_stack", []), paper_id=paper_id),
            missing_questions=_filter_stack_missing_questions(_string_list(parsed.get("missing_questions", []))),
            figure_ids=figure_ids,
            planning_context_path=str(planning_context_path) if planning_context_path else None,
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if self.llm is not None and hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(self, paper_id: str, payload: dict[str, Any], planning_context: dict[str, Any]) -> str:
        schema = {
            "paper_id": paper_id,
            "paper_stack": [_empty_row(PAPER_STACK_COLUMNS, paper_id)],
            "missing_questions": [],
        }
        return f"""You are StackAgent in the M3D source extraction pipeline.

Goal:
Extract only paper_stack.csv from the supplied M3D paper.
Do not extract metadata, ILD rows, transistor rows, circuit rows, performance rows, or process rows.

Output columns:
{json.dumps(PAPER_STACK_COLUMNS, ensure_ascii=False)}

Planning context is a scope hint only:
{json.dumps(planning_context, ensure_ascii=False, indent=2)}

Global rules:
1. Return strict JSON only.
2. Fill a cell only when supported by markdown, table text, caption text, or figure context text.
3. Leave unsupported values empty. Add a short plain-string missing question when useful.

paper_stack.csv rules:
1. Usually create one row for the reported M3D stack.
2. paper_id must be "{paper_id}".
3. thermal_budget must pass all three checks:
   - numeric temperature with unit or inequality,
   - source wording ties it to M3D, monolithic integration, BEOL compatibility, stacked-device fabrication, upper-tier/top-tier processing, or the reported integrated stack process,
   - the paper explicitly presents the value as a thermal budget, low-temperature/BEOL process limit, maximum compatible process temperature, or as applying to all/whole/entire reported M3D integration flow.
4. Leave thermal_budget empty for qualitative claims such as "low-temperature process" and for room-temperature statements.
5. Do not use standalone material synthesis, precursor preparation, source/drain material preparation before stack integration, substrate preparation, measurement temperature, operating temperature, storage temperature, bending condition, or voltage as thermal_budget.
6. Do not infer thermal_budget by scanning all process steps and choosing the lowest, highest, or most frequent process temperature. If no numeric stack-integration budget/limit/maximum is explicitly stated, leave thermal_budget empty.
7. If high-temperature material preparation and a lower-temperature stack integration flow both appear, use only the source-supported M3D/BEOL stack integration budget.
8. Preserve inequality signs such as <, <=, >, or >= when the source includes them.

Thermal-budget image policy:
- Do not create FIGURE_NEEDED for thermal_budget.
- Do not ask the vision agent to recover thermal_budget.
- If the text/figure-caption context does not explicitly support thermal_budget, leave it empty.
- missing_questions must contain plain strings only, never dictionaries or JSON objects.

Before final JSON:
- Check that every paper_stack value is supported.
- Remove any metadata, ILD, transistor, circuit, performance, or process content from the JSON.

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Figure contexts:
{json.dumps(payload.get("figure_contexts", []), ensure_ascii=False, indent=2)}
"""


def write_stack_agent_result(result: StackAgentResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_stack_csvs(result: StackAgentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "paper_stack.csv", PAPER_STACK_COLUMNS, result.paper_stack_rows)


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


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [_clean(item) for item in value if _clean(item)]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _filter_stack_missing_questions(items: list[str]) -> list[str]:
    blocked_prefix = "FIGURE_NEEDED:paper_stack:thermal_budget:"
    return [item for item in items if not item.strip().startswith(blocked_prefix)]


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        figure_id = value.get("figure_id") or value.get("figure") or value.get("fig") or value.get("image")
        table = value.get("table")
        field = value.get("field")
        target = value.get("target") or value.get("row") or value.get("row_label") or value.get("paper_id")
        question = value.get("question") or value.get("reason")
        if table and field and target and figure_id and question:
            return (
                f"FIGURE_NEEDED:{_clean(table)}:{_clean(field)}:{_clean(target)}:"
                f"{_clean(figure_id)}: {_clean(question)}"
            )
        if question:
            return _clean(question)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                parsed = None
            if isinstance(parsed, dict):
                return _clean(parsed)
    return " ".join(str(value).strip().split())
