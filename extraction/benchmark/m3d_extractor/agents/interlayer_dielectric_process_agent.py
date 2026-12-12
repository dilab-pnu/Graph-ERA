from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload, payload_figure_ids
from m3d_extractor.schema.source_schema import (
    INTERLAYER_DIELECTRIC_COLUMNS,
    INTERLAYER_DIELECTRIC_PROCESS_COLUMNS,
    normalize_rows,
)
from m3d_extractor.vision.image_requests import add_image_request_summary


@dataclass
class InterlayerDielectricProcessAgentResult:
    paper_id: str
    interlayer_dielectric_process_rows: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    interlayer_dielectric_context_path: str | None = None
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return add_image_request_summary(asdict(self), agent="InterlayerDielectricProcessAgent")


class InterlayerDielectricProcessAgent:
    """Extract process rows for accepted stack-level ILD/separator rows."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        interlayer_dielectric_rows: list[dict[str, str]],
        interlayer_dielectric_context_path: Path | None = None,
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> InterlayerDielectricProcessAgentResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        target_rows = normalize_rows(
            "interlayer_dielectric",
            interlayer_dielectric_rows,
            paper_id=paper_id,
        )
        if not target_rows:
            return InterlayerDielectricProcessAgentResult(
                paper_id=paper_id,
                interlayer_dielectric_process_rows=[],
                missing_questions=[],
                figure_ids=payload_figure_ids(payload),
                interlayer_dielectric_context_path=(
                    str(interlayer_dielectric_context_path) if interlayer_dielectric_context_path else None
                ),
                prompt_path=str(prompt_path) if prompt_path else None,
            )

        prompt = self._build_prompt(paper_id, payload, target_rows)
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")

        if dry_run:
            return InterlayerDielectricProcessAgentResult(
                paper_id=paper_id,
                interlayer_dielectric_process_rows=[],
                missing_questions=["dry_run_only_no_llm_called"],
                figure_ids=payload_figure_ids(payload),
                interlayer_dielectric_context_path=(
                    str(interlayer_dielectric_context_path) if interlayer_dielectric_context_path else None
                ),
                prompt_path=str(prompt_path) if prompt_path else None,
            )
        if self.llm is None:
            raise RuntimeError("InterlayerDielectricProcessAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        return InterlayerDielectricProcessAgentResult(
            paper_id=paper_id,
            interlayer_dielectric_process_rows=normalize_rows(
                "interlayer_dielectric_process",
                parsed.get("interlayer_dielectric_process", []),
                paper_id=paper_id,
            ),
            missing_questions=_string_list(parsed.get("missing_questions", [])),
            figure_ids=payload_figure_ids(payload),
            interlayer_dielectric_context_path=(
                str(interlayer_dielectric_context_path) if interlayer_dielectric_context_path else None
            ),
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if self.llm is not None and hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(
        self,
        paper_id: str,
        payload: dict[str, Any],
        interlayer_dielectric_rows: list[dict[str, str]],
    ) -> str:
        schema = {
            "interlayer_dielectric_process": [_empty_row(INTERLAYER_DIELECTRIC_PROCESS_COLUMNS, paper_id)],
            "missing_questions": [],
        }
        return f"""You are InterlayerDielectricProcessAgent in the M3D source extraction pipeline.

Goal:
Extract only interlayer_dielectric_process.csv rows for the accepted ILD/separator targets.
Do not create new ILD targets. Do not extract transistor process, circuit process, metadata, or performance.

Accepted ILD targets:
{json.dumps(interlayer_dielectric_rows, ensure_ascii=False, indent=2)}

Target columns for accepted ILDs:
{json.dumps(INTERLAYER_DIELECTRIC_COLUMNS, ensure_ascii=False)}

Output columns:
{json.dumps(INTERLAYER_DIELECTRIC_PROCESS_COLUMNS, ensure_ascii=False)}

Global rules:
1. Return strict JSON only.
2. Every process row must attach to one accepted ild_label exactly as written in the accepted ILD targets.
3. Fill fields only from markdown, table text, caption text, or figure context text.
4. Leave unsupported values empty. Do not invent a process to fill a blank.
5. process_raw_text is a concise source-grounded sentence or clause that states the ILD/separator process event.
6. method is the source wording for the specific process method/acronym only.
7. process_temperature, process_time, and process_ambient must be tied to the same process event/method row.

Process row rules:
1. Extract process rows only for the physical ILD/separator targets listed above.
2. Include processes that create, deposit, coat, grow, bond, cure, anneal, heat, thin, planarize, etch, transfer, clean, or otherwise modify the accepted ILD/separator.
3. Do not include transistor gate dielectric process, channel process, electrode process, substrate process, or circuit operation process.
4. If one source sentence contains multiple distinct methods for the same ILD/separator, split into atomic rows.
   Example pattern: spin coating followed by heating -> one spin coating row and one heating row.
5. If a process has multiple sequential methods such as deposition and CMP, split them into separate rows when each method is explicitly named.
6. If the paper says the same/similar process was used as above for the same ILD/separator target, resolve it using the nearby previous source text only when the reference is clear.
7. process_step_order is the order of process rows for the same ild_label, starting at 1.
8. method must be the method term as written or a compact source-equivalent method name. Do not put generic words such as fabrication, formation, integration, preparation, process, layer formation, or treatment unless the paper uses that as the only actual named method.
9. Valid method-style values include named techniques and explicit ILD process actions such as PECVD, ALD, CVD, spin coating, baking, curing, heating, RIE, dry etching, wet etching, CMP, wafer bonding, radical activation, annealing, immersion, solution immersion, and dry transfer when the source ties them to the accepted ILD/separator target.
10. If the source says an ILD/separator was immersed in a solution, use method="immersion" or method="solution immersion" and put the solvent/solution in process_ambient.
11. If the source says an ILD/separator was etched by RIE, dry etching, oxygen plasma, or wet chemistry, use that etching method and put the gas/solution chemistry in process_ambient when stated.
12. process_ambient contains only process environment or reaction medium tied to the process row: gas, plasma, solvent, solution, wet chemistry, vacuum/pressure, glovebox atmosphere, supercritical medium, or co-reactant.
13. Do not put deposited material, ILD material, target material, device material, or precursor recipe list into process_ambient.

Figure fallback:
- Do not read image pixels in this pass.
- If an accepted ILD target has no text-derived process row or an important process field is blank, and a nearby process-flow/fabrication/cross-section/stack figure likely contains the process, add one missing_questions string using exactly:
  FIGURE_NEEDED:interlayer_dielectric_process:<field>:<ild_label>[step=<process_step_order_or_new>]:<figure_id>: <direct question for the vision agent>
- Ask process_raw_text first when a process row is missing; ask method/temperature/time/ambient only when a process event is already text-supported but that field is image-only.
- Use concrete figure ids from Figure contexts.
- missing_questions must contain plain strings only.

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Figure contexts:
{json.dumps(payload.get("figure_contexts", []), ensure_ascii=False, indent=2)}
"""


def write_interlayer_dielectric_process_agent_result(
    result: InterlayerDielectricProcessAgentResult,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_interlayer_dielectric_process_csv(
    result: InterlayerDielectricProcessAgentResult,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "interlayer_dielectric_process.csv",
        INTERLAYER_DIELECTRIC_PROCESS_COLUMNS,
        result.interlayer_dielectric_process_rows,
    )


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


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())
