from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload, payload_figure_ids
from m3d_extractor.schema.source_schema import INTERLAYER_DIELECTRIC_COLUMNS, normalize_rows


REJECTED_ILD_COLUMNS = [
    "paper_id",
    "candidate_index",
    "rejection_reason",
    *INTERLAYER_DIELECTRIC_COLUMNS[1:],
]


@dataclass
class InterlayerDielectricValidationAgentResult:
    paper_id: str
    interlayer_dielectric_rows: list[dict[str, str]]
    rejected_interlayer_dielectric_rows: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    stack_context_path: str | None = None
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InterlayerDielectricValidationAgent:
    """Review ILD candidates and reject over-extracted dielectric rows."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        candidate_rows: list[dict[str, str]],
        stack_context_path: Path | None = None,
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> InterlayerDielectricValidationAgentResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        normalized_candidates = normalize_rows(
            "interlayer_dielectric",
            candidate_rows,
            paper_id=paper_id,
        )
        if not normalized_candidates:
            return InterlayerDielectricValidationAgentResult(
                paper_id=paper_id,
                interlayer_dielectric_rows=[],
                rejected_interlayer_dielectric_rows=[],
                missing_questions=[],
                figure_ids=payload_figure_ids(payload),
                stack_context_path=str(stack_context_path) if stack_context_path else None,
                prompt_path=str(prompt_path) if prompt_path else None,
            )

        prompt = self._build_prompt(paper_id, payload, normalized_candidates)
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")

        if dry_run:
            return InterlayerDielectricValidationAgentResult(
                paper_id=paper_id,
                interlayer_dielectric_rows=normalized_candidates,
                rejected_interlayer_dielectric_rows=[],
                missing_questions=["dry_run_only_no_interlayer_dielectric_validation_llm_called"],
                figure_ids=payload_figure_ids(payload),
                stack_context_path=str(stack_context_path) if stack_context_path else None,
                prompt_path=str(prompt_path) if prompt_path else None,
            )
        if self.llm is None:
            raise RuntimeError("InterlayerDielectricValidationAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        accepted = _normalize_accepted_rows(
            paper_id,
            parsed.get("interlayer_dielectric", []),
            normalized_candidates,
        )
        rejected = _normalize_rejected_rows(
            paper_id,
            parsed.get("rejected_interlayer_dielectric", []),
        )
        return InterlayerDielectricValidationAgentResult(
            paper_id=paper_id,
            interlayer_dielectric_rows=accepted,
            rejected_interlayer_dielectric_rows=rejected,
            missing_questions=_string_list(parsed.get("missing_questions", [])),
            figure_ids=payload_figure_ids(payload),
            stack_context_path=str(stack_context_path) if stack_context_path else None,
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if self.llm is not None and hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(
        self,
        paper_id: str,
        payload: dict[str, Any],
        candidate_rows: list[dict[str, str]],
    ) -> str:
        schema = {
            "interlayer_dielectric": [
                {
                    "candidate_index": "1",
                    "candidate_role": "interlayer_dielectric",
                    "role_reason": "short source-grounded reason why this is a stack-level ILD/separator",
                    **_empty_ild_row(paper_id),
                }
            ],
            "rejected_interlayer_dielectric": [
                {
                    "candidate_index": "1",
                    "candidate_role": "gate_dielectric | gate_insulator | passivation | encapsulation | buffer_layer | spacer | substrate_oxide | transistor_dielectric | capacitor_dielectric | process_only | unknown",
                    "rejection_reason": "why this candidate is not a stack-level ILD/separator",
                    "candidate_row": _empty_ild_row(paper_id),
                }
            ],
            "missing_questions": [],
        }
        indexed_candidates = [
            {"candidate_index": str(index), **row}
            for index, row in enumerate(candidate_rows, start=1)
        ]
        return f"""You are InterlayerDielectricValidationAgent in the M3D source extraction pipeline.

Goal:
Review only the interlayer_dielectric.csv candidate rows produced by InterlayerDielectricAgent.
First classify the physical role of each candidate dielectric/insulating layer.
Keep only true stack-level ILD/separator rows and reject over-extracted dielectric rows.

Important:
- Do not add new ILD rows.
- Do not create graph nodes or KG edges.
- Do not extract transistor layers, circuits, performance, or process rows.
- Do not use outside knowledge.
- Do not read image pixels in this pass. Use only markdown text and figure/caption context text.

Output columns for accepted interlayer_dielectric rows:
{json.dumps(INTERLAYER_DIELECTRIC_COLUMNS, ensure_ascii=False)}
Include candidate_index in each accepted row so Python can verify that no new row was created. candidate_index is for audit only and is not written to the final CSV.

Candidate rows to judge:
{json.dumps(indexed_candidates, ensure_ascii=False, indent=2)}

Role classification:
For every candidate, assign exactly one candidate_role from this controlled vocabulary before deciding:
- interlayer_dielectric
- inter_tier_separator
- inter_device_separator
- bonding_oxide
- gate_dielectric
- gate_insulator
- transistor_dielectric
- capacitor_dielectric
- passivation
- encapsulation
- buffer_layer
- spacer
- substrate_oxide
- transfer_support
- etch_stop
- planar_isolation
- process_only
- unknown

Acceptance rule:
Accept a candidate only when candidate_role is one of:
- interlayer_dielectric
- inter_tier_separator
- inter_device_separator
- bonding_oxide

The source must support a physical stack-level dielectric or insulating separator between tiers, stacked devices, stacked circuits, or stack levels.

Reject a candidate if any of these apply:
1. It is a transistor gate dielectric, gate oxide, high-k gate insulator, gate stack layer, gate insulator, transistor dielectric, or capacitor dielectric.
2. It is passivation, encapsulation, capping, buffer, spacer, substrate oxide, transfer support, etch-stop, or planar isolation without explicit tier/device/circuit separator function.
3. It is only a generic process, bonding, transfer, thinning, CMP, or integration operation without a physical dielectric/separator layer.
4. It is a transistor layer, circuit component, performance item, method-only row, or material mentioned without separator function.
5. It is ambiguous and the paper does not explicitly tie it to interlayer separation, tier separation, stacked-device separation, bonding oxide, or ILD function.

Important negative cues:
- "gate dielectric", "gate oxide", "gate insulator", "high-k gate insulator", or "gate stack" means reject even if the layer is near a top/bottom device.
- "passivation", "encapsulation", "buffer", "spacer", or "capping" means reject unless the same source sentence/caption explicitly states that it is an interlayer dielectric, inter-tier separator, inter-device separator, bonding oxide, or the insulating layer between stacked tiers/devices/circuits.
- A dielectric used for the upper transistor and a passivation layer for the lower transistor is still not ILD unless the source explicitly identifies interlayer/tier/device separation as its function.
- Generic "oxide" or "dielectric layer" is not enough for acceptance unless its separator role is explicit.

Allowed cleanup for accepted rows:
- Keep the original candidate wording when it is source-supported.
- material must be only actual material name or formula. If the row is valid but source says only generic oxide/dielectric/ILD/separator, leave material empty.
- If a candidate has useful ILD evidence but one field is unsupported, keep the row and leave only the unsupported field empty.

Judgment policy:
- This agent is for filtering candidate rows, not for discovering missed ILDs.
- Do not anchor on the fact that InterlayerDielectricAgent called the row an ILD candidate. Treat the candidate as a neutral dielectric/insulating layer until its role is classified.
- Prefer rejection when the role remains gate/passivation/buffer/spacer/encapsulation/substrate/process-only or unknown.
- If the row cannot pass the separator-function test from the supplied text, reject it.
- If rejected, include candidate_role and a concise rejection_reason.
- If accepted, include candidate_role and role_reason for audit, but keep final CSV fields source-grounded.

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Figure contexts:
{json.dumps(payload.get("figure_contexts", []), ensure_ascii=False, indent=2)}

Return strict JSON only. No markdown.
"""


def write_interlayer_dielectric_validation_result(result: InterlayerDielectricValidationAgentResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_interlayer_dielectric_validation_csvs(result: InterlayerDielectricValidationAgentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "interlayer_dielectric_judged.csv",
        INTERLAYER_DIELECTRIC_COLUMNS,
        result.interlayer_dielectric_rows,
    )
    _write_csv(
        output_dir / "interlayer_dielectric_rejected.csv",
        REJECTED_ILD_COLUMNS,
        result.rejected_interlayer_dielectric_rows,
    )


def _normalize_accepted_rows(
    paper_id: str,
    rows: Any,
    candidates: list[dict[str, str]],
) -> list[dict[str, str]]:
    if not isinstance(rows, list):
        return []
    by_index = {str(index): row for index, row in enumerate(candidates, start=1)}
    accepted: list[dict[str, str]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        candidate_index = _clean(item.get("candidate_index"))
        if candidate_index in by_index:
            accepted.append(_merge_candidate_cleanup(by_index[candidate_index], item))
            continue
        matched = _matching_candidate(item, candidates)
        if matched is not None:
            accepted.append(_merge_candidate_cleanup(matched, item))
    return normalize_rows("interlayer_dielectric", accepted, paper_id=paper_id)


def _normalize_rejected_rows(paper_id: str, rows: Any) -> list[dict[str, str]]:
    if not isinstance(rows, list):
        return []
    normalized: list[dict[str, str]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        candidate = item.get("candidate_row", item)
        if not isinstance(candidate, dict):
            candidate = {}
        row = {column: "" for column in REJECTED_ILD_COLUMNS}
        row["paper_id"] = paper_id
        row["candidate_index"] = _clean(item.get("candidate_index", candidate.get("candidate_index", "")))
        row["rejection_reason"] = _clean(item.get("rejection_reason", item.get("reason", "")))
        for column in INTERLAYER_DIELECTRIC_COLUMNS[1:]:
            row[column] = _clean(candidate.get(column, item.get(column, "")))
        normalized.append(row)
    return normalized


def _merge_candidate_cleanup(candidate: dict[str, str], item: dict[str, Any]) -> dict[str, str]:
    row = dict(candidate)
    for column in INTERLAYER_DIELECTRIC_COLUMNS:
        if column == "paper_id":
            continue
        if column in item:
            row[column] = _clean(item.get(column))
    return row


def _matching_candidate(item: dict[str, Any], candidates: list[dict[str, str]]) -> dict[str, str] | None:
    item_values = [_clean(item.get(column)) for column in INTERLAYER_DIELECTRIC_COLUMNS[1:]]
    for candidate in candidates:
        matches = 0
        possible = 0
        for column, item_value in zip(INTERLAYER_DIELECTRIC_COLUMNS[1:], item_values):
            candidate_value = _clean(candidate.get(column))
            if not item_value or not candidate_value:
                continue
            possible += 1
            if item_value.lower() == candidate_value.lower():
                matches += 1
        if matches >= 2 or (possible == 1 and matches == 1):
            return candidate
    return None


def _empty_ild_row(paper_id: str) -> dict[str, str]:
    row = {column: "" for column in INTERLAYER_DIELECTRIC_COLUMNS}
    row["paper_id"] = paper_id
    return row


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [_clean(item) for item in value if _clean(item)]
    if isinstance(value, str) and value.strip():
        return [_clean(value)]
    return []


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())
