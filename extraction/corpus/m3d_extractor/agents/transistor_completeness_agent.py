from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload, payload_figure_ids
from m3d_extractor.schema.source_schema import TRANSISTOR_COLUMNS, normalize_rows
from m3d_extractor.vision.image_requests import add_image_request_summary
from .transistor_agent import _ensure_layer_labels, _valid_transistor_rows


@dataclass
class TransistorCompletenessResult:
    paper_id: str
    transistor_rows: list[dict[str, str]]
    target_decisions: list[dict[str, Any]]
    rejected_additions: list[dict[str, Any]]
    missing_questions: list[str]
    figure_ids: list[str]
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return add_image_request_summary(asdict(self), agent="TransistorAgent")


class TransistorCompletenessAgent:
    """Recover source-supported PlanningAgent targets omitted by TransistorAgent."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        planning_context: dict[str, Any] | None = None,
        transistor_rows: list[dict[str, str]] | None = None,
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> TransistorCompletenessResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        current_rows = list(transistor_rows or [])
        inventory = (planning_context or {}).get("circuit_transistor_inventory_rows", []) or []
        targets = _unique(row.get("transistor_label", "") for row in inventory if isinstance(row, dict))
        existing = {_clean(row.get("transistor_label", "")) for row in current_rows}
        missing_targets = [target for target in targets if target not in existing]
        if not missing_targets:
            return self._result(paper_id, current_rows, [], [], [], payload, prompt_path)

        prompt = self._build_prompt(paper_id, payload, inventory, current_rows, missing_targets)
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")
        if dry_run:
            return self._result(
                paper_id, current_rows, [], [], ["dry_run_only_no_llm_called"], payload, prompt_path
            )
        if self.llm is None:
            raise RuntimeError("TransistorCompletenessAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        templates = parsed.get("stack_templates", []) if isinstance(parsed, dict) else []
        additions = parsed.get("additions", []) if isinstance(parsed, dict) else []
        decisions = parsed.get("target_decisions", []) if isinstance(parsed, dict) else []
        questions = _string_list(parsed.get("missing_questions", [])) if isinstance(parsed, dict) else []
        source = payload.get("full_paper_markdown", "") + "\n" + json.dumps(
            payload.get("figure_contexts", []), ensure_ascii=False
        )
        accepted: list[dict[str, str]] = []
        rejected: list[dict[str, Any]] = []
        for template in templates if isinstance(templates, list) else []:
            if not isinstance(template, dict):
                continue
            labels = _unique(template.get("applies_to_labels", []))
            quote = _clean(template.get("source_quote", ""))
            audit = {
                "template_id": _clean(template.get("template_id", "")),
                "applies_to_labels": labels,
                "source_quote": quote,
                "shared_layer_rows": template.get("shared_layer_rows", []),
            }
            if not labels or any(label not in missing_targets for label in labels):
                rejected.append({**audit, "reason": "invalid_or_unrequested_target"})
                continue
            if not quote or not _quote_present(quote, source):
                rejected.append({**audit, "reason": "source_quote_not_found"})
                continue
            shared_rows = normalize_rows(
                "transistor",
                template.get("shared_layer_rows", [])
                if isinstance(template.get("shared_layer_rows", []), list) else [],
                paper_id=paper_id,
            )
            for row in shared_rows:
                row["transistor_label"] = labels[0]
            shared_rows = _ensure_layer_labels(_valid_transistor_rows(shared_rows))
            shared_rows = [
                row for row in shared_rows
                if _clean(row.get("layer_material", "")) or _clean(row.get("layer_thickness", ""))
            ]
            if not shared_rows:
                rejected.append({**audit, "reason": "no_supported_layer_value"})
                continue
            _attach_verified_source(decisions, labels, quote, audit.get("template_id", ""))
            attributes = {
                _clean(item.get("planning_target_label", "")): item
                for item in template.get("target_attributes", [])
                if isinstance(item, dict) and _clean(item.get("planning_target_label", "")) in labels
            }
            for label in labels:
                target_attributes = attributes.get(label, {})
                for shared_row in shared_rows:
                    row = dict(shared_row)
                    row["transistor_label"] = label
                    for field in ("tier_order", "polarity"):
                        value = _clean(target_attributes.get(field, ""))
                        if value:
                            row[field] = value
                    accepted.append(row)
        for addition in additions if isinstance(additions, list) else []:
            if not isinstance(addition, dict):
                continue
            target = _clean(addition.get("planning_target_label", ""))
            quote = _clean(addition.get("source_quote", ""))
            raw_rows = addition.get("transistor_rows", [])
            if not target and not quote and not raw_rows:
                continue
            audit = {
                "planning_target_label": target,
                "source_quote": quote,
                "transistor_rows": raw_rows,
            }
            if target not in missing_targets:
                rejected.append({**audit, "reason": "target_not_requested"})
                continue
            if not quote or not _quote_present(quote, source):
                rejected.append({**audit, "reason": "source_quote_not_found"})
                continue
            rows = normalize_rows(
                "transistor", raw_rows if isinstance(raw_rows, list) else [], paper_id=paper_id
            )
            for row in rows:
                row["transistor_label"] = target
            rows = _ensure_layer_labels(_valid_transistor_rows(rows))
            rows = [
                row for row in rows
                if _clean(row.get("layer_material", "")) or _clean(row.get("layer_thickness", ""))
            ]
            if not rows:
                rejected.append({**audit, "reason": "no_supported_layer_value"})
                continue
            _attach_verified_source(decisions, [target], quote, "individual_addition")
            accepted.extend(rows)
        return self._result(
            paper_id,
            _dedupe_rows(current_rows + accepted),
            [item for item in decisions if isinstance(item, dict)],
            rejected,
            questions,
            payload,
            prompt_path,
        )

    def _result(self, paper_id, rows, decisions, rejected, questions, payload, prompt_path):
        return TransistorCompletenessResult(
            paper_id=paper_id,
            transistor_rows=rows,
            target_decisions=decisions,
            rejected_additions=rejected,
            missing_questions=questions,
            figure_ids=payload_figure_ids(payload),
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if self.llm is not None and hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(self, paper_id, payload, inventory, current_rows, missing_targets) -> str:
        schema = {
            "paper_id": paper_id,
            "target_decisions": [{
                "planning_target_label": "", "status": "covered|add|unresolved",
                "matched_existing_transistor_label": "", "reason": ""
            }],
            "stack_templates": [{
                "template_id": "", "applies_to_labels": [], "source_quote": "",
                "shared_layer_rows": [{column: "" for column in TRANSISTOR_COLUMNS}],
                "target_attributes": [{
                    "planning_target_label": "", "tier_order": "", "polarity": ""
                }]
            }],
            "additions": [],
            "missing_questions": [],
        }
        return f"""You are TransistorCompletenessAgent in a source-grounded M3D extractor.

Check only whether physical transistor targets identified during planning are missing from the current transistor.csv. Do not rewrite accepted rows or extract circuits, processes, ILDs, or performance.

Planning inventory:
{json.dumps(inventory, ensure_ascii=False, indent=2)}
Current transistor rows:
{json.dumps(current_rows, ensure_ascii=False, indent=2)}
Labels without an exact current match:
{json.dumps(missing_targets, ensure_ascii=False, indent=2)}

For every listed label:
1. status=covered when an existing label is the same physical transistor; do not duplicate it.
2. status=add only for a real physical transistor in the fabricated/measured M3D stack or circuit that is absent.
3. status=unresolved for aggregates, simulated-only concepts, comparison devices, non-transistor elements, or unsupported targets.

For status=add:
- Copy planning_target_label exactly from the missing-target list. Never invent or paraphrase it.
- source_quote must be one verbatim continuous source span that directly supports the transistor and added layer evidence. Preserve the source's spacing and chemical-formula typography; do not paraphrase or insert ellipses.
- Use stack_templates. Write a physical layer stack once, list every missing target that the source explicitly says uses that same platform in applies_to_labels, and put target-specific tier_order/polarity in target_attributes. A template may apply to one target. Do not repeat the same layer rows for T1-T6 or other role labels.
- Never propagate a template merely because labels occur in the same circuit. Group targets only when the source explicitly gives them the same physical device stack or device family.
- Output only channel, source_drain, gate_dielectric, or gate_electrode rows.
- A known channel material is enough to preserve a real transistor entity. Missing thickness, tier, polarity, or other layers remain blank and must never suppress that supported row.
- Do not create empty placeholder layers. Every added row must have source-supported layer_material or layer_thickness.
- device_structure is only planar, FinFET, double-gate, GAA, nanowire, nanosheet, or blank. Vertical current flow or M3D placement is not device_structure.
- Keep explicit T1-T6, access/driver/load, p/n, and top/bottom physical instances separate. Copy shared layers only when source scope supports the same stack.
- If image pixels are needed, keep text-supported rows, leave image-only fields blank, and add a precise FIGURE_NEEDED question.

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN
Figure contexts:
{json.dumps(payload.get("figure_contexts", []), ensure_ascii=False, indent=2)}
Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}
Return strict JSON only. No markdown.
"""


def write_transistor_completeness_result(result: TransistorCompletenessResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _dedupe_rows(rows):
    seen, output = set(), []
    for row in rows:
        key = tuple(_clean(row.get(column, "")) for column in TRANSISTOR_COLUMNS)
        if key not in seen:
            seen.add(key)
            output.append(row)
    return output


def _quote_present(quote: str, source: str) -> bool:
    normalized_quote = _normalize(quote)
    normalized_source = _normalize(source)
    if normalized_quote in normalized_source:
        return True
    # PDF text commonly separates formula letters and digits (for example
    # ``MoS 2``) or changes punctuation. Ignore only those presentation
    # differences while preserving the complete alphanumeric sequence.
    compact_quote = "".join(char for char in normalized_quote if char.isalnum())
    compact_source = "".join(char for char in normalized_source if char.isalnum())
    if len(compact_quote) >= 24 and compact_quote in compact_source:
        return True
    segments = [
        "".join(char for char in _normalize(segment) if char.isalnum())
        for segment in re.split(r"(?:\.{3,}|…+)", quote)
    ]
    segments = [segment for segment in segments if len(segment) >= 16]
    if len(segments) < 2:
        return False
    cursor = 0
    for segment in segments:
        position = compact_source.find(segment, cursor)
        if position < 0:
            return False
        cursor = position + len(segment)
    return True


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    for old, new in {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}.items():
        text = text.replace(old, new)
    return " ".join(text.casefold().split())


def _unique(values):
    if isinstance(values, str):
        values = [values]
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
    return [value.strip()] if isinstance(value, str) and value.strip() else []


def _attach_verified_source(decisions, labels, quote, template_id):
    if not isinstance(decisions, list):
        return
    labels = set(labels)
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        if _clean(decision.get("planning_target_label", "")) in labels:
            decision["verified_source_quote"] = quote
            decision["verified_template_id"] = template_id


def _clean(value):
    return "" if value is None else " ".join(str(value).strip().split())

