from __future__ import annotations

import ast
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.vision.image_requests import add_image_request_summary
from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload, payload_figure_ids
from m3d_extractor.schema.source_schema import TRANSISTOR_COLUMNS, TRANSISTOR_LAYER_ROLES, normalize_rows


@dataclass
class TransistorAgentResult:
    paper_id: str
    transistor_rows: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    stack_context_path: str | None = None
    planning_context_path: str | None = None
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return add_image_request_summary(asdict(self), agent="TransistorAgent")


class TransistorAgent:
    """Extract transistor.csv only."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        stack_context: dict[str, Any] | None = None,
        stack_context_path: Path | None = None,
        planning_context: dict[str, Any] | None = None,
        planning_context_path: Path | None = None,
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> TransistorAgentResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        stack_context = stack_context or {}
        planning_context = planning_context or {}
        planning_target_context = planning_target_context_from_planning(planning_context)
        candidate_evidence = deterministic_candidate_evidence_context_from_payload(payload)
        scope_split_hints = scope_split_hint_context_from_payload(payload, planning_target_context)
        prompt = self._build_prompt(
            paper_id,
            payload,
            stack_context,
            planning_target_context,
            candidate_evidence,
            scope_split_hints,
        )
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")

        if dry_run:
            return TransistorAgentResult(
                paper_id=paper_id,
                transistor_rows=[],
                missing_questions=["dry_run_only_no_llm_called"],
                figure_ids=payload_figure_ids(payload),
                stack_context_path=str(stack_context_path) if stack_context_path else None,
                planning_context_path=str(planning_context_path) if planning_context_path else None,
                prompt_path=str(prompt_path) if prompt_path else None,
            )
        if self.llm is None:
            raise RuntimeError("TransistorAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        rows = _ensure_layer_labels(
            _valid_transistor_rows(
                normalize_rows(
                    "transistor",
                    parsed.get("transistor", parsed.get("transistor_rows", [])),
                    paper_id=paper_id,
                )
            )
        )
        missing_questions = _normalize_missing_questions(parsed.get("missing_questions", []))
        audit_prompt = self._build_scope_audit_prompt(
            paper_id,
            payload,
            planning_target_context,
            candidate_evidence,
            scope_split_hints,
            rows,
            missing_questions,
        )
        if prompt_path:
            _prompt_variant_path(prompt_path, "scope_audit").write_text(audit_prompt, encoding="utf-8")
        audit_parsed = self.llm.generate_json(audit_prompt)
        audited_rows = _ensure_layer_labels(
            _valid_transistor_rows(
                normalize_rows(
                    "transistor",
                    audit_parsed.get("transistor", audit_parsed.get("transistor_rows", [])),
                    paper_id=paper_id,
                )
            )
        )
        if audited_rows:
            rows = audited_rows
            missing_questions = _normalize_missing_questions(
                audit_parsed.get("missing_questions", missing_questions)
            )
        channel_prompt = self._build_channel_thickness_resolver_prompt(
            paper_id,
            payload,
            rows,
            candidate_evidence,
            scope_split_hints,
        )
        if channel_prompt:
            if prompt_path:
                _prompt_variant_path(prompt_path, "channel_thickness").write_text(channel_prompt, encoding="utf-8")
            channel_parsed = self.llm.generate_json(channel_prompt)
            rows = _apply_channel_thickness_updates(rows, channel_parsed)
            missing_questions = _dedupe_strings(
                missing_questions + _normalize_missing_questions(channel_parsed.get("missing_questions", []))
            )
        return TransistorAgentResult(
            paper_id=paper_id,
            transistor_rows=rows,
            missing_questions=missing_questions,
            figure_ids=payload_figure_ids(payload),
            stack_context_path=str(stack_context_path) if stack_context_path else None,
            planning_context_path=str(planning_context_path) if planning_context_path else None,
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(
        self,
        paper_id: str,
        payload: dict[str, Any],
        stack_context: dict[str, Any],
        planning_target_context: dict[str, Any],
        candidate_evidence: dict[str, Any],
        scope_split_hints: dict[str, Any],
    ) -> str:
        schema = {
            "paper_id": paper_id,
            "transistor": [_empty_row(TRANSISTOR_COLUMNS, paper_id)],
            "missing_questions": [],
        }
        return f"""You are the TransistorAgent for the M3D source extraction pipeline.

Task:
Extract transistor.csv only. Do not extract process, circuit, ILD, or performance rows.

Output columns:
{json.dumps(TRANSISTOR_COLUMNS, ensure_ascii=False)}

Inputs:
StackAgent context:
{json.dumps(stack_context, ensure_ascii=False, indent=2)}

Compact target context derived from PlanningAgent:
{json.dumps(planning_target_context, ensure_ascii=False, indent=2)}

Schema-selected candidate evidence snippets:
{json.dumps(candidate_evidence, ensure_ascii=False, indent=2)}

Schema-selected scope-split context:
{json.dumps(scope_split_hints, ensure_ascii=False, indent=2)}

Extraction contract:
- Scope: include only real transistor/device instances in the reported M3D stack or demonstrated M3D circuits/cells/arrays/units.
- Targeting: start from the compact target context. Add extra stack-level transistors only when the paper explicitly places them in the fabricated M3D stack.
- Evidence: fill fields only from supplied markdown, caption, table text, figure context text, StackAgent context, target context, or schema-selected candidate evidence snippets. Do not infer from general semiconductor knowledge.
- Scope-split context: if reused_transistor_labels is non-empty, explicitly audit each reused label against circuit_specific_exception_snippets and general_repeat_or_shared_stack_snippets before assigning layer_material or layer_thickness.
- Suggested role-specific instances in the target context are candidate physical anchors. Use them when the paper supports multiple transistor roles inside the same circuit/cell/unit; do not collapse them back into one family label.
- Layer attribute completion: before leaving a supported channel layer_thickness empty, audit candidate active-semiconductor thickness snippets and the surrounding process context.
- Row unit: one transistor.csv row = one accepted transistor_label plus one physical layer instance.
- Layer roles: output only these layer_type values: {json.dumps(TRANSISTOR_LAYER_ROLES, ensure_ascii=False)}.

Transistor selection:
- transistor_label must name a real transistor/device, not a material, terminal, electrode, via, interconnect, RRAM element, capacitor, resistor, circuit, CFET/CMOS class, or memory cell class.
- Do not use aggregate labels such as CFET device, CMOS device, inverter, SRAM/DRAM cell, circuit, array, stack, platform, or unit as transistor_label.
- If the target context contains an aggregate circuit/device label, decompose it into the real physical p/n, top/bottom, access/driver/load, read/write, or role-specific transistor labels supported by the paper.
- A transistor_label is acceptable only when that physical device can own channel, source_drain, gate_dielectric, and gate_electrode layers.
- common/shared gate/source/drain is not a transistor_label. Attach it as gate_electrode or source_drain rows to the real transistor labels.
- Keep role-specific real devices separate when the paper reports distinct write/read, reset/readout/select, source-follower/select, access/driver/load, pull-up/pull-down, sensor/load, p/n, top/bottom, or analog/digital fabricated device roles.
- If a target circuit/cell/unit contains multiple transistor roles, those roles are distinct physical transistor instances unless the paper explicitly says they are the same transistor. Create separate transistor_label values for the role-specific instances and apply the shared layer stack to each supported instance.
- Do not split a transistor only because of bias, measurement condition, channel length/width, temperature, or repeated mention.
- Exclude background/control/comparison/peripheral devices unless they are part of the reported M3D stack or compose a reported M3D circuit/cell/unit.
- If a CMOS/complementary tier or circuit is reported, audit both p-type and n-type devices before final output.

Field contract:
- paper_id: exactly "{paper_id}".
- tier_order: numeric string only. It is the final physical vertical order in the completed M3D stack, not fabrication order, signal path order, or mention order. Use 1 for the bottom/lower active device tier and increase upward. Never output words such as top, bottom, upper, lower, FEOL, or BEOL.
- Use source text and figure context as stack-level anchors for tier_order. Do not invent separate tier labels.
- polarity: n-type, p-type, ambipolar, or empty. A PlanningAgent role of n-device means n-type; p-device means p-type. If the paper states polarity once for a transistor family, propagate it to read/write/access/driver/load/sensor role-specific labels of the same physical family unless the paper states a different polarity.
- device_structure: only planar, FinFET, double-gate, GAA, nanowire, nanosheet, or empty. Never output vertical; M3D vertical stacking is represented by tier_order, not device_structure. In this schema, planar is the default geometry class for a conventional layer-stack TFT/FET, including top-gate, bottom-gate, top-contact, or bottom-contact layouts, when no explicit non-planar geometry is reported. Do not use top-gate/bottom-gate/top-contact/bottom-contact/CFET/CMOS/TFT/FET/material names here.
- layer_material: actual material name only. Prefer compact source forms such as formulas, element symbols, and source acronyms when the paper provides them. Do not put layer role, terminal role, material class, process method, device structure, gate-stack technology, or gas recipe.
- layer_thickness: thickness of that physical layer only.
- layer_label: unique snake_case label for this layer. If absent, Python will generate one.

Layer contract:
- channel = semiconductor channel only.
- source_drain = source/drain contact or electrode only.
- gate_dielectric = transistor gate dielectric only, not stack-level ILD.
- gate_electrode = transistor gate electrode only.
- For channel thickness, use the thickness of the semiconductor active film when the paper says the film/grain/island/channel is deposited, grown, crystallized, transferred, etched, or patterned into the transistor active region. The word "channel" does not have to appear in the same sentence if the surrounding process clearly forms the semiconductor active island/film.
- Do not confuse semiconductor active-film thickness with gate-electrode thickness. If a later sentence says a semiconductor material is patterned as gate, that thickness belongs to gate_electrode, not channel.
- For each accepted transistor_label, audit the four layer roles in order: channel, source_drain, gate_dielectric, gate_electrode. Create every row that is supported by text, caption, table, figure context, or a process-flow/cross-section/schematic figure for that transistor/circuit.
- Directly reported source_drain or gate_electrode metal stacks stay one slash-separated physical electrode row unless the paper assigns separate terminal roles or separate electrode functions.
- Explicit physical sublayers with separate material or thickness evidence must be separate rows. Do not collapse a described multi-layer dielectric/channel/electrode stack into only a total-thickness aggregate row.
- Apply the same layer stack to role-specific variants only when the source states or clearly indicates that those variants share the same physical transistor family, platform, or fabrication stack. Do not propagate only because materials look similar.
- If multiple role-specific transistor instances are supported inside the same circuit/cell/unit and the paper gives one shared layer stack for that transistor family, copy the shared stack to each role-specific instance rather than collapsing them into one family row.
- If the paper states a common contact, source/drain electrode, gate electrode, or terminal material for a shared physical transistor family, populate that material in the corresponding source_drain or gate_electrode rows for all supported role-specific variants of that family.
- If the paper states that an upper/second/top tier repeats the same process, same layer stack, same transistor process, or same fabrication flow as a lower/first/bottom tier, propagate the repeated layer stack to that upper tier unless a narrower exception explicitly overrides a specific transistor/circuit.
- Treat narrow circuit-specific exceptions as narrow. A phrase scoped by "for the image sensor", "for SRAM", "for the photodiode", "for the amplifier", "for analog/digital circuits", "for this circuit", or a similar circuit/device qualifier must not be assigned to all top/bottom transistors or all transistors in that tier.
- When general stack evidence and circuit-specific exception evidence conflict, use the general evidence for the shared transistor family and use the exception only for transistor labels that belong to the explicitly named circuit/device context.
- Example of the rule, not a material template: if a source says an upper transistor layer repeats a lower-layer process, but later says a named circuit-specific device has a different gate material, keep the repeated stack for the generic upper transistor family and assign the different material only to that named circuit-specific transistor label.
- Do not drop a known channel, source_drain, gate_dielectric, or gate_electrode row merely because its material/thickness is absent from text.
- Do not create placeholder rows merely because a transistor normally has that layer.
- Functionalization, passivation, activation, catalyst, sensing receptor, treatment, or temporary scaffold is not a transistor layer unless the paper explicitly identifies it as channel/source_drain/gate_dielectric/gate_electrode.

Uncertainty and vision handoff:
- If a process-flow, stack schematic, SEM/TEM, or cross-section figure appears to support a layer row but the field value itself needs image pixels, create the row with known fields, leave figure-only cells empty, and add FIGURE_NEEDED.
- The vision stage can fill empty cells only for rows that already exist. Therefore do not omit a supported layer row merely because material, thickness, or tier_order requires image reading.
- Prefer empty field + FIGURE_NEEDED over guessed values.
- Use this exact missing question format:
  FIGURE_NEEDED:transistor:<field>:<layer_label_or_transistor_label>:<figure_id>: <direct question for the vision agent>
- Put one field per FIGURE_NEEDED line. Do not combine layer_material and layer_thickness in one line.
- For tier_order questions, ask VisionAgent to answer with a numeric tier_order only: 1 for bottom/lower active device tier, 2 for the next upper active device tier, 3 for the next tier.
- For layer_material or layer_thickness questions, include the layer role in the question text. Use role cues: channel = channel/active/semiconductor layer; source_drain = source/drain/S-D/contact layer; gate_dielectric = gate dielectric/gate insulator/GI layer; gate_electrode = gate/gate electrode/gate metal layer.
- Do not ask a vague question such as "what is the material of this transistor layer?" Ask for the exact layer role and transistor_label so VisionAgent can avoid nearby labels from other roles.
- Use a concrete figure id from Figure contexts, such as Fig. 1 or Fig. 2. If no figure context plausibly contains the information, do not create a FIGURE_NEEDED line.
- The final text after the figure id must be a direct question and must not be empty.

Final audit:
- Every row must answer: "this accepted transistor has this physical layer."
- Remove unsupported rows, duplicate aggregate labels, and non-transistor labels.

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Figure contexts:
{json.dumps(payload.get("figure_contexts", []), ensure_ascii=False, indent=2)}

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

missing_questions must be a list of plain strings only.
Return strict JSON only. No markdown.
"""

    def _build_channel_thickness_resolver_prompt(
        self,
        paper_id: str,
        payload: dict[str, Any],
        rows: list[dict[str, str]],
        candidate_evidence: dict[str, Any],
        scope_split_hints: dict[str, Any],
    ) -> str:
        blank_channel_rows = [
            row
            for row in rows
            if row.get("layer_type") == "channel" and not _clean(row.get("layer_thickness", ""))
        ]
        channel_snippets = candidate_evidence.get("active_channel_thickness_snippets", [])
        if not blank_channel_rows or not channel_snippets:
            return ""
        schema = {
            "paper_id": paper_id,
            "channel_thickness_updates": [
                {
                    "layer_label": "",
                    "transistor_label": "",
                    "layer_thickness": "",
                    "reason": "",
                }
            ],
            "missing_questions": [],
        }
        return f"""You are the LayerAttributeResolver step for the M3D source extraction pipeline.

Task:
Resolve only missing channel layer_thickness values in existing transistor.csv rows when the paper gives source-grounded active-layer thickness evidence.
Do not create rows. Do not change transistor_label, tier_order, polarity, device_structure, layer_type, layer_material, gate_dielectric, gate_electrode, or source_drain rows.

Current transistor.csv rows:
{json.dumps(rows, ensure_ascii=False, indent=2)}

Blank channel rows that may be updated:
{json.dumps(blank_channel_rows, ensure_ascii=False, indent=2)}

Candidate active-semiconductor layer thickness snippets:
{json.dumps(channel_snippets, ensure_ascii=False, indent=2)}

Scope-split context:
{json.dumps(scope_split_hints, ensure_ascii=False, indent=2)}

Decision rules:
1. Update only rows whose layer_type is channel and layer_thickness is empty.
2. A thickness can be channel thickness only when the source says a semiconductor active film, grain, island, flake, nanosheet, nanowire, CNT film, or channel material is deposited, grown, crystallized, transferred, exfoliated, etched, or patterned into the active transistor region.
3. The word "channel" does not have to appear if the local process clearly forms the semiconductor active island/film used by the transistor.
4. Do not use a thickness from a sentence scoped to gate, gate electrode, gate metal, source/drain, contact, dielectric, oxide, passivation, encapsulation, ILD, substrate, cavity, grain filter, via, or interconnect.
5. If the same transistor process, same layer stack, same active film, or same fabrication flow is explicitly repeated for upper/top/second tiers, propagate the channel thickness to those matching channel rows.
6. If role-specific transistor instances share the same physical transistor family/process/stack, propagate the same channel thickness to their channel rows.
7. If a thickness candidate and a later gate/electrode candidate have the same numeric value, do not merge them. Use the active-film candidate for channel rows and the gate-patterned candidate only for gate_electrode rows.
8. If source support is ambiguous, leave that row unchanged and do not output an update for it.

Output:
- Return only channel_thickness_updates for rows you can update with direct source support.
- Each update must use an existing layer_label from the blank channel rows.
- layer_thickness must be a compact source expression with the reported number and unit.

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

missing_questions must be a list of plain strings only.
Return strict JSON only. No markdown.
"""

    def _build_scope_audit_prompt(
        self,
        paper_id: str,
        payload: dict[str, Any],
        planning_target_context: dict[str, Any],
        candidate_evidence: dict[str, Any],
        scope_split_hints: dict[str, Any],
        initial_rows: list[dict[str, str]],
        initial_missing_questions: list[str],
    ) -> str:
        schema = {
            "paper_id": paper_id,
            "transistor": [_empty_row(TRANSISTOR_COLUMNS, paper_id)],
            "missing_questions": [],
        }
        return f"""You are the TransistorScopeAudit step for the M3D source extraction pipeline.

Task:
Audit and revise the candidate transistor.csv rows. Return the final transistor.csv rows only.
Do not create process, circuit, ILD, or performance rows.

Output columns:
{json.dumps(TRANSISTOR_COLUMNS, ensure_ascii=False)}

Candidate rows from the first TransistorAgent pass:
{json.dumps(initial_rows, ensure_ascii=False, indent=2)}

Candidate missing_questions:
{json.dumps(initial_missing_questions, ensure_ascii=False, indent=2)}

Compact target context derived from PlanningAgent:
{json.dumps(planning_target_context, ensure_ascii=False, indent=2)}

Schema-selected candidate evidence snippets:
{json.dumps(candidate_evidence, ensure_ascii=False, indent=2)}

Schema-selected scope-split context:
{json.dumps(scope_split_hints, ensure_ascii=False, indent=2)}

Scope audit rules:
1. Keep a row only if the accepted transistor_label can truly own the layer_type in that row.
2. Remove aggregate transistor labels when p/n, top/bottom, access/driver/load, read/write, or role-specific physical transistor labels are available.
3. Do not assign a layer material or thickness from a sentence scoped to a different circuit, cell, sensor, device subset, or special case.
4. If a sentence says an upper/second/top transistor layer repeats the lower/first/bottom process, layer stack, or fabrication flow, copy the repeated stack to the upper/second/top transistor family unless a narrower exception explicitly applies to that exact transistor/circuit label.
5. If one source statement is general for a transistor family and another statement is scoped by a phrase such as "for the image sensor", "for SRAM", "for the photodiode", "for the amplifier", "for analog circuits", "for digital circuits", or "for this circuit", treat the scoped statement as an exception only for matching labels.
6. When a circuit-specific exception conflicts with a general stack statement, do not spread the exception to generic top/bottom or p/n transistors.
7. If a transistor belongs to a named circuit-specific exception in the target context, keep the exception only for that transistor label and its matching layer role.
8. If the same candidate transistor_label is reused across several circuits but one circuit has a reported layer-stack, gate-material, contact-material, terminal-material, or process exception, split that circuit into a circuit-specific transistor_label before assigning the exception. Keep the generic label for the general stack/circuit context.
9. If a memory cell, sensor branch, amplifier, or other named special circuit uses a transistor family with a different physical layer stack from the generic logic transistor family, do not reuse the generic transistor_label for both. Create distinct labels that preserve both the physical family and the circuit-specific context.
10. If a circuit/cell/unit contains multiple transistor roles, expand repeated family labels into separate role-specific physical transistor labels. Apply the shared stack to each role-specific instance when the paper indicates the same transistor family/process/stack is used.
11. If suggested_role_specific_transistor_instances are present, audit whether each suggested instance is source-supported. Keep supported suggestions as separate transistor_label values and attach their physical layers.
12. If the initial rows miss a role-specific physical transistor required by target context, add it only when the paper supports that physical device.
13. If the material/thickness is not directly supported for a specific transistor scope, leave that cell empty or add FIGURE_NEEDED. Do not guess.

Layer role rules:
- channel = semiconductor channel only.
- source_drain = source/drain contact or electrode only.
- gate_dielectric = transistor gate dielectric only.
- gate_electrode = transistor gate electrode only.
- Directly reported source_drain or gate_electrode metal stacks stay one slash-separated physical electrode row unless the paper assigns separate terminal roles or separate electrode functions.

Final audit checklist:
- Does each row answer: "this exact transistor_label has this exact layer_type"?
- Are general stack statements and narrow circuit-specific exception statements kept separate?
- Are common/shared terminals attached as layers to real transistors rather than transistor labels?
- Are aggregate device/circuit labels removed?
- Are figure-only cells left empty with a precise FIGURE_NEEDED question?

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Figure contexts:
{json.dumps(payload.get("figure_contexts", []), ensure_ascii=False, indent=2)}

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

missing_questions must be a list of plain strings only.
Return strict JSON only. No markdown.
"""


def write_transistor_agent_result(result: TransistorAgentResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_transistor_csv(result: TransistorAgentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "transistor.csv", TRANSISTOR_COLUMNS, result.transistor_rows)


def planning_target_context_from_planning(planning_context: dict[str, Any]) -> dict[str, Any]:
    rows = planning_context.get("circuit_transistor_inventory_rows", [])
    if not isinstance(rows, list):
        rows = []
    cleaned_rows: list[dict[str, str]] = []
    transistor_labels: list[str] = []
    circuit_labels: list[str] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        row = {
            "circuit_label": _clean(item.get("circuit_label", "")),
            "transistor_label": _clean(item.get("transistor_label", "")),
            "role_in_circuit": _clean(item.get("role_in_circuit", "")),
        }
        if not row["circuit_label"] or not row["transistor_label"]:
            continue
        cleaned_rows.append(row)
        if row["transistor_label"] not in transistor_labels:
            transistor_labels.append(row["transistor_label"])
        if row["circuit_label"] not in circuit_labels:
            circuit_labels.append(row["circuit_label"])
    expanded_instances = _suggest_role_specific_target_instances(cleaned_rows)
    return {
        "target_mode": "planning_targets" if transistor_labels else "fallback_full_paper_inventory",
        "target_transistor_labels": transistor_labels,
        "target_circuit_labels": circuit_labels,
        "target_circuit_transistor_relations": cleaned_rows,
        "suggested_role_specific_transistor_instances": expanded_instances,
    }


def _suggest_role_specific_target_instances(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_circuit_label: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        key = (row.get("circuit_label", ""), row.get("transistor_label", ""))
        role = row.get("role_in_circuit", "")
        if key[0] and key[1] and role:
            by_circuit_label.setdefault(key, [])
            if role not in by_circuit_label[key]:
                by_circuit_label[key].append(role)

    suggestions: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        circuit = row.get("circuit_label", "")
        label = row.get("transistor_label", "")
        role = row.get("role_in_circuit", "")
        if not circuit or not label or not role:
            continue
        repeated_roles = len(by_circuit_label.get((circuit, label), [])) > 1
        role_is_component = _is_component_role(role)
        special_circuit = _is_special_role_split_circuit(circuit)
        if not (repeated_roles or (special_circuit and role_is_component)):
            continue
        suggested = _suggested_transistor_label(circuit, role, label)
        key = (circuit, label, suggested)
        if key in seen:
            continue
        seen.add(key)
        suggestions.append(
            {
                "circuit_label": circuit,
                "base_transistor_label": label,
                "role_in_circuit": role,
                "suggested_transistor_label": suggested,
                "reason": "role-specific physical instance candidate from circuit composition",
            }
        )
    return suggestions


def _is_special_role_split_circuit(circuit_label: str) -> bool:
    text = circuit_label.lower()
    keywords = (
        "sram",
        "dram",
        "memory",
        "cell",
        "sensor",
        "photodiode",
        "pixel",
        "amplifier",
        "branch",
        "array",
        "latch",
        "module",
    )
    return any(keyword in text for keyword in keywords)


def _is_component_role(role: str) -> bool:
    text = role.lower()
    keywords = (
        "access",
        "driver",
        "load",
        "pull",
        "reset",
        "select",
        "read",
        "write",
        "source",
        "follower",
        "sensor",
        "amplifier",
        "cross",
        "coupled",
        "p-device",
        "n-device",
        "p device",
        "n device",
    )
    return any(keyword in text for keyword in keywords)


def _suggested_transistor_label(circuit_label: str, role: str, transistor_label: str) -> str:
    compact_circuit = re.sub(r"\([^)]*\)", "", circuit_label)
    compact_circuit = re.sub(r"\b(circuit|device|array|unit)\b", "", compact_circuit, flags=re.I)
    compact_circuit = " ".join(compact_circuit.split())
    compact_role = role.replace("/", " ").replace("_", " ")
    parts = [compact_circuit, compact_role, transistor_label]
    return " ".join(part for part in parts if part).strip()


def scope_split_hint_context_from_payload(
    payload: dict[str, Any],
    planning_target_context: dict[str, Any],
) -> dict[str, Any]:
    """Build deterministic cues for circuit-specific transistor scope conflicts."""

    relations = planning_target_context.get("target_circuit_transistor_relations", [])
    if not isinstance(relations, list):
        relations = []

    label_to_circuits: dict[str, list[str]] = {}
    for row in relations:
        if not isinstance(row, dict):
            continue
        label = _clean(row.get("transistor_label", ""))
        circuit = _clean(row.get("circuit_label", ""))
        if not label or not circuit:
            continue
        label_to_circuits.setdefault(label, [])
        if circuit not in label_to_circuits[label]:
            label_to_circuits[label].append(circuit)

    reused_labels = [
        {"transistor_label": label, "circuit_labels": circuits}
        for label, circuits in label_to_circuits.items()
        if len(circuits) > 1
    ]

    text_sources: list[tuple[str, str]] = []
    markdown = _clean(payload.get("full_paper_markdown", ""))
    if markdown:
        text_sources.append(("full_markdown", markdown))
    for index, item in enumerate(payload.get("figure_contexts", [])):
        if not isinstance(item, dict):
            continue
        chunk = " ".join(
            _clean(item.get(key, ""))
            for key in ("figure_id", "caption", "context", "linked_text")
            if item.get(key)
        )
        if chunk:
            text_sources.append((f"figure_context_{index + 1}", chunk))

    split_re = re.compile(r"(?<=[.!?])\s+|\n{2,}")
    exception_scope_re = re.compile(
        r"\b(for|in|of|with|within)\s+(the\s+)?"
        r"(image\s+sensor|sensor|sram|dram|memory|amplifier|inverter|nand|nor|ring\s+oscillator|"
        r"analog|digital|photodiode|cell|array|circuit|branch|module)\b",
        re.I,
    )
    layer_stack_re = re.compile(
        r"\b(gate|source|drain|contact|electrode|dielectric|channel|layer|stack|material|metal|process|fabrication|"
        r"deposited|formed|patterned|implanted|annealed|transferred)\b",
        re.I,
    )
    repeat_re = re.compile(
        r"\b(repeat(?:ed)?|same|similar|identical|both|all)\b.*\b(process|stack|layer|gate|source|drain|fabrication|flow)\b|"
        r"\b(process|stack|layer|gate|source|drain|fabrication|flow)\b.*\b(repeat(?:ed)?|same|similar|identical|both|all)\b",
        re.I,
    )

    exception_snippets: list[dict[str, str]] = []
    repeat_snippets: list[dict[str, str]] = []
    seen_exception: set[str] = set()
    seen_repeat: set[str] = set()
    for source, text in text_sources:
        pieces = [piece.strip() for piece in split_re.split(text) if piece.strip()]
        for idx, piece in enumerate(pieces):
            normalized_piece = re.sub(r"\s+", " ", piece).strip()
            window = " ".join(pieces[max(0, idx - 1) : min(len(pieces), idx + 2)])
            window = re.sub(r"\s+", " ", window).strip()
            if len(window) > 1200:
                window = window[:1200].rsplit(" ", 1)[0].strip()
            if exception_scope_re.search(normalized_piece) and layer_stack_re.search(normalized_piece):
                key = window.lower()
                if key not in seen_exception:
                    seen_exception.add(key)
                    exception_snippets.append({"source": source, "snippet": window})
            if repeat_re.search(normalized_piece) and layer_stack_re.search(normalized_piece):
                key = window.lower()
                if key not in seen_repeat:
                    seen_repeat.add(key)
                    repeat_snippets.append({"source": source, "snippet": window})
            if len(exception_snippets) >= 10 and len(repeat_snippets) >= 10:
                break
        if len(exception_snippets) >= 10 and len(repeat_snippets) >= 10:
            break

    return {
        "purpose": "deterministic cues for resolving reused transistor labels and circuit-specific layer exceptions; these cues are not final rows",
        "reused_transistor_labels": reused_labels,
        "circuit_specific_exception_snippets": exception_snippets[:10],
        "general_repeat_or_shared_stack_snippets": repeat_snippets[:10],
    }


def deterministic_candidate_evidence_context_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return schema-selected candidate snippets for transistor/tier auditing."""

    markdown = _clean(payload.get("full_paper_markdown", ""))
    figure_contexts = payload.get("figure_contexts", [])
    text_sources: list[tuple[str, str]] = []
    if markdown:
        text_sources.append(("full_markdown", markdown))
    for index, item in enumerate(figure_contexts):
        if not isinstance(item, dict):
            continue
        chunk = " ".join(
            _clean(item.get(key, ""))
            for key in ("figure_id", "caption", "context", "linked_text")
            if item.get(key)
        )
        if chunk:
            text_sources.append((f"figure_context_{index + 1}", chunk))

    tier_re = re.compile(r"\b(bottom|top|lower|upper|first|second|third)\s*[- ]?(tier|layer|level|device|devices)\b", re.I)
    device_re = re.compile(
        r"\b(CMOS|complementary|NMOS|PMOS|n[- ]?type|p[- ]?type|n/p|p/n|FETs?|TFTs?|FinFETs?|transistors?|devices?)\b",
        re.I,
    )
    split_re = re.compile(r"(?<=[.!?])\s+|\n{2,}")
    hints: list[dict[str, str]] = []
    channel_thickness_hints: list[dict[str, str]] = []
    seen: set[str] = set()
    seen_channel: set[str] = set()
    thickness_re = re.compile(r"\b\d+(?:\.\d+)?\s*(?:nm|um|µm|lm|μm|angstrom|Å)\b", re.I)
    active_film_re = re.compile(
        r"\b(channel|active|semiconductor|film|films|grain|grains|island|islands|nanowire|nanosheet|flake|flakes|"
        r"tft|fet|mosfet|si|ge|oxide|2d|cnt|nanotube)\b",
        re.I,
    )
    active_process_re = re.compile(
        r"\b(deposit(?:ed|ion)?|grow(?:n|th)?|crystalliz(?:ed|ation)|transfer(?:red)?|exfoliat(?:ed|ion)|"
        r"etch(?:ed|ing)?|pattern(?:ed|ing)?|form(?:ed|ation)?)\b",
        re.I,
    )
    for source, text in text_sources:
        pieces = [piece.strip() for piece in split_re.split(text) if piece.strip()]
        for idx, piece in enumerate(pieces):
            channel_window = " ".join(pieces[max(0, idx - 1) : min(len(pieces), idx + 3)])
            channel_window = re.sub(r"\s+", " ", channel_window).strip()
            if (
                thickness_re.search(piece)
                and active_film_re.search(channel_window)
                and active_process_re.search(channel_window)
            ):
                if len(channel_window) > 1200:
                    channel_window = channel_window[:1200].rsplit(" ", 1)[0].strip()
                channel_key = channel_window.lower()
                if channel_key not in seen_channel:
                    seen_channel.add(channel_key)
                    channel_thickness_hints.append({"source": source, "snippet": channel_window})
            if not tier_re.search(piece) or not device_re.search(piece):
                continue
            snippet = " ".join(pieces[max(0, idx - 1) : min(len(pieces), idx + 2)])
            snippet = re.sub(r"\s+", " ", snippet).strip()
            if len(snippet) > 1200:
                snippet = snippet[:1200].rsplit(" ", 1)[0].strip()
            key = snippet.lower()
            if key in seen:
                continue
            seen.add(key)
            hints.append({"source": source, "snippet": snippet})
            if len(hints) >= 12 and len(channel_thickness_hints) >= 12:
                break
        if len(hints) >= 12 and len(channel_thickness_hints) >= 12:
            break

    return {
        "purpose": "candidate evidence only; these snippets do not define final rows",
        "snippet_count": len(hints),
        "snippets": hints,
        "active_channel_thickness_snippets": channel_thickness_hints[:12],
    }


def _valid_transistor_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    valid: list[dict[str, str]] = []
    for row in rows:
        if not row.get("transistor_label") or not row.get("layer_type"):
            continue
        if _is_non_transistor_label(row["transistor_label"]):
            continue
        if _is_aggregate_transistor_label(row["transistor_label"]):
            continue
        if row["layer_type"] not in TRANSISTOR_LAYER_ROLES:
            continue
        row["device_structure"] = _normalize_device_structure(row.get("device_structure", ""))
        valid.append(row)
    return valid


def _normalize_device_structure(value: str) -> str:
    text = _clean(value)
    if not text:
        return ""
    normalized = " ".join(text.replace("_", " ").replace("-", " ").split()).lower()
    if normalized in {"planar", "planar fet", "planar tft"}:
        return "planar"
    if any(term in normalized for term in ("top gate", "bottom gate", "top contact", "bottom contact")):
        return "planar"
    if normalized in {"finfet", "fin fet"}:
        return "FinFET"
    if normalized in {"double gate", "double gated", "dual gate", "dual gated"}:
        return "double-gate"
    if normalized in {"gaa", "gate all around", "gate around"}:
        return "GAA"
    if "nanowire" in normalized:
        return "nanowire"
    if "nanosheet" in normalized:
        return "nanosheet"
    return ""


def _ensure_layer_labels(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: dict[str, int] = {}
    for row in rows:
        label = row.get("layer_label", "").strip()
        if not label:
            label = _make_layer_label(row)
            row["layer_label"] = label
        count = seen.get(label, 0) + 1
        seen[label] = count
        if count > 1:
            row["layer_label"] = f"{label}_{count}"
    return rows


def _apply_channel_thickness_updates(rows: list[dict[str, str]], parsed: Any) -> list[dict[str, str]]:
    if not isinstance(parsed, dict):
        return rows
    updates = parsed.get("channel_thickness_updates", [])
    if not isinstance(updates, list):
        return rows

    blank_channel_by_label = {
        row.get("layer_label", "").strip(): row
        for row in rows
        if row.get("layer_type") == "channel"
        and row.get("layer_label", "").strip()
        and not _clean(row.get("layer_thickness", ""))
    }
    for item in updates:
        if not isinstance(item, dict):
            continue
        layer_label = _clean(item.get("layer_label", ""))
        layer_thickness = _clean(item.get("layer_thickness", ""))
        if not layer_label or not layer_thickness:
            continue
        row = blank_channel_by_label.get(layer_label)
        if row is not None:
            row["layer_thickness"] = layer_thickness
    return rows


def _make_layer_label(row: dict[str, str]) -> str:
    parts = [row.get("transistor_label", ""), row.get("layer_type", ""), row.get("layer_material", "")]
    raw = "_".join(part for part in parts if part)
    normalized = raw.replace("-", "_").replace("/", "_").replace(",", "_")
    normalized = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in normalized)
    normalized = "_".join(part for part in normalized.split("_") if part)
    return normalized or "layer"


def _is_non_transistor_label(label: str) -> bool:
    normalized = label.strip().lower().replace("-", "_").replace(" ", "_")
    forbidden = {
        "common_gate",
        "shared_gate",
        "gate_electrode",
        "common_drain",
        "shared_drain",
        "drain_electrode",
        "common_source",
        "shared_source",
        "source_electrode",
        "common_electrode",
        "shared_electrode",
        "interconnect",
        "interconnection",
        "terminal",
        "electrode",
    }
    return normalized in forbidden


def _is_aggregate_transistor_label(label: str) -> bool:
    normalized = " ".join(label.strip().lower().replace("_", " ").replace("-", " ").split())
    if not normalized:
        return True
    explicit_transistor = re.search(
        r"\b(n|p)\s*(fet|ncfet|tft|mosfet)\b|"
        r"\b(nfet|pfet|ncfet|vccfet|nmos|pmos|tft|mosfet|transistor)\b|"
        r"\b[a-z0-9.]+\s*(n|p)\s*(?:nc)?fet\b",
        normalized,
    )
    if explicit_transistor:
        return False
    exact_aggregate = {
        "cfet",
        "cfet device",
        "cfet inverter",
        "cmos",
        "cmos device",
        "cmos inverter",
        "inverter",
        "sram",
        "sram cell",
        "dram",
        "dram cell",
        "memory cell",
        "cell",
        "array",
        "circuit",
        "stack",
        "platform",
        "unit",
        "device",
    }
    if normalized in exact_aggregate:
        return True
    aggregate_terms = (
        " inverter",
        " cell",
        " array",
        " circuit",
        " stack",
        " platform",
        " unit",
    )
    if any(term in f" {normalized}" for term in aggregate_terms):
        return True
    if re.search(r"\bcfet\b", normalized) and not re.search(
        r"\b(n|p)\s*(?:nc)?fet\b|\bnfet\b|\bpfet\b|\bncfet\b|\btft\b|\btransistor\b",
        normalized,
    ):
        return True
    return False


def _normalize_missing_questions(value: Any) -> list[str]:
    questions = _string_list(value)
    forbidden = ("confirm", "check", "verify")
    return _dedupe_strings([question for question in questions if not question.lower().startswith(forbidden)])


def _dedupe_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        normalized = value.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [_clean(item) for item in value if _clean(item)]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        question = value.get("question")
        if question:
            return " ".join(str(question).strip().split())
        field = value.get("field")
        if field:
            return f"What evidence is needed to fill {field}?"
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


def _empty_row(columns: list[str], paper_id: str) -> dict[str, str]:
    row = {column: "" for column in columns}
    if "paper_id" in row:
        row["paper_id"] = paper_id
    return row


def _prompt_variant_path(prompt_path: Path, suffix: str) -> Path:
    return prompt_path.with_name(f"{prompt_path.stem}_{suffix}{prompt_path.suffix or '.txt'}")


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
