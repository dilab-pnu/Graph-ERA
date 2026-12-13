from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.vision.image_requests import add_image_request_summary
from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload, payload_figure_ids
from m3d_extractor.schema.source_schema import CIRCUIT_TRANSISTOR_INVENTORY_COLUMNS, PAPER_SCREENING_COLUMNS, normalize_rows


@dataclass
class PlanningAgentResult:
    paper_id: str
    screening_rows: list[dict[str, str]]
    inventory_rows: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    @property
    def decision(self) -> str:
        if not self.screening_rows:
            return "review"
        return _normalize_decision(self.screening_rows[0].get("decision", "review"))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["decision"] = self.decision
        return add_image_request_summary(data, agent="PlanningAgent")


class PlanningAgent:
    """Plan circuit-to-transistor composition before structural extraction."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> PlanningAgentResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        prompt = self._build_prompt(paper_id, payload)
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")

        if dry_run:
            return PlanningAgentResult(
                paper_id=paper_id,
                screening_rows=[
                    {
                        "paper_id": paper_id,
                        "decision": "review",
                        "m3d_relevance": "",
                        "m3d_evidence": "",
                        "exclusion_reason": "dry_run_only_no_llm_called",
                    }
                ],
                inventory_rows=[],
                missing_questions=["dry_run_only_no_llm_called"],
                figure_ids=payload_figure_ids(payload),
                prompt_path=str(prompt_path) if prompt_path else None,
            )
        if self.llm is None:
            raise RuntimeError("PlanningAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        return self._normalize_result(
            paper_id,
            parsed,
            payload=payload,
            figure_ids=payload_figure_ids(payload),
            prompt_path=prompt_path,
        )

    def _normalize_result(
        self,
        paper_id: str,
        parsed: dict[str, Any],
        *,
        payload: dict[str, Any],
        figure_ids: list[str],
        prompt_path: Path | None,
    ) -> PlanningAgentResult:
        screening_rows = _valid_screening_rows(
            normalize_rows(
                "paper_screening",
                parsed.get("paper_screening", parsed.get("paper_screening_rows", [])),
                paper_id=paper_id,
            ),
            paper_id=paper_id,
        )
        if not screening_rows:
            screening_rows = [
                {
                    "paper_id": paper_id,
                    "decision": "review",
                    "m3d_relevance": "",
                    "m3d_evidence": "",
                    "exclusion_reason": "screening_output_missing",
                }
            ]

        review_exclusion_reason = _review_article_exclusion_reason(payload.get("full_paper_markdown", ""))
        if review_exclusion_reason:
            screening_rows[0]["decision"] = "exclude"
            screening_rows[0]["m3d_relevance"] = "out_of_scope_review_article"
            screening_rows[0]["exclusion_reason"] = review_exclusion_reason

        raw_rows = parsed.get(
            "circuit_transistor_inventory",
            parsed.get("transistor_inventory", parsed.get("inventory_rows", [])),
        )
        if _normalize_decision(screening_rows[0].get("decision", "")) == "exclude":
            rows = []
        else:
            rows = [
                row
                for row in normalize_rows("circuit_transistor_inventory", raw_rows, paper_id=paper_id)
                if row.get("circuit_label") and row.get("transistor_label")
            ]
            rows = _role_qualify_duplicate_targets(rows)
            rows = _drop_umbrella_circuit_rows(rows)
        return PlanningAgentResult(
            paper_id=paper_id,
            screening_rows=screening_rows[:1],
            inventory_rows=rows,
            missing_questions=_string_list(parsed.get("missing_questions", parsed.get("unresolved_questions", []))),
            figure_ids=figure_ids,
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if self.llm is not None and hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(self, paper_id: str, payload: dict[str, Any]) -> str:
        compact_payload = {
            "paper_id": paper_id,
            "input_mode": payload.get("input_mode", ""),
            "candidate_circuit_mentions": payload.get("candidate_circuit_mentions", []),
            "figure_contexts": payload.get("figure_contexts", []),
            "full_paper_markdown": payload.get("full_paper_markdown", ""),
        }
        schema = {
            "paper_id": paper_id,
            "paper_screening": [_empty_row(PAPER_SCREENING_COLUMNS, paper_id)],
            "circuit_transistor_inventory": [_empty_row(CIRCUIT_TRANSISTOR_INVENTORY_COLUMNS, paper_id)],
            "missing_questions": [],
        }
        return f"""You are the PlanningAgent for the M3D source extraction pipeline.

Task:
Read the full paper markdown and figure contexts. First decide whether the paper is in scope for M3D extraction. If it is in scope or ambiguous, extract the circuit-to-transistor composition inventory.

Required output table and columns:
- paper_screening.csv: {json.dumps(PAPER_SCREENING_COLUMNS, ensure_ascii=False)}
- circuit_transistor_inventory.csv: {json.dumps(CIRCUIT_TRANSISTOR_INVENTORY_COLUMNS, ensure_ascii=False)}

Goal:
Gate the paper before expensive downstream extraction, then identify which reported M3D circuits/cells/arrays/units are composed of which real transistor/device instances, and the transistor role inside each circuit/cell/array/unit.

Screening decision values:
- include: the paper reports monolithic 3D, sequential 3D, vertical integration, stacked active device tiers, upper/lower active transistor tiers, CFET/vertical CMOS/3D CMOS, or transistor-containing stacked circuits/cells/arrays.
- review: the paper may be an original research article relevant to M3D, but evidence is incomplete or ambiguous. Use review only for uncertain original research papers, not for review articles. Downstream extraction will continue.
- exclude: the paper is clearly outside scope. If decision is exclude, output no circuit_transistor_inventory rows.

Exclude only when the paper is clearly one of these:
- material synthesis, catalyst, electrolyte, or standalone material characterization without a reported M3D active device/circuit stack.
- conventional planar transistor/device characterization with no monolithic/vertical/stacked M3D integration.
- packaging, TSV, interconnect, passive component, capacitor-only, RRAM-only, or memory-only work with no transistor-containing M3D device/circuit relation.
- review article, survey, perspective, roadmap, outlook, tutorial, or broad overview paper, even if it discusses M3D/CFET/monolithic 3D. These are literature papers and must be decision="exclude" unless the paper itself reports original fabricated/measured M3D device or circuit data by the authors.
- simulation-only, modeling-only, design-only, or benchmark-only paper with no source data for fabricated/measured M3D devices/circuits.
- unrelated topic.

Important screening distinction:
- "review" as a decision means uncertain original research and continues downstream.
- A "review paper/article" is a publication type and must be excluded.
- Do not keep survey/perspective/roadmap/outlook/tutorial papers as decision="review".

If the decision is include or review:
Identify which reported M3D circuits/cells/arrays/units are composed of which real transistor/device instances, and the transistor role inside each circuit/cell/array/unit.

Rule priority and conflict resolution:
1. Screening first: exclude only clearly out-of-scope papers; keep ambiguous papers as review.
2. Scope next: include only reported M3D circuits/cells/arrays/units and their transistor/device components.
3. Row unit next: one row must mean one circuit-to-transistor composition relation.
4. Type boundary next: transistor_label must be a real transistor/device, never a material, layer, terminal, RRAM element, capacitor, resistor, via, or interconnect.
5. Evidence last: use only supplied markdown and figure context; do not infer composition from general circuit knowledge.
6. If a candidate is ambiguous, omit that relation and add a plain missing question rather than forcing a row.

Core questions:
1. Which fabricated or measured M3D circuits, logic cells, memory cells, arrays, sensor branches, modules, systems, or circuit units are reported in this paper?
2. For each accepted circuit/cell/unit, which real transistor/device instances compose it?
3. What is each transistor's role inside that circuit/cell/unit?

Rules:
1. Return strict JSON only. No markdown.
2. Use only the supplied full paper markdown and figure/caption context. Do not use outside knowledge.
3. Create exactly one paper_screening row.
4. paper_screening.decision must be include, review, or exclude.
5. paper_screening.m3d_relevance is a short source-supported relevance category.
6. paper_screening.m3d_evidence is a compact source-supported phrase or sentence fragment from the paper.
7. paper_screening.exclusion_reason is required only for exclude; otherwise leave it empty.
8. If decision is exclude, return an empty circuit_transistor_inventory list and do not extract downstream planning rows.
9. If decision is include or review, output one row per circuit-to-transistor composition relation.
10. Include only circuits, cells, arrays, modules, systems, or circuit units that are part of the reported M3D result and are composed of transistors/devices.
11. Eligibility test: a candidate circuit/cell/array/module/system is accepted only when the paper reports transistor components for it, or directly describes it as a transistor-based circuit/cell/array/unit. Do not accept a candidate only from an application name.
12. A memory cell, array, sensor branch, oscillator, amplifier, latch, SRAM/DRAM/gain cell, 1T1R cell/array, logic gate, router, or system/module can be circuit_label when the paper reports transistor components for it.
   Aggregate filtering applies to transistor_label, not to circuit_label. Keep transistor-containing circuit/module names as circuit_label even when they are routers, sensor-in-logic branches, SRAM/DRAM cells, arrays, oscillators, or system blocks.
   - Array/cell is accepted only when access transistors, driver/load/read/write transistors, FETs/TFTs/MOSFETs, or transistor-based circuit units are reported.
   - Sensor branch is accepted only when transistor/FET sensor, load, access, or readout devices are reported as part of the branch.
   - Module/system is accepted only when the paper decomposes it into transistor-based circuit blocks, or directly states transistor components for that module/system.
   - Exclude pure RRAM arrays, capacitor-only cells, material-only sensing layers, passive interconnect networks, and application-only systems with no transistor composition.
13. Never output non-transistor elements as transistor_label. Exclude RRAM, capacitors, resistors, memory elements, vias, electrodes, dielectrics, interconnects, layers, and materials from transistor_label.
14. Do not output standalone transistors that are not connected to a reported circuit/cell/unit in the paper.
15. Exclude background, control, reference, baseline, or comparison transistors unless the paper states that they compose a reported M3D circuit/cell/unit.
16. If a lower-tier FEOL/substrate transistor composes a reported monolithic 3D circuit/cell/unit, include that transistor relation. Do not exclude it only because it is Si-based or FEOL.
17. If the same physical transistor/device family is used in multiple circuits, output one row per circuit relation, but keep consistent transistor_label wording.
18. Keep circuit roles separate from physical transistor identity unless the role denotes a distinct transistor component inside the reported circuit/cell/unit. Words such as pull-up, pull-down, access, driver, load, reset, select, readout, source-follower, read, and write remain role_in_circuit values, but they may also be included in transistor_label when they distinguish separate physical transistors composing the same circuit/cell/unit.
19. Split circuit_label variants when the paper reports distinct fabricated circuit/cell/unit instances with different platform, tier, role, stage count, or implementation variant, such as rigid/flexible, analog/digital, top/bottom, read/write, or different oscillator stage counts. Do not split only because of measurement conditions.
   If both rigid and flexible versions, planar and stacked versions, or different stage-count versions of the same circuit family are fabricated/measured in this paper, keep each reported version as a separate circuit_label rather than collapsing them into one generic label.
20. Do not split a transistor only because of measurement condition, bias condition, channel length, width, temperature, or performance condition.
21. Do not create a new transistor_label only from a measurement or operating role. However, if a circuit/cell/unit is composed of multiple transistor roles, each role is a distinct physical transistor instance even when the instances share the same device stack. Use role-specific transistor_label values for those component transistors.
22. Make transistor_label role-specific when the paper states, depicts, counts, or names separate transistor components for that role, or when the circuit composition requires multiple transistor instances with different roles. Do not split only because of bias, measurement, or performance condition.
23. transistor_label is a physical instance anchor, not only a family summary. If the paper explicitly separates transistors by top/bottom, upper/lower, layer number, tier number, named instance, or cell role instance, keep those identities in separate rows.
24. Do not merge explicitly named transistor instances into one row. If the paper reports P1/P2, N1/N2, M1/M2, layer 1/layer 3, top/bottom, read/write/access, or similar distinct transistor instances, output separate circuit-to-transistor rows instead of a combined label such as "P1/P2", "N1/N2", or "top/bottom transistor".
25. If two transistors share the same material, polarity, or device family but occupy different physical tiers/layers/positions or have different explicit instance names, keep distinct transistor_label values.
26. If a named circuit/cell/sensor branch has a reported layer-stack, terminal-material, gate-material, contact-material, or process exception relative to the generic transistor family, create a circuit-specific transistor_label for that circuit. Do not reuse the same generic transistor_label across circuits when the paper reports different physical layer stacks or materials for one circuit subset.
27. If the same top/bottom or p/n transistor family appears in a generic logic circuit and also in a named memory/sensor/special circuit with a different gate/contact/layer stack, keep separate transistor labels so downstream layer extraction can attach different layers to the correct circuit context.
28. If the paper only reports a generic transistor family and does not identify separate physical instances or circuit-specific physical stack exceptions, keep a family-level label. Do not invent top/bottom, P1/P2, or tier labels.
29. Do not use aggregate device/circuit terms as transistor_label when they hide internal transistor instances. Terms such as CFET device, CMOS device, multi-layer transistor stack, multi-tier stack, four-layer CMOS, SRAM cell, DRAM cell, ring oscillator, inverter, NAND, NOR, logic gate, array, module, and system are circuit/cell/aggregate labels, not transistor labels. Split them into the reported internal transistor instances instead.
30. If a circuit/cell/unit is described as being made from a repeated transistor pair or stack, expand the pair/stack into separate transistor rows when the paper names or describes the internal devices by polarity, material, tier, layer, top/bottom, read/write/access, or instance name.
31. Do not output a relation with transistor_label equal to an aggregate phrase if the same sentence, caption, table, or nearby context reports the actual internal FET/TFT/MOSFET components. Use the internal components.
32. Do not create an umbrella circuit row when the same paper already reports more specific transistor-containing circuits under it. For example, if a vertical CMOS platform reports inverter, NAND, and NOR relations, output the specific inverter/NAND/NOR relations and omit the broad platform-only row unless the broad row is the only reported circuit-level unit.
33. Exclude circuits mentioned only in background, prior-work comparison, benchmark plots, roadmap discussion, citations, or examples of what other technologies can do. A circuit must be fabricated, measured, demonstrated, or directly proposed as part of this paper's M3D result.
34. Do not read figure image pixels in this pass. If circuit-to-transistor composition appears to require image pixels, omit the unsupported relation or field and add a FIGURE_NEEDED missing question.
35. Labels in this output are temporary planning labels. They should be clear enough to guide the later TransistorAgent, but they do not need to match downstream CSV labels exactly.
36. If no supported circuit-to-transistor relation exists, return an empty list and add a short missing question.

Field rules:
- paper_id: use exactly "{paper_id}".
- circuit_label: concise reported circuit/cell/unit name from paper wording.
- transistor_label: concise real physical transistor/device instance or family name from paper wording. Preserve material identity, polarity, device family, tier/top/bottom/layer number, and explicit instance names when the paper gives them. Avoid generic PFET/NFET/MOSFET/TFT labels if the same context names the material or channel family. Do not include role-only words such as amplifier, load, mixer, pull-up, or pull-down unless the paper explicitly uses them to distinguish physically different transistor stacks.
- role_in_circuit: concise role in that circuit/cell/unit, such as pull-up, pull-down, access, write, read, load, sensor, p-device, n-device, or empty if the role is not stated.

Internal audit before final JSON:
- Every row must answer: "this circuit/cell/unit is composed of this transistor/device".
- Remove rows where transistor_label is actually a material, electrode, dielectric, capacitor, RRAM element, resistor, via, or interconnect.
- Remove rows for isolated device characterization with no circuit/cell/unit relation.
- Audit the full paper body, results sections, tables, and figure captions for additional fabricated or measured transistor-containing circuits/cells/arrays/units that were not in the first pass.
- For every candidate array, sensor branch, module, or system, confirm that a transistor/FET/TFT/MOSFET component is reported before outputting it.
- Keep transistor-containing router, sensor-in-logic, cache, SRAM/DRAM, ring oscillator, and logic module relations when transistor components are reported. Do not drop them only because their circuit_label is a higher-level circuit block.
- For every reported circuit family, check whether the paper separates real variants such as rigid/flexible, analog/digital, top/bottom, read/write, or stage count. Keep separate rows only for real circuit/cell/unit instances.
- If the paper reports both rigid and flexible versions of the same circuit family, or both planar and stacked versions, do not collapse them into one generic circuit_label.
- Within the same circuit_label, the same transistor_label may appear with different role_in_circuit values when the paper indicates the same physical transistor family is reused in different circuit roles. Make labels distinct only when the paper supports physically distinct transistor instances or families.
- If one circuit/cell/unit contains multiple transistor roles such as reset/readout/select, pull-up/pull-down/access, read/write/access, driver/load, or p-device/n-device, treat those roles as separate physical transistor instances unless the paper explicitly says they are the same transistor. Do not collapse them into one generic family label.
- Before finalizing transistor_label values, check whether any label compresses multiple explicit physical instances using a slash, comma, pair notation, or parenthetical group. If it does, split it into separate rows unless the paper only reports a generic family.
- Preserve explicit physical instance axes from the paper, including top/bottom, upper/lower, tier/layer number, P/N instance number, read/write/access transistor identity, and named device labels.
- Preserve material/channel identity in transistor_label when it is available in the same evidence span; do not collapse TIPS/PNDI, MoS2/WSe2, CNT/IGZO, ZnO/LTPS, or similar material-specific transistor pairs into only PFET/NFET or generic FET labels.
- Before reusing the same transistor_label across different circuit_label values, check whether one circuit has a reported layer/material/process exception. If yes, split the exception circuit into its own transistor_label while preserving the shared family wording.
- Reject transistor_label values that name only an aggregate circuit/device/cell, such as CFET device, CMOS stack, multi-layer stack, SRAM cell, DRAM cell, ring oscillator, inverter, NAND, NOR, or logic gate. Replace them with the internal transistor/FET/TFT/MOSFET components when those components are reported.
- Remove broad umbrella rows such as vertical CMOS, CFET platform, or M3D system when the extracted rows already include the specific transistor-containing circuits/cells/units reported under that umbrella.
- Remove rows whose circuit_label is only a broad platform term and whose transistor pair is already represented in specific functional rows such as inverter, NAND, NOR, SRAM, DRAM, ring oscillator, amplifier, sensor branch, or router.
- Remove rows supported only by prior-work comparison/benchmark text rather than this paper's fabricated or measured M3D result.
- Keep relations that are text-supported even if later transistor layer details may require another agent.

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

missing_questions rule:
- missing_questions must be a list of plain strings only.
- Missing questions are only for unresolved composition information, not for layer/material/process details.
- Use this exact image fallback format when figure pixels are required:
  FIGURE_NEEDED:planning:composition:<circuit_or_paper_id>:<figure_id>: <direct question for the vision agent>
- Use a concrete figure id from Figure contexts, such as Fig. 1 or Fig. 2. If no figure context plausibly contains the information, do not create a FIGURE_NEEDED line.
- The final text after the figure id must be a direct question and must not be empty.

Full paper and figure context:
{json.dumps(compact_payload, ensure_ascii=False, indent=2)}
"""


def write_planning_agent_result(
    result: PlanningAgentResult,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_planning_csv(
    result: PlanningAgentResult,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "paper_screening.csv", PAPER_SCREENING_COLUMNS, result.screening_rows)
    _write_csv(output_dir / "circuit_transistor_inventory.csv", CIRCUIT_TRANSISTOR_INVENTORY_COLUMNS, result.inventory_rows)


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _role_qualify_duplicate_targets(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    # Keep circuit roles in role_in_circuit. Do not mutate transistor_label from
    # role words such as load/amplifier/access because downstream transistor
    # extraction treats transistor_label as a physical device/layer-stack anchor.
    return rows


FUNCTIONAL_CIRCUIT_TERMS = {
    "1t1r",
    "amplifier",
    "array",
    "cache",
    "cell",
    "dram",
    "gain cell",
    "inverter",
    "latch",
    "logic",
    "logic gate",
    "module",
    "nand",
    "nor",
    "oscillator",
    "ring oscillator",
    "router",
    "sensor",
    "sram",
}


BROAD_PLATFORM_TERMS = {
    "3d cmos",
    "cfet architecture",
    "cfet device",
    "cfet platform",
    "cmos stack",
    "m3d architecture",
    "m3d platform",
    "m3d system",
    "monolithic 3d",
    "vertical cmos",
    "vertical integration",
}


def _drop_umbrella_circuit_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Drop broad platform rows once specific circuit/cell rows are present."""
    if not rows:
        return rows
    has_specific = any(not _is_broad_umbrella_circuit(row.get("circuit_label", "")) for row in rows)
    if not has_specific:
        return rows
    return [row for row in rows if not _is_broad_umbrella_circuit(row.get("circuit_label", ""))]


def _is_broad_umbrella_circuit(label: str) -> bool:
    text = _norm_key(label)
    if not text:
        return False
    if any(term in text for term in FUNCTIONAL_CIRCUIT_TERMS):
        return False
    return any(term in text for term in BROAD_PLATFORM_TERMS)


def _review_article_exclusion_reason(markdown: str) -> str:
    """Detect explicit review/survey publication type from the paper header.

    Publisher boilerplate, peer-review notices, and related-article titles must
    not override source-grounded evidence that the paper reports original
    fabrication or measurement work.
    """

    source = str(markdown or "")
    lines = [str(line).strip() for line in source.splitlines() if str(line).strip()]
    editorial_review_patterns = (
        r"\bthe review of (this|the) (article|letter|paper|manuscript) was arranged by\b",
        r"\bthe review of (this|the) (article|letter|paper|manuscript) was handled by\b",
        r"\bthe associate editor coordinating the review\b",
        r"\bthe editor coordinating the review\b",
    )

    def _is_editorial_review_line(line: str) -> bool:
        norm = _norm_key(line)
        return any(re.search(pattern, norm) for pattern in editorial_review_patterns)

    lines = [line for line in lines if not _is_editorial_review_line(line)]
    header_lines = lines[:40]
    raw_title_header = " ".join(header_lines[:12])
    title_part = re.split(r"\babstract\b", raw_title_header, maxsplit=1, flags=re.IGNORECASE)[0]
    title_window = _norm_key(title_part[:800])
    header_window = _norm_key(" ".join(header_lines))
    first_chars = _norm_key(source[:12000])

    # An original experimental paper takes precedence over incidental review
    # wording in publisher headers or reference/recommendation blocks.
    experimental_claims = (
        r"\bwe (?:fabricated|fabricate|demonstrated|demonstrate|realized|realize|implemented|characterized|characterize|measured|measure)\b",
        r"\b(?:here|in this (?:work|study|paper|article))[,]? we report\b",
        r"\bwe report (?:on )?(?:the )?(?:fabrication|demonstration|realization|characterization|measurement|integration)\b",
    )
    experimental_objects = (
        r"\b(?:device|transistor|fet|mosfet|hemt|cfet|circuit|inverter|logic gate|ring oscillator|memory|integrated system)s?\b",
        r"\b(?:fabrication|characterization|measurement|integration|vertically stacked|monolithic 3d|sequential 3d)\b",
    )
    if any(re.search(pattern, first_chars) for pattern in experimental_claims) and any(
        re.search(pattern, first_chars) for pattern in experimental_objects
    ):
        return ""

    explicit_type_patterns = (
        r"^(?:review|review article|review paper|mini review|tutorial review|progress review|progress reviews)$",
        r"^(?:perspective|perspective article|survey|survey article|survey paper|roadmap|outlook)$",
        r"^(?:article type|publication type|document type)\s*:?\s*(?:review|perspective|survey|roadmap|outlook)\b",
    )
    title_patterns = (
        r"\ba review\b",
        r"\breview of\b",
        r"\breview on\b",
        r"\brecent advances\b",
        r"\brecent progress\b",
        r"\bprogress and prospects\b",
        r"\bchallenges and opportunities\b",
        r"\bopportunities and challenges\b",
        r"\bstatus and prospects\b",
        r"\bstate of the art\b",
        r"\ban overview\b",
    )

    if any(
        re.search(pattern, _norm_key(line))
        for line in header_lines
        for pattern in explicit_type_patterns
    ):
        return "review_or_perspective_publication_type"
    if any(re.search(pattern, title_window) for pattern in title_patterns):
        return "review_or_survey_title"
    if re.search(r"\barticle type\s+(review|perspective|survey|outlook|roadmap)\b", first_chars):
        return "review_or_perspective_article_type"
    return ""


def _valid_screening_rows(rows: list[dict[str, str]], *, paper_id: str) -> list[dict[str, str]]:
    valid: list[dict[str, str]] = []
    for row in rows:
        decision = _normalize_decision(row.get("decision", ""))
        row["paper_id"] = paper_id
        row["decision"] = decision
        if decision != "exclude":
            row["exclusion_reason"] = ""
        valid.append({column: row.get(column, "") for column in PAPER_SCREENING_COLUMNS})
    return valid


def _normalize_decision(value: str) -> str:
    text = _clean(value).lower()
    if text in {"include", "included", "in_scope", "in-scope", "yes", "true"}:
        return "include"
    if text in {"exclude", "excluded", "out_of_scope", "out-of-scope", "no", "false"}:
        return "exclude"
    return "review"


def _role_token(value: Any) -> str:
    text = _norm_key(value)
    if not text:
        return ""
    for token in (
        "pull up",
        "pull down",
        "write",
        "read",
        "access",
        "driver",
        "load",
        "sensor",
        "p device",
        "n device",
        "top",
        "bottom",
        "upper",
        "lower",
    ):
        if token in text:
            return token.replace(" ", "_")
    return text.replace(" ", "_")


def _norm_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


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
