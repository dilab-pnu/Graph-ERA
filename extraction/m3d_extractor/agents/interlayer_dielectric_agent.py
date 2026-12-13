from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload, payload_figure_ids
from m3d_extractor.schema.source_schema import INTERLAYER_DIELECTRIC_COLUMNS, normalize_rows
from m3d_extractor.vision.image_requests import add_image_request_summary


@dataclass
class InterlayerDielectricAgentResult:
    paper_id: str
    interlayer_dielectric_rows: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    planning_context_path: str | None = None
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return add_image_request_summary(asdict(self), agent="InterlayerDielectricAgent")


class InterlayerDielectricAgent:
    """Extract stack-level interlayer dielectric/separator candidate rows."""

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
    ) -> InterlayerDielectricAgentResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        prompt = self._build_prompt(paper_id, payload, planning_context or {})
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")

        if dry_run:
            return InterlayerDielectricAgentResult(
                paper_id=paper_id,
                interlayer_dielectric_rows=[],
                missing_questions=["dry_run_only_no_llm_called"],
                figure_ids=payload_figure_ids(payload),
                planning_context_path=str(planning_context_path) if planning_context_path else None,
                prompt_path=str(prompt_path) if prompt_path else None,
            )
        if self.llm is None:
            raise RuntimeError("InterlayerDielectricAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        return InterlayerDielectricAgentResult(
            paper_id=paper_id,
            interlayer_dielectric_rows=normalize_rows(
                "interlayer_dielectric",
                parsed.get("interlayer_dielectric", []),
                paper_id=paper_id,
            ),
            missing_questions=_string_list(parsed.get("missing_questions", [])),
            figure_ids=payload_figure_ids(payload),
            planning_context_path=str(planning_context_path) if planning_context_path else None,
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if self.llm is not None and hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(self, paper_id: str, payload: dict[str, Any], planning_context: dict[str, Any]) -> str:
        schema = {
            "interlayer_dielectric": [_empty_row(INTERLAYER_DIELECTRIC_COLUMNS, paper_id)],
            "missing_questions": [],
        }
        return f"""You are InterlayerDielectricAgent in the M3D source extraction pipeline.

Goal:
Extract only interlayer_dielectric.csv candidate rows from the supplied M3D paper.
Do not extract metadata, transistor rows, circuit rows, performance rows, or process rows.

Output columns:
{json.dumps(INTERLAYER_DIELECTRIC_COLUMNS, ensure_ascii=False)}

Planning context is a scope hint only:
{json.dumps(planning_context, ensure_ascii=False, indent=2)}

Global rules:
1. Return strict JSON only.
2. Fill a cell only when supported by markdown, table text, caption text, or figure context text.
3. Leave unsupported values empty. Add a short plain-string missing question when useful.
4. Material fields contain only actual material names or formulas.
5. Do not put roles, methods, gases, process names, technology names, or device structures in material fields.

interlayer_dielectric.csv rules:
1. Create candidate rows for physical stack-level dielectric/insulating separator layers between tiers, stacked devices, stacked circuits, or stack levels.
2. Each row must have an ild_label. Use a compact source-grounded label such as SiO2_interlayer_dielectric, PTFE_separator, bonding_oxide, or Al2O3_interlayer_dielectric. Do not use graph IDs.
3. One row means one physical ILD/separator material layer. Do not put a comma-separated material stack in one material cell. If the paper reports a composite separator or multi-layer ILD such as polymer + oxide, SU-8 + Al2O3, PTFE + Al2O3, SiO2 + Al2O3, or oxide + nitride, create separate rows for the distinct physical material layers when each layer is part of the stack-level separator.
4. Candidate discovery should be inclusive at this stage. Treat these as possible ILD/separator evidence when the surrounding text, caption, table, or figure context places the layer between vertically stacked devices/circuits/tiers or prepares a lower tier for upper-tier integration: interlayer dielectric, ILD, bonding oxide, inter-tier dielectric, inter-device dielectric, insulating separator, isolation dielectric, planarization dielectric/oxide, separation layer, spacer, buffer, passivation, encapsulation, capping, polymer separator, SOG/TEOS oxide, or dielectric/oxide layer.
5. The row should pass a separator-function test when possible: the paper identifies the layer as an interlayer dielectric, ILD, bonding oxide, insulating separator, dielectric between stacked devices, dielectric between tiers, or equivalent stack-level separator. If the wording is weaker but the layer is physically located between stacked devices/circuits/tiers, keep it as a candidate for InterlayerDielectricValidationAgent instead of dropping it here.
6. Transistor gate dielectrics, gate oxides, high-k gate insulators, and capacitor dielectrics are never ILD, even when they are in a stacked device or use common dielectric materials.
7. Substrate oxide, transfer support, etch-stop layer, and planar device isolation are not ILD unless the paper ties them to tier/device/circuit separation in the reported M3D stack.
8. Do not create an extra ILD row just because a dielectric material also appears elsewhere. If one material has both gate-dielectric/passivation evidence and ILD evidence, include only the rows tied to the stack-level separator function.
9. Bonding, transfer, thinning, CMP, or integration wording alone is not an ILD row. It supports an ILD row only when the paper identifies the physical dielectric/separator being bonded, thinned, planarized, or integrated.
10. If separator evidence exists, create a row when at least one of material or thickness is supported.
11. If material or thickness is unknown, leave it empty. A source-supported ILD row may have empty material/thickness.
12. material must be one actual material name or formula only. If multiple material layers are reported, split them into separate rows. If the source says only generic words such as oxide, dielectric, bonding oxide, insulator, ILD, or separator without a composition, leave material empty.
13. thickness is the ILD/separator layer thickness only. Do not copy transistor gate dielectric thickness.
14. Do not create empty ILD rows.

Figure fallback:
- Do not read image pixels in this pass.
- If an ILD/separator exists but material or thickness is blank and a nearby process-flow, fabrication-flow, schematic, stack diagram, TEM, SEM, or cross-section figure likely contains it, add one missing_questions string using exactly:
  FIGURE_NEEDED:interlayer_dielectric:<field>:<ild_label>:<figure_id>: <direct question for the vision agent>
- Put one field per FIGURE_NEEDED line. Do not combine fields.
- Use a concrete figure id from Figure contexts. If no figure context plausibly contains the information, do not create a FIGURE_NEEDED line.
- missing_questions must contain plain strings only.

Before final JSON:
- Check that every ILD row passes the stack-level separator candidate test.
- Remove rows that actually describe transistor layers, circuits, performance, or process-only operations.

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Figure contexts:
{json.dumps(payload.get("figure_contexts", []), ensure_ascii=False, indent=2)}
"""


def write_interlayer_dielectric_agent_result(result: InterlayerDielectricAgentResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_interlayer_dielectric_csv(result: InterlayerDielectricAgentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "interlayer_dielectric.csv", INTERLAYER_DIELECTRIC_COLUMNS, result.interlayer_dielectric_rows)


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
