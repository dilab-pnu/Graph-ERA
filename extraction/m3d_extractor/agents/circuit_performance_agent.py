from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.vision.image_requests import add_image_request_summary
from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload
from m3d_extractor.schema.source_schema import CIRCUIT_PERFORMANCE_COLUMNS, normalize_rows


@dataclass
class CircuitPerformanceAgentResult:
    paper_id: str
    circuit_performance_rows: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    circuit_context_path: str | None = None
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return add_image_request_summary(asdict(self), agent="CircuitPerformanceAgent")


class CircuitPerformanceAgent:
    """Extract adaptive circuit-level representative performance rows."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        circuit_rows: list[dict[str, str]],
        circuit_context_path: Path | None = None,
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> CircuitPerformanceAgentResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        circuit_rows = circuit_rows or []
        prompt = self._build_prompt(paper_id, payload, circuit_rows)
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")

        if dry_run:
            return CircuitPerformanceAgentResult(
                paper_id=paper_id,
                circuit_performance_rows=[],
                missing_questions=["dry_run_only_no_llm_called"],
                figure_ids=[],
                circuit_context_path=str(circuit_context_path) if circuit_context_path else None,
                prompt_path=str(prompt_path) if prompt_path else None,
            )
        if self.llm is None:
            raise RuntimeError("CircuitPerformanceAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        rows = _valid_circuit_performance_rows(
            normalize_rows(
                "circuit_performance",
                parsed.get("circuit_performance", parsed.get("circuit_performance_rows", [])),
                paper_id=paper_id,
            ),
            allowed_circuit_labels={row.get("circuit_label", "") for row in circuit_rows if row.get("circuit_label")},
        )
        return CircuitPerformanceAgentResult(
            paper_id=paper_id,
            circuit_performance_rows=rows,
            missing_questions=_string_list(parsed.get("missing_questions", [])),
            figure_ids=[],
            circuit_context_path=str(circuit_context_path) if circuit_context_path else None,
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(
        self,
        paper_id: str,
        payload: dict[str, Any],
        circuit_rows: list[dict[str, str]],
    ) -> str:
        circuit_labels = sorted({row.get("circuit_label", "") for row in circuit_rows if row.get("circuit_label")})
        schema = {
            "paper_id": paper_id,
            "circuit_performance": [_empty_row(CIRCUIT_PERFORMANCE_COLUMNS, paper_id)],
            "missing_questions": [],
        }
        return f"""You are CircuitPerformanceAgent in the M3D source extraction pipeline.

Goal:
Extract only circuit_performance.csv. Do not extract transistor performance, layers, processes, or ILD rows.

Output columns:
{json.dumps(CIRCUIT_PERFORMANCE_COLUMNS, ensure_ascii=False)}

Allowed circuit labels:
{json.dumps(circuit_labels, ensure_ascii=False, indent=2)}

Extracted circuit.csv rows:
{json.dumps(circuit_rows, ensure_ascii=False, indent=2)}

Core workflow:
1. Consider each allowed circuit_label.
2. Identify numeric or numeric-range circuit-level performance metrics that the paper presents as evidence of that circuit/cell/array/unit operation.
3. Do not use a fixed metric vocabulary. Use concise metric wording from the paper.
4. For each circuit_label and distinct metric, output representative values. If the same metric is reported under distinct value-local measurement/operation conditions defined below, output separate rows for those conditions.
5. Do not stop after one or two headline values. Audit every accepted circuit/cell/array/unit for all distinct circuit-level metric families reported in the full markdown text. Tables and captions are allowed only when they already appear as text in the markdown.

Selection rules:
- Use only exact circuit labels from the allowed list.
- Include only circuit-level metrics. Do not include transistor mobility, threshold voltage, on/off ratio, subthreshold swing, or other device-only metrics unless the paper explicitly reports them as circuit-level output behavior.
- Prefer the value emphasized by the paper as reported, representative, best, peak, maximum, minimum, average, or summary-table value.
- Do not extract every sweep point, curve point, waveform sample, or repeated bias condition.
- If a circuit has several distinct metrics, output one representative row per metric and per value-local measurement/operation condition. Keep repeated sweep points out.
- Do not create vague qualitative operation rows. Circuit performance rows require an explicit numeric or numeric-range value written in the markdown text.
- Include only direct circuit/cell/array operation metrics that describe the extracted circuit itself.
- Exclude application benchmark metrics, system-level comparison metrics, material/interconnect metrics, fabrication/statistical yield, area saving, speedup, PSNR/accuracy/error, energy reduction, preservation/loss percentages, and simple operating-condition values unless the paper reports them as direct performance of the extracted circuit/cell.
- Search abstract, conclusion, tables, and captions in the markdown text for representative circuit values, but keep only values tied to the allowed circuit labels.
- Distinct circuit-level metrics may include voltage gain, noise margin, switching/transition voltage, oscillation frequency, delay/stage delay, retention time, access/write/read time, cell leakage current, power consumption, sensitivity, response/recovery time, linearity, logic operation, memory operation, write/read operation, or another directly reported circuit/cell operation metric.
- If a metric is reported for a circuit family and clearly applies to several extracted circuit labels, repeat it only for the supported circuit labels.
- Do not infer numeric values from plots. Use plot-derived values only when the numeric value is written in the markdown text or caption.
- Do not substitute a nearby metric for a missing one. For example, do not use voltage gain as a noise-margin row, operation=verified as a switching-frequency row, or retention as a leakage-current row.
- If a quantitative value is reported for a circuit behavior, prefer the quantitative metric row over a qualitative operation row.

Performance condition standard:
- condition is the value-local measurement or operation context directly needed to interpret or reproduce the reported circuit performance value.
- Evidence locality is strict. Use only condition text that is present in the full markdown text itself: the same sentence/table cell as the value, the same row/header, or a markdown caption that directly scopes that value.
- Do not use image pixels, external figure-context payloads, or visual interpretation to fill condition. If the performance value is text-supported but its condition is only visible in a figure image, keep the performance row and leave condition empty.
- Use compact source wording. Keep specific source notation such as VDD, Vctrl, input=0/1, load capacitance, before bending, after bending, or H2 concentration. Do not broaden it into a generic paraphrase.
- Put only these value-local contexts in condition:
  * supply, input, load, waveform, frequency, or bias: VDD=3 V, Vdd=0.4 V, Vctrl=1.2-3.5 V, input=0/1, load capacitance, input waveform/frequency.
  * circuit operation state: read state, write state, hold state, logic state, memory state, before bending, after bending, under illumination, dark state, gas-exposed state, before/after stress.
  * treatment/process state when it directly scopes the reported circuit value in text: after bending, after annealing, after passivation, optimized condition, before/after stress.
  * stage count or circuit size when it directly scopes the value: 3-stage RO, 55-stage RO, 5-stage ring oscillator, stage count in a delay/frequency row.
  * measurement temperature or sensing environment when tied to the value: 85 C, room temperature, H2 concentration=128 ppm, wavelength=637 nm, optical power=12 mW, input bias=0.1 V.
  * cycle, stress, retention, or read/write benchmark context: 100 cycles, after 1000 s, 1 fF node capacitance, refresh/no-refresh state, stated read/write condition.
- Do not put these in condition:
  * material names or material descriptors: MoS2, IGZO, ZnO, WSe2, CNT, oxide semiconductor, AuCl3-doped.
  * layer/device thickness: MoO3 thickness 9.31 nm, TCH=8 nm, tGI=8 nm, 2.5 nm-thick a-IWO channel.
  * stack/device/circuit descriptions that do not scope the value: single CFET device, optimized FET integrated into the CFET, laminated 3D inverter, transistor family names, circuit_label text itself.
  * background fabrication/process descriptions that do not directly scope the value: fabrication recipe, process method list, generic optimization strategy, process temperature mentioned away from the selected value. If a treatment/process state is the explicit variable or condition for the selected value, keep it as condition.
  * sample/statistical descriptions: 20 devices, 36 dies across 6 x 6 cm2 area, about 30 inverters, average of circuits, representative circuit, randomly picked circuits, all stages.
  * metric wording or generic reporting words: voltage gain, delay, field effect, output swing, reported, measured, operation shown, optimized condition, best, peak, maximum, minimum, average, representative.
- If a nearby sentence describes the device stack, material, process, sample population, or application benchmark but does not directly scope the reported value, leave it out.
- If no concrete value-local measurement or operation context is stated, leave condition empty.

Field rules:
1. paper_id must be "{paper_id}".
2. circuit_label must exactly match one allowed circuit label.
3. metric is the paper's circuit-level performance metric name.
4. value is the representative numeric or numeric-range value only. Do not include >, <, ~, "maximum", "average", or the unit in value. Do not output qualitative values such as verified, correct, stable, functional, proper, or full swing.
5. unit is the reported unit only.
6. qualifier must be only one of: "=", ">", "<", ">=", "<=", "~", "range".
7. condition must follow the Performance condition standard above.
8. If a table has a condition in a column header, row header, or caption that scopes the selected value, include that compact condition. If the header/caption is only a generic table title, leave condition empty.
9. If no concrete value-local measurement or operation condition is stated, leave condition empty.
10. If the paper reports the same metric for different explicit allowed measurement/operation conditions, keep separate rows for those condition-specific values.
11. For voltage gain, use unit "V/V" when the paper reports gain as a voltage gain or gain magnitude without another unit.
12. For powers of ten, use stable scientific notation: 10^8 -> value "1e8"; 1x10-15 -> value "1e-15"; >10^3 -> qualifier ">" and value "1e3".

Text-only performance policy:
- Do not create FIGURE_NEEDED requests for circuit_performance.
- Do not use external figure-context payloads or image pixels for circuit_performance.
- If the markdown does not contain a numeric/text value for a performance metric, omit that row.
- Apply the same text-only rule to condition: include a condition only when that measurement/operation context is explicitly written in markdown text near the selected value.

Before final JSON:
- Remove rows without supported circuit_label, metric, or value.
- Remove transistor-level performance rows.
- Remove rows whose value is qualitative rather than numeric or a numeric range.
- Keep one representative row per circuit_label + metric + value-local measurement/operation condition.
- missing_questions must be a list of plain strings.

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Return strict JSON only. No markdown.
"""


def write_circuit_performance_agent_result(result: CircuitPerformanceAgentResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_circuit_performance_csv(result: CircuitPerformanceAgentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "circuit_performance.csv", CIRCUIT_PERFORMANCE_COLUMNS, result.circuit_performance_rows)


def _valid_circuit_performance_rows(
    rows: list[dict[str, str]],
    *,
    allowed_circuit_labels: set[str],
) -> list[dict[str, str]]:
    valid: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if row.get("circuit_label") not in allowed_circuit_labels:
            continue
        metric = _clean(row.get("metric", ""))
        if not metric or not row.get("value"):
            continue
        row["metric"] = metric
        key = (
            row.get("circuit_label", ""),
            metric.lower(),
            _clean(row.get("value", "")).lower(),
            _clean(row.get("unit", "")).lower(),
            _clean(row.get("condition", "")).lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        valid.append(row)
    return valid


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
        return [item for item in (_clean(item) for item in value) if item and not item.startswith("FIGURE_NEEDED:")]
    if isinstance(value, str) and value.strip():
        item = value.strip()
        return [] if item.startswith("FIGURE_NEEDED:") else [item]
    return []


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())
