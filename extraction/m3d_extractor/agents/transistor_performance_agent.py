from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.vision.image_requests import add_image_request_summary
from m3d_extractor.pipeline.prompt_payload import full_markdown_prompt_payload
from m3d_extractor.schema.source_schema import TRANSISTOR_PERFORMANCE_COLUMNS, normalize_rows


TRANSISTOR_PERFORMANCE_METRICS = [
    "mobility",
    "threshold voltage",
    "on/off ratio",
    "subthreshold swing",
]


@dataclass
class TransistorPerformanceAgentResult:
    paper_id: str
    transistor_performance_rows: list[dict[str, str]]
    missing_questions: list[str]
    figure_ids: list[str]
    transistor_context_path: str | None = None
    prompt_path: str | None = None
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return add_image_request_summary(asdict(self), agent="TransistorPerformanceAgent")


class TransistorPerformanceAgent:
    """Extract transistor_performance.csv for fixed device-level metrics."""

    def __init__(self, llm: Any | None = None):
        self.llm = llm

    def run(
        self,
        package_dir: Path,
        *,
        transistor_rows: list[dict[str, str]],
        transistor_context_path: Path | None = None,
        dry_run: bool = False,
        prompt_path: Path | None = None,
    ) -> TransistorPerformanceAgentResult:
        payload = full_markdown_prompt_payload(package_dir)
        paper_id = payload["paper_id"]
        transistor_rows = transistor_rows or []
        prompt = self._build_prompt(paper_id, payload, transistor_rows)
        if prompt_path:
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(prompt, encoding="utf-8")

        if dry_run:
            return TransistorPerformanceAgentResult(
                paper_id=paper_id,
                transistor_performance_rows=[],
                missing_questions=["dry_run_only_no_llm_called"],
                figure_ids=[],
                transistor_context_path=str(transistor_context_path) if transistor_context_path else None,
                prompt_path=str(prompt_path) if prompt_path else None,
            )
        if self.llm is None:
            raise RuntimeError("TransistorPerformanceAgent requires an llm client unless dry_run=True.")

        parsed = self.llm.generate_json(prompt)
        rows = _valid_transistor_performance_rows(
            normalize_rows(
                "transistor_performance",
                parsed.get("transistor_performance", parsed.get("transistor_performance_rows", [])),
                paper_id=paper_id,
            ),
            allowed_transistor_labels={row.get("transistor_label", "") for row in transistor_rows if row.get("transistor_label")},
        )
        return TransistorPerformanceAgentResult(
            paper_id=paper_id,
            transistor_performance_rows=rows,
            missing_questions=_string_list(parsed.get("missing_questions", [])),
            figure_ids=[],
            transistor_context_path=str(transistor_context_path) if transistor_context_path else None,
            prompt_path=str(prompt_path) if prompt_path else None,
            llm_stats=self.llm.stats() if hasattr(self.llm, "stats") else None,
        )

    def _build_prompt(
        self,
        paper_id: str,
        payload: dict[str, Any],
        transistor_rows: list[dict[str, str]],
    ) -> str:
        transistor_labels = sorted({row.get("transistor_label", "") for row in transistor_rows if row.get("transistor_label")})
        schema = {
            "paper_id": paper_id,
            "transistor_performance": [_empty_row(TRANSISTOR_PERFORMANCE_COLUMNS, paper_id)],
            "missing_questions": [],
        }
        return f"""You are TransistorPerformanceAgent in the M3D source extraction pipeline.

Goal:
Extract only transistor_performance.csv. Do not extract layers, processes, circuits, or ILD rows.

Output columns:
{json.dumps(TRANSISTOR_PERFORMANCE_COLUMNS, ensure_ascii=False)}

Allowed transistor labels:
{json.dumps(transistor_labels, ensure_ascii=False, indent=2)}

Extracted transistor.csv rows:
{json.dumps(transistor_rows, ensure_ascii=False, indent=2)}

Metric scope:
Extract only these transistor-level metrics:
{json.dumps(TRANSISTOR_PERFORMANCE_METRICS, ensure_ascii=False, indent=2)}

Core workflow:
1. Consider each allowed transistor_label.
2. Search only the full markdown text for the four fixed transistor-level metrics. Tables and captions are allowed only when they already appear as text in the markdown.
3. For each transistor_label and metric, output representative values. If the same metric is reported under distinct value-local measurement/operation conditions defined below, output separate rows for those conditions.
4. If a value is unsupported or only visible in figure pixels, leave it out. Do not request vision for performance values.

Selection rules:
- Use only exact transistor labels from the allowed list.
- Use metric names exactly as one of the four fixed metric strings.
- Prefer the value emphasized by the paper as reported, representative, best, peak, maximum, minimum, average, or table-summary value.
- Do not extract every sweep point, every curve point, or repeated bias-condition samples.
- Do extract separate rows when the paper explicitly highlights the same metric under different value-local device operating regimes, measurement states, or benchmark conditions.
- If the paper reports one value for a device family that clearly applies to multiple extracted transistor labels, repeat it for those labels only when the source supports that shared assignment.
- Do not put circuit-level metrics here.
- Do not infer performance from plots. Use plot-derived values only when the numeric value is written in the markdown text or caption.

Performance condition standard:
- condition is the value-local measurement or operation context directly needed to interpret or reproduce the reported performance value.
- Evidence locality is strict. Use only condition text that is present in the full markdown text itself: the same sentence/table cell as the value, the same row/header, or a markdown caption that directly scopes that value.
- Do not use image pixels, external figure-context payloads, or visual interpretation to fill condition. If the performance value is text-supported but its condition is only visible in a figure image, keep the performance row and leave condition empty.
- Use compact source wording. Keep specific source notation such as VDS, VGS, VDD, Lch, W/L, before bending, after bending, or H2 concentration. Do not broaden it into a generic paraphrase.
- Put only these value-local contexts in condition:
  * voltage or bias: VDS=1 V, VGS=0 V, VD=-1 V, VBG=40 V, VG sweep range, gate/back-gate bias.
  * operation or measurement state: read state, write state, before bending, after bending, under illumination, dark state, gas-exposed state, before/after stress.
  * treatment/process state when it directly scopes the reported value in text: PMA=275 C, after annealing, O plasma treated, OHAD + O plasma, before/after passivation.
  * geometry when it directly scopes the measurement: W=10 um; L=16 um, Lch=5 um, LG=50 nm, W/L=30/5 um.
  * measurement temperature or environment when tied to the value: 85 C, room temperature, vacuum, air, H2 concentration=128 ppm.
  * cycle, stress, retention, or read/write context: 100 cycles, after 1000 s, stress time, retention time, stated read/write condition.
- Do not put these in condition:
  * material names or material descriptors: MoS2, IGZO, ZnO, WSe2, CNT, AuCl3-doped.
  * layer/device thickness: MoO3 thickness 9.31 nm, TCH=8 nm, tGI=8 nm, 2.5 nm-thick a-IWO channel.
  * stack or device descriptions: single CFET device, optimized ZnO FET integrated into the CFET, n-type transistor, p-type transistor, long-channel TFT, device family names.
  * background fabrication/process descriptions that do not directly scope the value: fabrication recipe, process method list, generic annealed sample, generic plasma-treated device, process temperature mentioned away from the selected value. If a process/treatment state is the explicit variable or condition for the selected value, keep it as condition.
  * sample/statistical descriptions: 20 devices, 36 dies across 6 x 6 cm2 area, average of devices, representative device, randomly picked devices, all devices.
  * metric wording or generic reporting words: mobility, threshold voltage, field effect, reported, measured, optimized condition, best, peak, maximum, minimum, average, representative.
- If a nearby sentence describes the device stack, material, process, or sample population but does not directly scope the reported value, leave it out.
- If no concrete value-local measurement or operation context is stated, leave condition empty.

Field rules:
1. paper_id must be "{paper_id}".
2. transistor_label must exactly match one allowed transistor label.
3. metric must be one of the four fixed strings.
4. value is the numeric/text value only. Do not include >, <, ~, "maximum", "average", or the unit in value.
5. unit is the reported unit only.
6. qualifier must be only one of: "=", ">", "<", ">=", "<=", "~", "range".
7. condition must follow the Performance condition standard above.
8. If a table has a condition in a column header, row header, or caption that scopes the selected value, include that compact condition. If the header/caption is only a generic table title, leave condition empty.
9. If no concrete value-local measurement or operation condition is stated, leave condition empty.
10. If the paper reports the same metric for different explicit allowed measurement/operation conditions, keep separate rows for those condition-specific values.

Metric-unit consistency:
- Values with units such as mV/dec, mV dec-1, mV/Dec., or mV decade-1 are subthreshold swing, not threshold voltage.
- threshold voltage must be a voltage-like metric with units such as V or mV and threshold/Vth wording.
- mobility uses mobility wording and units such as cm2/Vs, cm² V−1 s−1, or equivalent.
- on/off ratio is unitless and often written as Ion/Ioff, ION/IOFF, on/off, >10^x, or 1eX.
- For on/off ratio values, write powers of ten in stable scientific notation: 10^8 -> value "1e8"; >10^8 -> qualifier ">" and value "1e8"; 10^6-10^7 -> qualifier "range" and value "1e6-1e7". Never put a bare "10" in value with "^" in condition.
- If metric wording and unit conflict, trust the unit-family rule above and use the compatible fixed metric.
- Do not extract on-current, off-current, on-resistance, contact resistance, transconductance, hysteresis, or capacitance as transistor_performance rows in this extraction schema.

Text-only performance policy:
- Do not create FIGURE_NEEDED requests for transistor_performance.
- Do not use external figure-context payloads or image pixels for transistor_performance.
- If the markdown does not contain a numeric/text value for a performance metric, omit that row.
- Apply the same text-only rule to condition: include a condition only when that measurement/operation context is explicitly written in markdown text near the selected value.

Before final JSON:
- Remove rows without a supported transistor_label, metric, or value.
- Remove rows for circuit-level performance.
- Keep one representative row per transistor_label + metric + value-local measurement/operation condition.
- missing_questions must be a list of plain strings.

Expected JSON shape:
{json.dumps(schema, ensure_ascii=False, indent=2)}

BEGIN FULL PAPER MARKDOWN
{payload.get("full_paper_markdown", "")}
END FULL PAPER MARKDOWN

Return strict JSON only. No markdown.
"""


def write_transistor_performance_agent_result(result: TransistorPerformanceAgentResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_transistor_performance_csv(result: TransistorPerformanceAgentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "transistor_performance.csv", TRANSISTOR_PERFORMANCE_COLUMNS, result.transistor_performance_rows)


def _valid_transistor_performance_rows(
    rows: list[dict[str, str]],
    *,
    allowed_transistor_labels: set[str],
) -> list[dict[str, str]]:
    valid: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if row.get("transistor_label") not in allowed_transistor_labels:
            continue
        metric = _canonical_metric(row.get("metric", ""), row=row)
        if not metric or not row.get("value"):
            continue
        row["metric"] = metric
        key = (
            row.get("transistor_label", ""),
            metric,
            _clean(row.get("value", "")).lower(),
            _clean(row.get("unit", "")).lower(),
            _clean(row.get("condition", "")).lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        valid.append(row)
    return valid


def _canonical_metric(value: str, *, row: dict[str, str] | None = None) -> str:
    text = _clean(value).lower()
    if not text:
        return ""
    row = row or {}
    unit = _clean(row.get("unit", "")).lower()
    value_text = _clean(row.get("value", "")).lower()
    unit_value_text = f"{unit} {value_text}"
    if (
        "mv/dec" in unit_value_text
        or "mv dec" in unit_value_text
        or "mv decade" in unit_value_text
        or "dec-1" in unit_value_text
    ):
        return "subthreshold swing"
    if "cm2" in unit_value_text or "cm²" in unit_value_text:
        if "v" in unit_value_text and ("s" in unit_value_text or "sec" in unit_value_text):
            return "mobility"
    if "10^" in value_text or "1e" in value_text or "ion" in text or "ioff" in text:
        if "ratio" in text or "on" in text or "off" in text or "ion" in text or "ioff" in text:
            return "on/off ratio"
    if "mobility" in text:
        return "mobility"
    if "threshold" in text or text in {"vth", "v_th"}:
        return "threshold voltage"
    compact = text.replace("-", " ").replace("_", " ")
    if "on/off" in compact or "on off" in compact or "ion/ioff" in compact or "i on/i off" in compact:
        return "on/off ratio"
    if "subthreshold" in compact or "sub threshold" in compact or compact in {"ss", "s s"}:
        return "subthreshold swing"
    return text if text in TRANSISTOR_PERFORMANCE_METRICS else ""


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
