from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any


METADATA_COLUMNS = [
    "paper_id",
    "title",
    "journal",
    "doi",
    "year",
]

PAPER_STACK_COLUMNS = [
    "paper_id",
    "thermal_budget",
]

PAPER_SCREENING_COLUMNS = [
    "paper_id",
    "decision",
    "m3d_relevance",
    "m3d_evidence",
    "exclusion_reason",
]

TRANSISTOR_COLUMNS = [
    "paper_id",
    "transistor_label",
    "layer_label",
    "tier_order",
    "polarity",
    "device_structure",
    "layer_type",
    "layer_material",
    "layer_thickness",
]

TRANSISTOR_PROCESS_COLUMNS = [
    "paper_id",
    "transistor_label",
    "layer_label",
    "process_step_order",
    "process_raw_text",
    "method",
    "process_temperature",
    "process_time",
    "process_ambient",
]

CIRCUIT_COLUMNS = [
    "paper_id",
    "circuit_label",
    "circuit_type",
    "composed_of_transistor_labels",
]

CIRCUIT_TRANSISTOR_INVENTORY_COLUMNS = [
    "paper_id",
    "circuit_label",
    "transistor_label",
    "role_in_circuit",
]

TRANSISTOR_PERFORMANCE_COLUMNS = [
    "paper_id",
    "transistor_label",
    "metric",
    "value",
    "unit",
    "qualifier",
    "condition",
]

CIRCUIT_PERFORMANCE_COLUMNS = [
    "paper_id",
    "circuit_label",
    "metric",
    "value",
    "unit",
    "qualifier",
    "condition",
]

INTERLAYER_DIELECTRIC_COLUMNS = [
    "paper_id",
    "ild_label",
    "material",
    "thickness",
]

INTERLAYER_DIELECTRIC_PROCESS_COLUMNS = [
    "paper_id",
    "ild_label",
    "process_step_order",
    "process_raw_text",
    "method",
    "process_temperature",
    "process_time",
    "process_ambient",
]

CSV_SCHEMAS = {
    "metadata": METADATA_COLUMNS,
    "paper_screening": PAPER_SCREENING_COLUMNS,
    "paper_stack": PAPER_STACK_COLUMNS,
    "transistor": TRANSISTOR_COLUMNS,
    "transistor_process": TRANSISTOR_PROCESS_COLUMNS,
    "circuit": CIRCUIT_COLUMNS,
    "circuit_transistor_inventory": CIRCUIT_TRANSISTOR_INVENTORY_COLUMNS,
    "transistor_performance": TRANSISTOR_PERFORMANCE_COLUMNS,
    "circuit_performance": CIRCUIT_PERFORMANCE_COLUMNS,
    "interlayer_dielectric": INTERLAYER_DIELECTRIC_COLUMNS,
    "interlayer_dielectric_process": INTERLAYER_DIELECTRIC_PROCESS_COLUMNS,
}

TRANSISTOR_LAYER_ROLES = [
    "channel",
    "gate_dielectric",
    "gate_electrode",
    "source_drain",
]

PERFORMANCE_QUALIFIERS = {"=", ">", "<", ">=", "<=", "~", "range"}

GENERIC_MATERIAL_ROLE_VALUES = {
    "material",
    "materials",
    "interlayer dielectric",
    "ild",
    "insulating layer",
    "insulation layer",
    "dielectric layer",
    "gate dielectric",
    "gate electrode",
    "source drain",
    "source/drain",
    "source-drain",
    "source and drain",
    "channel",
    "transistor layer",
    "layer",
    "passivation",
    "passivation layer",
    "encapsulation",
    "encapsulation layer",
    "capping layer",
    "buffer layer",
    "substrate oxide",
    "oxide layer",
    "metal",
    "semiconductor",
    "dielectric",
}

PROCESS_GAS_TOKENS = {
    "ar",
    "bcl3",
    "cf4",
    "ch4",
    "cl2",
    "co2",
    "h2",
    "hcl",
    "he",
    "n2",
    "n2o",
    "nh3",
    "o2",
    "o3",
    "sf6",
    "sih4",
}


def empty_row(table_name: str, *, paper_id: str = "") -> dict[str, str]:
    row = {column: "" for column in CSV_SCHEMAS[table_name]}
    if "paper_id" in row:
        row["paper_id"] = paper_id
    return row


def normalize_row(table_name: str, row: dict[str, Any], *, paper_id: str = "") -> dict[str, str]:
    normalized = empty_row(table_name, paper_id=paper_id)
    for column in CSV_SCHEMAS[table_name]:
        value = row.get(column, "")
        normalized[column] = normalize_cell(value)
    if paper_id:
        normalized["paper_id"] = paper_id
    if table_name == "interlayer_dielectric":
        normalized["material"] = normalize_material_cell(normalized["material"])
    elif table_name == "interlayer_dielectric_process":
        normalized["process_ambient"] = normalize_process_ambient_cell(normalized["process_ambient"])
    elif table_name == "transistor":
        normalized["layer_material"] = normalize_material_cell(normalized["layer_material"])
    elif table_name == "transistor_process":
        normalized["process_ambient"] = normalize_process_ambient_cell(normalized["process_ambient"])
    elif table_name in {"transistor_performance", "circuit_performance"}:
        normalize_performance_row(normalized)
    return normalized


def normalize_rows(table_name: str, rows: Iterable[dict[str, Any]], *, paper_id: str = "") -> list[dict[str, str]]:
    return [normalize_row(table_name, row, paper_id=paper_id) for row in rows if isinstance(row, dict)]


def normalize_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(normalize_cell(item) for item in value if normalize_cell(item))
    text = str(value).strip()
    return " ".join(text.split())


def normalize_material_cell(value: str) -> str:
    text = normalize_cell(value)
    if not text:
        return ""
    lowered = text.lower().replace("_", " ").replace("-", " ")
    lowered = " ".join(lowered.split())
    if lowered in GENERIC_MATERIAL_ROLE_VALUES:
        return ""
    if looks_like_process_gas_recipe(lowered):
        return ""
    material_aliases = {
        "polytetrafluoroethylene": "PTFE",
    }
    if lowered in material_aliases:
        return material_aliases[lowered]
    return text


def normalize_process_ambient_cell(value: str) -> str:
    text = normalize_cell(value)
    if not text:
        return ""
    ambient_aliases = {
        "ozone": "O3",
        "oxygen": "O2",
        "nitrogen": "N2",
        "argon": "Ar",
        "hydrogen": "H2",
    }
    alias_key = text.strip().lower()
    if alias_key in ambient_aliases:
        return ambient_aliases[alias_key]
    return _normalize_gas_flow_recipe(text)


def normalize_performance_row(row: dict[str, str]) -> None:
    """Normalize performance value/unit/qualifier/condition shape.

    This is schema-level sanitation, not answer repair. It only moves text the
    model already emitted into the agreed CSV columns:
    - value: reported numeric/range/qualitative value without comparison sign
    - unit: reported unit only
    - qualifier: one of =, >, <, >=, <=, ~, range
    - condition: measurement context and descriptive selection words
    """
    value = normalize_cell(row.get("value", ""))
    unit = normalize_cell(row.get("unit", ""))
    qualifier = normalize_cell(row.get("qualifier", ""))
    condition = normalize_cell(row.get("condition", ""))

    value, qualifier = _extract_value_qualifier(value, qualifier)
    qualifier = _canonical_performance_qualifier(qualifier)

    if qualifier not in PERFORMANCE_QUALIFIERS:
        if qualifier:
            condition = _append_condition(condition, qualifier)
        qualifier = _default_performance_qualifier(value)
    elif qualifier == "" and value:
        qualifier = _default_performance_qualifier(value)

    value = _canonical_performance_value(value, row.get("metric", ""))
    value, inferred_unit = _split_value_unit(value)
    if inferred_unit and not unit:
        unit = inferred_unit

    row["value"] = value
    row["unit"] = unit
    row["qualifier"] = qualifier
    row["condition"] = condition


def _canonical_performance_value(value: str, metric: str) -> str:
    text = normalize_cell(value)
    if not text:
        return ""

    normalized = text.translate(
        {
            ord(chr(0x00D7)): "x",
            ord(chr(0x2212)): "-",
            ord(chr(0x2010)): "-",
            ord(chr(0x2011)): "-",
            ord(chr(0x2012)): "-",
            ord(chr(0x2013)): "-",
            ord(chr(0x2014)): "-",
        }
    )
    normalized = re.sub(r"\s+", "", normalized)
    sci_match = re.fullmatch(r"1x10\^?([+-]?\d+)", normalized, flags=re.IGNORECASE)
    if sci_match:
        return f"1e{sci_match.group(1)}"
    ten_power_match = re.fullmatch(r"10\^([+-]?\d+)", normalized, flags=re.IGNORECASE)
    if ten_power_match:
        return f"1e{ten_power_match.group(1)}"

    metric_norm = normalize_cell(metric).lower()
    if ("on/off" in metric_norm or "ion" in metric_norm or "ioff" in metric_norm) and re.fullmatch(r"10[2-9]", normalized):
        return f"1e{normalized[-1]}"
    return text


def _extract_value_qualifier(value: str, qualifier: str) -> tuple[str, str]:
    text = value.strip()
    if not text:
        return value, qualifier
    operator_prefixes = (
        (">=", ">="),
        ("<=", "<="),
        (">", ">"),
        ("<", "<"),
        ("~", "~"),
        (chr(0x2265), ">="),
        (chr(0x2264), "<="),
        (chr(0x2248), "~"),
        (chr(0x2243), "~"),
        (chr(0x223C), "~"),
    )
    for prefix, canonical in operator_prefixes:
        if text.startswith(prefix):
            return text[len(prefix) :].strip(), qualifier or canonical
    return value, qualifier


def _canonical_performance_qualifier(value: str) -> str:
    text = normalize_cell(value).lower()
    if not text:
        return ""
    aliases = {
        "equal": "=",
        "equals": "=",
        "reported": "",
        "representative": "",
        "best": "",
        "peak": "",
        "maximum": "",
        "max": "",
        "highest": "",
        "minimum": "",
        "min": "",
        "lowest": "",
        "average": "",
        "avg": "",
        "median": "",
        "typical": "",
        "about": "~",
        "approx": "~",
        "approximately": "~",
        "around": "~",
        "exceeding": ">",
        "greater than": ">",
        "less than": "<",
        "range": "range",
    }
    if text in PERFORMANCE_QUALIFIERS:
        return text
    return aliases.get(text, value)


def _default_performance_qualifier(value: str) -> str:
    if not value:
        return ""
    text = value.strip()
    if _looks_like_range_value(text):
        return "range"
    return "="


def _looks_like_range_value(value: str) -> bool:
    text = value.strip().lower()
    if " to " in text:
        return True
    return bool(re.search(r"\d\s*-\s*\d", text))


def _split_value_unit(value: str) -> tuple[str, str]:
    text = value.strip()
    if not text:
        return "", ""
    match = re.match(
        r"^([+-]?\d+(?:\.\d+)?(?:\s*(?:-|to)\s*[+-]?\d+(?:\.\d+)?)?)\s+"
        r"([^\d\s][^\n]{0,60}|[A-Za-z%/.\-^()+][^\n]{0,60})$",
        text,
    )
    if not match:
        return value, ""
    numeric, unit = match.groups()
    # Do not split exponent notation such as "1e-15 A/um" incorrectly.
    if re.search(r"\be\s*[-+]?\d+$", numeric.lower()):
        return value, ""
    return numeric.strip(), unit.strip()


def _append_condition(condition: str, addition: str) -> str:
    addition = normalize_cell(addition)
    if not addition:
        return condition
    if not condition:
        return addition
    if addition.lower() in condition.lower():
        return condition
    return f"{condition}; {addition}"


def _normalize_gas_flow_recipe(text: str) -> str:
    """Normalize compact gas-flow recipes without changing their meaning.

    Example:
    SiH4:N2O:N2 = 150 sccm:710 sccm:180 sccm
    -> SiH4/N2O/N2 = 150/710/180 sccm
    """
    if "=" not in text or "sccm" not in text.lower():
        return text
    left, right = [part.strip() for part in text.split("=", 1)]
    gases = [part.strip() for part in re.split(r"[:/;,]+", left) if part.strip()]
    flows = re.findall(r"(\d+(?:\.\d+)?)\s*sccm", right, flags=re.IGNORECASE)
    if len(gases) >= 2 and len(flows) == len(gases):
        return f"{'/'.join(gases)} = {'/'.join(flows)} sccm"
    return text


def looks_like_process_gas_recipe(value: str) -> bool:
    compact = value.replace(" ", "")
    if "sccm" in compact:
        return True
    parts = [
        re.sub(r"[^a-z0-9.]", "", part)
        for part in re.split(r"[/,:;+=()]+", compact)
        if part
    ]
    if not parts:
        return False
    has_gas = any(part in PROCESS_GAS_TOKENS for part in parts)
    if not has_gas:
        return False
    return all(part in PROCESS_GAS_TOKENS or _is_number(part) for part in parts)


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True
