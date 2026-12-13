from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from m3d_extractor.schema.source_schema import CSV_SCHEMAS, normalize_rows


PERFORMANCE_TABLES = {"transistor_performance", "circuit_performance"}


def apply_vision_observations_to_csv_dir(csv_dir: Path, observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge resolved VisionAgent observations into source CSVs.

    VisionAgent is an explicit follow-up extractor for cells that text agents
    marked as FIGURE_NEEDED. This merge is deliberately conservative:
    unresolved observations are ignored, non-empty cells are never overwritten,
    performance tables are never image-filled, and only source CSV schema fields
    are filled.
    """

    csv_dir = Path(csv_dir)
    applied: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []

    # Text agents are instructed to leave figure-only cells empty, but an LLM
    # can still emit the request marker into the cell itself. Treat that marker
    # as control metadata, never as a scientific value. Clearing it before the
    # merge lets a resolved observation fill the cell and leaves unresolved
    # requests as an ordinary blank value in the final source CSV.
    for table, columns in CSV_SCHEMAS.items():
        path = csv_dir / f"{table}.csv"
        if not path.exists():
            continue
        rows = _read_csv(path)
        if _clear_figure_needed_placeholders(rows, columns):
            _write_csv(path, columns, normalize_rows(table, rows))

    grouped: dict[str, list[dict[str, Any]]] = {}
    for observation in observations:
        table = _clean(observation.get("table"))
        if table:
            grouped.setdefault(table, []).append(observation)

    for table, table_observations in grouped.items():
        if table in PERFORMANCE_TABLES:
            skipped.extend(_skip_rows(table_observations, "performance_vision_merge_disabled"))
            continue
        if table not in CSV_SCHEMAS:
            skipped.extend(_skip_rows(table_observations, "unknown_table"))
            continue
        path = csv_dir / f"{table}.csv"
        if not path.exists():
            skipped.extend(_skip_rows(table_observations, "missing_csv"))
            continue
        rows = _read_csv(path)
        changed = False
        for observation in table_observations:
            if _truthy(observation.get("unresolved")):
                skipped.append(_skip_row(observation, "unresolved"))
                continue
            if not _clean(observation.get("answer")):
                skipped.append(_skip_row(observation, "empty_answer"))
                continue
            if table == "transistor":
                changed |= _apply_transistor(rows, observation, applied, skipped)
            elif table == "transistor_process":
                changed |= _apply_transistor_process(csv_dir, rows, observation, applied, skipped)
            else:
                changed |= _apply_schema_cell(table, rows, observation, applied, skipped)
        if table == "transistor_process":
            changed |= _fill_process_ambient_from_raw(rows)
        if changed:
            rows = normalize_rows(table, rows)
            _write_csv(path, CSV_SCHEMAS[table], rows)

    return {"applied": applied, "skipped": skipped}


def _apply_schema_cell(
    table: str,
    rows: list[dict[str, str]],
    observation: dict[str, Any],
    applied: list[dict[str, str]],
    skipped: list[dict[str, str]],
) -> bool:
    field = _clean(observation.get("field"))
    if field not in CSV_SCHEMAS[table]:
        skipped.append(_skip_row(observation, "field_not_in_schema"))
        return False
    candidates = _matched_rows(rows, _clean(observation.get("target"))) or rows[:1]
    return _fill_empty(candidates, field, _answer_with_unit(observation), observation, applied, skipped)


def _apply_transistor(
    rows: list[dict[str, str]],
    observation: dict[str, Any],
    applied: list[dict[str, str]],
    skipped: list[dict[str, str]],
) -> bool:
    field = _clean(observation.get("field"))
    target = _clean(observation.get("target"))
    if not target:
        skipped.append(_skip_row(observation, "missing_target"))
        return False

    if field in {"tier_order", "polarity", "device_structure", "layer_material", "layer_thickness"}:
        value = _normalize_transistor_vision_value(field, _answer_with_unit(observation))
        if not value:
            skipped.append(_skip_row(observation, "invalid_or_empty_schema_value"))
            return False
        return _fill_empty(
            _matched_rows(rows, target),
            field,
            value,
            observation,
            applied,
            skipped,
        )

    if field in {"channel", "gate_dielectric", "gate_electrode", "source_drain"}:
        candidates = [
            row
            for row in rows
            if row.get("layer_type") == field
            and (_same(row.get("transistor_label"), target) or _same(row.get("layer_label"), target))
        ]
        return _fill_empty(candidates, "layer_material", _answer_with_unit(observation), observation, applied, skipped)

    skipped.append(_skip_row(observation, "field_not_supported_for_transistor_merge"))
    return False


def _apply_transistor_process(
    csv_dir: Path,
    rows: list[dict[str, str]],
    observation: dict[str, Any],
    applied: list[dict[str, str]],
    skipped: list[dict[str, str]],
) -> bool:
    field = _clean(observation.get("field"))
    if field == "process_method":
        field = "method"
    target_info = _parse_process_target(_clean(observation.get("target")))
    target = target_info["layer_label"]
    if field not in CSV_SCHEMAS["transistor_process"]:
        skipped.append(_skip_row(observation, "field_not_in_schema"))
        return False
    if not target:
        skipped.append(_skip_row(observation, "missing_target"))
        return False

    value = _answer_with_unit(observation)
    if not value:
        skipped.append(_skip_row(observation, "invalid_or_empty_schema_value"))
        return False

    transistor_row = _transistor_row_for_layer(csv_dir, target)
    candidates = _matched_process_rows(rows, target_info)
    if candidates:
        if field == "process_raw_text":
            changed = _fill_process_raw_text(candidates, value, observation, applied)
            if changed:
                return True
        if field == "method" and all(row.get(field) for row in candidates):
            if any(_same(row.get(field), value) for row in candidates):
                skipped.append(_skip_row(observation, "duplicate_process_method_for_layer"))
                return False
            if not transistor_row:
                skipped.append(_skip_row(observation, "no_matching_transistor_layer_for_additional_process_row"))
                return False
            return _append_transistor_process_row(rows, transistor_row, field, value, observation, applied)
        return _fill_empty(candidates, field, value, observation, applied, skipped)

    if not transistor_row:
        skipped.append(_skip_row(observation, "no_matching_transistor_layer_for_process_row"))
        return False

    return _append_transistor_process_row(rows, transistor_row, field, value, observation, applied)


def _parse_process_target(target: str) -> dict[str, str]:
    target = _clean(target)
    step = ""
    match = re.match(r"^(?P<label>.+?)\[step=(?P<step>[^\]]+)\]$", target)
    if match:
        target = _clean(match.group("label"))
        step = _clean(match.group("step"))
    return {"layer_label": target, "process_step_order": step}


def _matched_process_rows(rows: list[dict[str, str]], target_info: dict[str, str]) -> list[dict[str, str]]:
    candidates = _matched_rows(rows, target_info.get("layer_label", ""))
    step = _clean(target_info.get("process_step_order"))
    if step:
        narrowed = [row for row in candidates if _same(row.get("process_step_order"), step)]
        if narrowed:
            return narrowed
    return candidates


def _fill_process_raw_text(
    candidates: list[dict[str, str]],
    value: str,
    observation: dict[str, Any],
    applied: list[dict[str, str]],
) -> bool:
    """Fill process_raw_text while allowing replacement of merge-generated placeholders."""

    changed = False
    for row in candidates:
        current = _clean(row.get("process_raw_text"))
        if current and not _looks_like_generated_process_text(current):
            continue
        row["process_raw_text"] = value
        applied.append(_applied_row(observation, "process_raw_text"))
        changed = True
    return changed


def _looks_like_generated_process_text(value: str) -> bool:
    value = _clean(value).lower()
    return value.endswith(
        (
            " formation",
            " temperature-defined process",
            " time-defined process",
            " ambient-defined process",
            " process",
        )
    )


def _fill_process_ambient_from_raw(rows: list[dict[str, str]]) -> bool:
    changed = False
    for row in rows:
        if _clean(row.get("process_ambient")):
            continue
        ambient = _ambient_from_process_raw_text(row.get("process_raw_text", ""))
        if ambient:
            row["process_ambient"] = ambient
            changed = True
    return changed


def _ambient_from_process_raw_text(value: str) -> str:
    text = _clean(value)
    if not text:
        return ""
    parentheticals = re.findall(r"\(([^()]*)\)", text)
    for item in parentheticals:
        compact = _clean(item).replace("*", "")
        normalized = compact.lower().replace(" ", "")
        if normalized in {"o2", "o2plasma"}:
            return "O2 plasma"
        if normalized == "o3":
            return "O3"
        if normalized == "h2o":
            return "H2O"
        if normalized == "n2":
            return "N2"
        if normalized == "ar":
            return "Ar"
        if normalized in {"forminggas", "h2n2", "n2h2"}:
            return "forming gas"
    return ""


def _append_transistor_process_row(
    rows: list[dict[str, str]],
    transistor_row: dict[str, str],
    field: str,
    value: str,
    observation: dict[str, Any],
    applied: list[dict[str, str]],
) -> bool:
    layer_label = transistor_row.get("layer_label", "")
    same_layer_count = sum(1 for row in rows if _same(row.get("layer_label"), layer_label))

    row = {column: "" for column in CSV_SCHEMAS["transistor_process"]}
    row["paper_id"] = _clean(observation.get("paper_id")) or transistor_row.get("paper_id", "")
    row["transistor_label"] = transistor_row.get("transistor_label", "")
    row["layer_label"] = layer_label
    row["process_step_order"] = str(same_layer_count + 1)
    if field == "process_raw_text":
        row["process_raw_text"] = value
    row[field] = value
    rows.append(row)
    applied.append(_applied_row(observation, field))
    return True


def _fill_empty(
    candidates: list[dict[str, str]],
    field: str,
    value: str,
    observation: dict[str, Any],
    applied: list[dict[str, str]],
    skipped: list[dict[str, str]],
) -> bool:
    changed = False
    for row in candidates:
        if not _is_missing_cell(row.get(field)):
            continue
        row[field] = value
        applied.append(_applied_row(observation, field))
        changed = True
    if not changed:
        skipped.append(_skip_row(observation, "no_empty_matching_cell"))
    return changed


def _clear_figure_needed_placeholders(rows: list[dict[str, str]], columns: list[str]) -> bool:
    changed = False
    for row in rows:
        for column in columns:
            if _is_figure_needed_placeholder(row.get(column)):
                row[column] = ""
                changed = True
    return changed


def _is_missing_cell(value: Any) -> bool:
    return not _clean(value) or _is_figure_needed_placeholder(value)


def _is_figure_needed_placeholder(value: Any) -> bool:
    return _clean(value).upper().startswith("FIGURE_NEEDED")


def _matched_rows(rows: list[dict[str, str]], target: str) -> list[dict[str, str]]:
    if not target:
        return []
    target = re.sub(r"\[step=[^\]]+\]$", "", target).strip()
    label_columns = ("ild_label", "layer_label", "transistor_label", "circuit_label")
    return [row for row in rows if any(_same(row.get(column), target) for column in label_columns)]


def _transistor_row_for_layer(csv_dir: Path, target: str) -> dict[str, str] | None:
    path = csv_dir / "transistor.csv"
    if not path.exists():
        return None
    for row in _read_csv(path):
        if _same(row.get("layer_label"), target):
            return row
    return None


def _answer_with_unit(observation: dict[str, Any]) -> str:
    answer = _clean(observation.get("answer"))
    unit = _clean(observation.get("unit"))
    if unit and unit.lower() not in answer.lower():
        return f"{answer} {unit}".strip()
    return answer


def _normalize_transistor_vision_value(field: str, value: str) -> str:
    value = _clean(value)
    if not value:
        return ""
    lower = value.lower()
    if field == "tier_order":
        for token in lower.replace("-", " ").split():
            if token.isdigit():
                return token
        if any(term in lower for term in ("bottom", "lower", "first", "tier 1", "tier1", "feol")):
            return "1"
        if any(term in lower for term in ("top", "upper", "second", "tier 2", "tier2", "beol")):
            return "2"
        if any(term in lower for term in ("third", "tier 3", "tier3")):
            return "3"
        return ""
    if field == "polarity":
        if "ambipolar" in lower:
            return "ambipolar"
        if "p-type" in lower or "p type" in lower or "p-channel" in lower or "p channel" in lower:
            return "p-type"
        if "n-type" in lower or "n type" in lower or "n-channel" in lower or "n channel" in lower:
            return "n-type"
        return ""
    if field == "device_structure":
        allowed = {
            "planar": "planar",
            "finfet": "FinFET",
            "double-gate": "double-gate",
            "double gate": "double-gate",
            "gaa": "GAA",
            "gate-all-around": "GAA",
            "nanowire": "nanowire",
            "nanosheet": "nanosheet",
        }
        for key, canonical in allowed.items():
            if key in lower:
                return canonical
        return ""
    return value


def _same(left: Any, right: Any) -> bool:
    left_norm = _norm(left)
    return bool(left_norm) and left_norm == _norm(right)


def _norm(value: Any) -> str:
    return "".join(ch for ch in _clean(value).lower() if ch.isalnum())


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return _clean(value).lower() in {"1", "true", "yes", "y", "unresolved"}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _applied_row(observation: dict[str, Any], merged_field: str) -> dict[str, str]:
    return {
        "table": _clean(observation.get("table")),
        "field": _clean(observation.get("field")),
        "target": _clean(observation.get("target")),
        "merged_field": merged_field,
    }


def _skip_rows(observations: list[dict[str, Any]], reason: str) -> list[dict[str, str]]:
    return [_skip_row(observation, reason) for observation in observations]


def _skip_row(observation: dict[str, Any], reason: str) -> dict[str, str]:
    return {
        "table": _clean(observation.get("table")),
        "field": _clean(observation.get("field")),
        "target": _clean(observation.get("target")),
        "reason": reason,
    }


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())
