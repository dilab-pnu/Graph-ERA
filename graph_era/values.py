"""Quantities are typed by data declarations, never by matching a number in prose."""

from decimal import Decimal, InvalidOperation
import re
from .graph import require as validate


class MissingField(ValueError):
    def __init__(self, row, field):
        self.details = dict(ref=row["ref"], field=field, available_fields=sorted(row["props"]))
        super().__init__("Field not recorded on this object")


class Incompatible(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Incompatible(message)

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def ungroup(text):
    # Remove only complete thousands groups, never arbitrary punctuation.
    return re.sub(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,])",
                  lambda m: m[0].replace(",", ""), text)


def decimal(x):
    try:
        n = Decimal(str(x))
    except InvalidOperation as exc:
        raise ValueError("Not a decimal") from exc
    require(n.is_finite() and abs(n.adjusted()) < 1000, "Invalid magnitude")
    return n


def definitions(g, row):
    result = {}
    for tag in row["types"] or [""]:
        for name, spec in g.dictionary.get("fields", {}).get(tag, {}).items():
            if name in result:
                require(result[name] == spec, "Ambiguous metadata")
            result[name] = spec
    return result


def quantity(g, row, field):
    props = row["props"]
    spec = definitions(g, row).get(field, {})
    require(spec.get("kind") == "number", "No numeric declaration for this field")
    if props.get(field) is None:
        raise MissingField(row, field)
    raw = props[field]
    if spec.get("singleton") and isinstance(raw, list):
        require(len(raw) == 1, "Ambiguous multivalued measurement")
        raw = raw[0]
    if spec.get("thousands") == "," and isinstance(raw, str):
        raw = ungroup(raw)
    unit = spec.get("unit", "")
    if "unit_field" in spec:
        unit = props[spec["unit_field"]]
    if spec.get("inline"):
        m = re.fullmatch(r"\s*(" + NUMBER + r")\s*([^\d\s.+-].*)?", str(raw))
        require(m is not None, "Interval or ambiguous number")
        raw, u = m.groups()
        require(u and u in g.dictionary.get("units", {}), "Unrecognized inline unit")
        unit = u
    require(isinstance(unit, str), "Invalid unit")
    metric = (
        props[spec["metric_field"]]
        if "metric_field" in spec
        else spec.get("metric", [row["types"], field])
    )
    qualifier = props[spec["qualifier_field"]] if "qualifier_field" in spec else "="
    require(qualifier in ("=", "==") and metric is not None, "Not an exact quantity")
    context = {f: props.get(f) for f in spec.get("conditions", [])}
    return dict(
        value=str(decimal(raw)),
        metric=metric,
        unit=unit,
        conditions=context,
        whole=spec.get("whole"),
        owner=row["ref"],
        field=field,
        raw=props[field],
    )


def convert(g, v, source, target):
    if source == target:
        return v
    units = g.dictionary.get("units", {})
    require(source in units and target in units, "Undeclared conversion")
    a, b = units[source], units[target]
    require(a["dimension"] == b["dimension"], "Dimension mismatch")
    s, t = decimal(a["scale"]), decimal(b["scale"])
    require(s > 0 and t > 0, "Invalid scale")
    return (v * s + decimal(a.get("offset", 0)) - decimal(b.get("offset", 0))) / t


def compare(a, op, b):
    if op == "eq":
        return type(a) == type(b) and a == b
    if op == "contains":
        return isinstance(a, (list, str)) and b in a
    validate(op in ("lt", "le", "gt", "ge"), "Unknown predicate")
    return {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[op]


def arithmetic(g, op, a, b=None, *, unit="", basis="reported"):
    x = decimal(a["value"])
    if op == "convert":
        result = dict(a, value=str(convert(g, x, a["unit"], unit)), unit=unit)
        if a.get("whole") is not None:
            result["whole"] = str(convert(g, decimal(a["whole"]), a["unit"], unit))
        return result
    if op == "complement":
        require(a.get("whole") is not None, "No declared whole")
        whole = decimal(a["whole"])
        require(whole > 0 and 0 <= x <= whole, "Invalid share")
        return dict(
            value=str(whole - x),
            metric=["complement", a["metric"]],
            unit=a["unit"],
            conditions=a["conditions"],
        )
    require(b is not None and a["metric"] == b["metric"], "Different metrics")
    if basis == "matched":
        c = a["conditions"]
        require(
            c and c == b["conditions"] and all(v not in (None, "") for v in c.values()),
            "Matching conditions not established",
        )
    y = convert(g, decimal(b["value"]), b["unit"], a["unit"])
    u = a["unit"]
    if op in ("ratio", "percent_change"):
        require(x != 0, "Zero baseline")
        require(
            not decimal(g.dictionary.get("units", {}).get(u, {}).get("offset", 0)),
            "Convert offset units to an absolute scale first",
        )
        value = y / x if op == "ratio" else (y - x) / abs(x) * 100
        u = "1" if op == "ratio" else "%"
    elif op == "difference":
        value = y - x
    elif op == "compare":
        value = "higher" if y > x else "lower" if y < x else "equal"
    else:
        raise ValueError("Unsupported arithmetic")
    return dict(
        value=str(value),
        unit=u,
        basis=basis,
        metric=[op, a["metric"]],
        conditions=a["conditions"] if basis == "matched" else {},
    )


def margin(g, question, q, criterion, unit):
    value = ungroup(criterion)
    require(re.fullmatch(NUMBER, value), "Expected a numeric user threshold")
    span = (
        r"(?<![\w.+-])"
        + re.escape(criterion)
        + (r"\s*" + re.escape(unit) if unit else "")
        + r"(?![\w/]|[.]\d)"
    )
    match = re.search(span, question)
    require(match is not None, "No such threshold with this unit in the request")
    canonical = g.dictionary.get("unit_aliases", {}).get(unit, unit)
    delta = decimal(q["value"]) - convert(g, decimal(value), canonical, q["unit"])
    return dict(
        value=str(delta),
        metric=["margin", q["metric"]],
        unit=q["unit"],
        conditions=q["conditions"],
        criterion=dict(text=match[0], span=match.span(), source="request"),
    )
