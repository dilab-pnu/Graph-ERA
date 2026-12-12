from __future__ import annotations

import re
from typing import Any


_FIGURE_NEEDED_RE = re.compile(
    r"^FIGURE_NEEDED:"
    r"(?P<table>[^:]*):"
    r"(?P<field>[^:]*):"
    r"(?P<target>[^:]*):"
    r"(?P<figure_id>[^:]*):"
    r"\s*(?P<reason>.*)$",
    re.IGNORECASE,
)

_FIGURE_NEEDED_NO_REASON_RE = re.compile(
    r"^FIGURE_NEEDED:"
    r"(?P<table>[^:]*):"
    r"(?P<field>[^:]*):"
    r"(?P<target>[^:]*):"
    r"(?P<figure_id>[^:]*)$",
    re.IGNORECASE,
)

_FIGURE_NEEDED_PIPE_RE = re.compile(
    r"^FIGURE_NEEDED:\s*"
    r"(?P<table>[^|]*)\|"
    r"(?P<field>[^|]*)\|"
    r"(?P<target>[^|]*)\|"
    r"(?P<figure_id>[^|]*)\|"
    r"\s*(?P<reason>.*)$",
    re.IGNORECASE,
)


def image_requests_from_missing_questions(
    missing_questions: list[str],
    *,
    agent: str,
) -> list[dict[str, str]]:
    requests: list[dict[str, str]] = []
    for question in missing_questions:
        text = " ".join(str(question).strip().split())
        if not text.upper().startswith("FIGURE_NEEDED:"):
            continue
        match = _FIGURE_NEEDED_RE.match(text)
        if not match:
            match = _FIGURE_NEEDED_NO_REASON_RE.match(text)
        if not match:
            match = _FIGURE_NEEDED_PIPE_RE.match(text)
        if match:
            item = {key: (value or "").strip() for key, value in match.groupdict().items()}
            item.setdefault("reason", "")
            if not item["reason"]:
                item["reason"] = _default_vision_question(item)
            item["agent"] = agent
            item["source_tag"] = text
            requests.append(item)
            continue
        fallback = {
            "agent": agent,
            "table": "",
            "field": "",
            "target": "",
            "figure_id": "",
            "reason": text[len("FIGURE_NEEDED:") :].strip(),
            "source_tag": text,
        }
        if not fallback["reason"]:
            fallback["reason"] = _default_vision_question(fallback)
        requests.append(fallback)
    return requests


def add_image_request_summary(data: dict[str, Any], *, agent: str) -> dict[str, Any]:
    missing = data.get("missing_questions", [])
    if not isinstance(missing, list):
        missing = []
    image_requests = image_requests_from_missing_questions(missing, agent=agent)
    data["needs_images"] = bool(image_requests)
    data["image_requests"] = image_requests
    return data


def _default_vision_question(item: dict[str, str]) -> str:
    table = item.get("table", "").strip() or "requested table"
    field = item.get("field", "").strip() or "requested field"
    target = item.get("target", "").strip() or "requested target"
    figure_id = item.get("figure_id", "").strip() or "the referenced figure"
    return f"In {figure_id}, what is the {field} for {target} in {table}?"
