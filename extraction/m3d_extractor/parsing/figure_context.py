from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from m3d_extractor.parsing.document_segmenter import DocumentSegment, normalize_text


FIGURE_REF_RE = re.compile(
    r"\b(?P<label>Figs?\.?|Figures?)\s*(?P<body>S?\d+(?:\s*\([a-z]\)|[a-z])?(?:\s*(?:[,;/]|and|or|to|[-–])\s*S?\d*(?:\s*\([a-z]\)|[a-z])?)*)",
    re.IGNORECASE,
)
FIGURE_NUM_RE = re.compile(r"\bS?(?P<num>\d+)(?:\s*\([a-z]\)|[a-z])?\b", re.IGNORECASE)


@dataclass
class FigureContext:
    figure_id: str
    image_segment_ids: list[str] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    caption_segment_ids: list[str] = field(default_factory=list)
    caption_texts: list[str] = field(default_factory=list)
    cross_caption_segment_ids: list[str] = field(default_factory=list)
    cross_caption_texts: list[str] = field(default_factory=list)
    linked_paragraph_ids: list[str] = field(default_factory=list)
    linked_paragraph_texts: list[str] = field(default_factory=list)
    has_image: bool = False
    has_caption: bool = False
    has_linked_paragraph: bool = False
    needs_vision: bool = False
    vision_reason: list[str] = field(default_factory=list)

    def finalize(self) -> None:
        self.has_image = bool(self.image_paths)
        self.has_caption = bool(self.caption_texts)
        self.has_linked_paragraph = bool(self.linked_paragraph_texts)
        useful_caption = len(normalize_text(" ".join(self.caption_texts))) >= 40
        useful_context = len(normalize_text(" ".join(self.linked_paragraph_texts + self.cross_caption_texts))) >= 60
        reasons: list[str] = []
        if self.has_image and not useful_caption:
            reasons.append("missing_or_short_caption")
        if self.has_image and not useful_context:
            reasons.append("missing_or_short_linked_text")
        self.needs_vision = self.has_image and not (useful_caption or useful_context)
        self.vision_reason = reasons if self.needs_vision else []

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_figure_context_index(segments: list[DocumentSegment]) -> dict[str, Any]:
    contexts: dict[str, FigureContext] = {}

    def context_for(figure_id: str) -> FigureContext:
        normalized = _normalize_figure_id(figure_id)
        if normalized not in contexts:
            contexts[normalized] = FigureContext(figure_id=normalized)
        return contexts[normalized]

    for segment in segments:
        if segment.segment_type == "figure_image" and segment.figure_id:
            context = context_for(segment.figure_id)
            _append_unique(context.image_segment_ids, segment.segment_id)
            if segment.image_path:
                _append_unique(context.image_paths, segment.image_path)
        elif segment.segment_type == "figure_caption" and segment.figure_id:
            context = context_for(segment.figure_id)
            _append_unique(context.caption_segment_ids, segment.segment_id)
            _append_unique(context.caption_texts, segment.normalized_text or segment.text)
            own_figure_id = _normalize_figure_id(segment.figure_id)
            for figure_id in find_figure_references(segment.normalized_text or segment.text):
                if _normalize_figure_id(figure_id) == own_figure_id:
                    continue
                linked_context = context_for(figure_id)
                _append_unique(linked_context.cross_caption_segment_ids, segment.segment_id)
                _append_unique(linked_context.cross_caption_texts, segment.normalized_text or segment.text)
        elif segment.segment_type == "body_paragraph" and not segment.excluded_from_extraction:
            for figure_id in find_figure_references(segment.normalized_text or segment.text):
                context = context_for(figure_id)
                _append_unique(context.linked_paragraph_ids, segment.segment_id)
                _append_unique(context.linked_paragraph_texts, segment.normalized_text or segment.text)

    ordered_contexts = [contexts[key] for key in sorted(contexts, key=_figure_sort_key)]
    for context in ordered_contexts:
        context.finalize()
    figures = [context.to_dict() for context in ordered_contexts]
    summary = _summarize(figures)
    return {"summary": summary, "figures": figures}


def write_figure_context_index(segments: list[DocumentSegment], output_path: Path) -> dict[str, Any]:
    payload = build_figure_context_index(segments)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def find_figure_references(text: str) -> list[str]:
    normalized = normalize_text(text)
    figure_ids: list[str] = []
    for match in FIGURE_REF_RE.finditer(normalized):
        prefix = normalized[max(0, match.start() - 24) : match.start()].lower()
        if "supplement" in prefix:
            continue
        body = match.group("body")
        if body.upper().startswith("S"):
            continue
        for num_match in FIGURE_NUM_RE.finditer(body):
            if num_match.group(0).upper().startswith("S"):
                continue
            _append_unique(figure_ids, f"Fig. {int(num_match.group('num'))}")
    return figure_ids


def _summarize(figures: list[dict[str, Any]]) -> dict[str, Any]:
    with_image = sum(1 for figure in figures if figure["has_image"])
    with_caption = sum(1 for figure in figures if figure["has_caption"])
    with_cross_caption = sum(1 for figure in figures if figure["cross_caption_texts"])
    with_linked_paragraph = sum(1 for figure in figures if figure["has_linked_paragraph"])
    needs_vision = sum(1 for figure in figures if figure["needs_vision"])
    return {
        "total_figures": len(figures),
        "figures_with_image": with_image,
        "figures_with_caption": with_caption,
        "figures_with_cross_caption_context": with_cross_caption,
        "figures_with_linked_paragraph": with_linked_paragraph,
        "figures_needing_vision": needs_vision,
    }


def _normalize_figure_id(figure_id: str) -> str:
    match = re.search(r"\d+", figure_id)
    if not match:
        return figure_id.strip()
    return f"Fig. {int(match.group(0))}"


def _figure_sort_key(figure_id: str) -> tuple[int, str]:
    match = re.search(r"\d+", figure_id)
    if not match:
        return (9999, figure_id)
    return (int(match.group(0)), figure_id)


def _append_unique(items: list[str], value: str) -> None:
    if value and value not in items:
        items.append(value)
