from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class DocumentSegment:
    segment_id: str
    paper_id: str
    segment_type: str
    text: str
    normalized_text: str
    page: int | None = None
    section: str | None = None
    figure_id: str | None = None
    table_id: str | None = None
    image_path: str | None = None
    bbox: list[float] | None = None
    line_start: int | None = None
    line_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    source: str = "markdown"
    excluded_from_extraction: bool = False
    exclusion_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BACK_MATTER_HEADINGS = (
    "supporting information",
    "acknowledgement",
    "acknowledgements",
    "conflict of interest",
    "data availability",
    "author contributions",
    "received:",
    "revised:",
    "published online:",
    "references",
)

NOISE_PATTERNS = [
    re.compile(r"Downloadedfromhttps?://", re.IGNORECASE),
    re.compile(r"WileyOnlineLibrary", re.IGNORECASE),
    re.compile(r"TermsandConditions", re.IGNORECASE),
    re.compile(r"CreativeCommonsLicense", re.IGNORECASE),
    re.compile(r"^www\.", re.IGNORECASE),
]

IMAGE_RE = re.compile(r"^!\[(?P<alt>[^\]]+)\]\((?P<path>[^)]+)\)\s*$")
FIGURE_RE = re.compile(r"^(?:Figure|Fig\.?)\s*(?P<num>\d+)\s*(?:[\.:|]|\s+(?=\([a-z]\)))\s*(?P<body>.+)$", re.IGNORECASE)
INLINE_FIGURE_RE = re.compile(
    r"(?:^|[|]\s*|<br>\s*)(?:Figure|Fig\.?)\s*(?P<num>\d+)\s*(?:[\.:|]|\s+(?=\([a-z]\)))\s*(?P<body>.+?)(?=(?:<br>\s*)?(?:Figure|Fig\.?)\s*\d+\s*(?:[\.:|]|\s+\([a-z]\))|$)",
    re.IGNORECASE,
)
TABLE_RE = re.compile(r"^Table\s+(?P<num>S?\d+|[IVX]+)[\.:]\s*(?P<body>.+)$", re.IGNORECASE)
REFERENCE_RE = re.compile(r"^\s*-\s*\[\d+\]\s+")
NUMBERED_HEADING_RE = re.compile(r"^\s*-?\s*(?P<num>\d+(?:\.\d+)*\.?)\s+(?P<rest>.+)$")


def segment_document(
    paper_id: str,
    markdown_path: Path,
    parser_json_path: Path | None = None,
    image_dir: Path | None = None,
) -> list[DocumentSegment]:
    text = markdown_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    parser_data = _read_parser_json(parser_json_path)
    layout_captions = _layout_captions(parser_data)
    layout_headings = _layout_headings(parser_data)

    segments: list[DocumentSegment] = []
    counters: dict[str, int] = {}
    image_markers = _image_markers(lines, image_dir)
    caption_ranges, captions = _figure_captions_from_markdown(paper_id, lines, image_markers, layout_captions, counters)
    table_ranges, tables = _tables_from_markdown(paper_id, lines, counters)
    consumed_lines = set()
    for start, end in caption_ranges + table_ranges:
        consumed_lines.update(range(start, end + 1))

    title = _title_from_markdown(lines) or _title_from_parser(parser_data)
    if title:
        segments.append(
            _segment(
                counters,
                paper_id,
                "paper_metadata",
                title,
                section="metadata",
                source="markdown",
            )
        )

    for image in image_markers:
        segments.append(
            _segment(
                counters,
                paper_id,
                "figure_image",
                Path(image["path"]).name,
                figure_id=image["figure_id"],
                image_path=image["resolved_path"],
                line_start=image["line"],
                line_end=image["line"],
                source="markdown",
            )
        )
        consumed_lines.add(image["line"])

    segments.extend(captions)
    segments.extend(tables)

    current_section: str | None = None
    back_matter = False
    seen_main_section = False
    paragraph_buffer: list[tuple[int, str]] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_buffer
        if not paragraph_buffer:
            return
        start = paragraph_buffer[0][0]
        end = paragraph_buffer[-1][0]
        para_text = " ".join(line for _, line in paragraph_buffer).strip()
        paragraph_buffer = []
        if not para_text:
            return
        normalized = normalize_text(para_text)
        if len(normalized) < 45:
            return
        excluded, reason = _exclusion_reason(normalized, back_matter)
        segments.append(
            _segment(
                counters,
                paper_id,
                "body_paragraph",
                para_text,
                section=current_section,
                line_start=start,
                line_end=end,
                source="markdown",
                excluded_from_extraction=excluded,
                exclusion_reason=reason,
            )
        )

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if line_no in consumed_lines:
            continue
        if not line:
            flush_paragraph()
            continue
        if _is_noise_line(line):
            flush_paragraph()
            segments.append(
                _segment(
                    counters,
                    paper_id,
                    "noise",
                    line,
                    section=current_section,
                    line_start=line_no,
                    line_end=line_no,
                    source="markdown",
                    excluded_from_extraction=True,
                    exclusion_reason="parser_or_publisher_noise",
                )
            )
            continue
        heading, body = _split_heading_line(line, layout_headings)
        if heading:
            flush_paragraph()
            heading_norm = normalize_text(heading)
            is_main_section = _is_main_section_heading(heading_norm)
            if not seen_main_section and not is_main_section:
                segments.append(
                    _segment(
                        counters,
                        paper_id,
                        "front_matter",
                        heading_norm,
                        line_start=line_no,
                        line_end=line_no,
                        source="markdown",
                        excluded_from_extraction=True,
                        exclusion_reason="front_matter",
                    )
                )
                if body:
                    paragraph_buffer.append((line_no, body))
                continue
            if is_main_section:
                seen_main_section = True
            current_section = heading_norm
            if _starts_back_matter(heading_norm):
                back_matter = True
            segments.append(
                _segment(
                    counters,
                    paper_id,
                    "section_heading",
                    heading_norm,
                    section=heading_norm,
                    line_start=line_no,
                    line_end=line_no,
                    source="markdown",
                    excluded_from_extraction=back_matter,
                    exclusion_reason="back_matter" if back_matter else None,
                )
            )
            if body:
                paragraph_buffer.append((line_no, body))
            continue
        if REFERENCE_RE.match(line):
            flush_paragraph()
            back_matter = True
            segments.append(
                _segment(
                    counters,
                    paper_id,
                    "reference",
                    line,
                    section=current_section,
                    line_start=line_no,
                    line_end=line_no,
                    source="markdown",
                    excluded_from_extraction=True,
                    exclusion_reason="reference",
                )
            )
            continue
        paragraph_buffer.append((line_no, line))
    flush_paragraph()

    return sorted(segments, key=lambda item: (item.line_start or 0, item.segment_id))


def write_segments(segments: list[DocumentSegment], output_path: Path) -> None:
    payload = {
        "summary": summarize_segments(segments),
        "segments": [segment.to_dict() for segment in segments],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def summarize_segments(segments: list[DocumentSegment]) -> dict[str, Any]:
    by_type: dict[str, int] = {}
    excluded = 0
    for segment in segments:
        by_type[segment.segment_type] = by_type.get(segment.segment_type, 0) + 1
        if segment.excluded_from_extraction:
            excluded += 1
    return {
        "total_segments": len(segments),
        "included_segments": len(segments) - excluded,
        "excluded_segments": excluded,
        "by_segment_type": dict(sorted(by_type.items())),
    }


def segment_document_to_file(
    paper_id: str,
    markdown_path: Path,
    output_path: Path,
    parser_json_path: Path | None = None,
    image_dir: Path | None = None,
) -> list[DocumentSegment]:
    segments = segment_document(
        paper_id=paper_id,
        markdown_path=markdown_path,
        parser_json_path=parser_json_path,
        image_dir=image_dir,
    )
    write_segments(segments, output_path)
    return segments


def normalize_text(text: str) -> str:
    replacements = {
        "\u00ad": "",
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "關": "µ",
        "詮괻": "fl",
        "詮": "ff",
        "詮걄": "fi",
        "詮걆": "fi",
        "詮갷": "fi",
        "詮갻": "fi",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip()


def _segment(
    counters: dict[str, int],
    paper_id: str,
    segment_type: str,
    text: str,
    **kwargs: Any,
) -> DocumentSegment:
    counters[segment_type] = counters.get(segment_type, 0) + 1
    normalized = normalize_text(text)
    return DocumentSegment(
        segment_id=f"{paper_id}:{segment_type}:{counters[segment_type]:04d}",
        paper_id=paper_id,
        segment_type=segment_type,
        text=text,
        normalized_text=normalized,
        **kwargs,
    )


def _read_parser_json(parser_json_path: Path | None) -> dict[str, Any]:
    if not parser_json_path or not parser_json_path.exists():
        return {}
    return json.loads(parser_json_path.read_text(encoding="utf-8", errors="replace"))


def _layout_captions(parser_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    captions: dict[str, dict[str, Any]] = {}
    for kid in parser_data.get("kids", []):
        if kid.get("type") != "caption":
            continue
        content = normalize_text(kid.get("content") or "")
        match = FIGURE_RE.match(content)
        if not match:
            continue
        captions[match.group("num")] = kid
    return captions


def _layout_headings(parser_data: dict[str, Any]) -> set[str]:
    headings: set[str] = set()
    for kid in parser_data.get("kids", []):
        if kid.get("type") == "heading":
            content = normalize_text(kid.get("content") or "")
            if content:
                headings.add(content)
    return headings


def _title_from_parser(parser_data: dict[str, Any]) -> str | None:
    title = normalize_text(parser_data.get("title") or "")
    return title or None


def _title_from_markdown(lines: list[str]) -> str | None:
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and len(stripped) > 4:
            return stripped.lstrip("#").strip()
    return None


def _image_markers(lines: list[str], image_dir: Path | None) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for line_no, line in enumerate(lines, start=1):
        match = IMAGE_RE.match(line.strip())
        if not match:
            continue
        figure_match = re.search(r"Fig\s*[_\-\s]*(\d+)", match.group("alt") + " " + match.group("path"), flags=re.IGNORECASE)
        figure_id = f"Fig. {figure_match.group(1)}" if figure_match else None
        raw_path = match.group("path")
        resolved_path = str((image_dir / Path(raw_path).name).resolve()) if image_dir else raw_path
        seen_paths.add(Path(raw_path).name)
        markers.append({"line": line_no, "path": raw_path, "resolved_path": resolved_path, "figure_id": figure_id})
    if image_dir and image_dir.exists():
        for path in sorted(image_dir.glob("*.png")):
            if path.name in seen_paths:
                continue
            figure_match = re.search(r"Fig[_\-\s]*(\d+)", path.stem, flags=re.IGNORECASE)
            figure_id = f"Fig. {figure_match.group(1)}" if figure_match else None
            markers.append({"line": None, "path": path.name, "resolved_path": str(path.resolve()), "figure_id": figure_id})
    return markers


def _figure_captions_from_markdown(
    paper_id: str,
    lines: list[str],
    image_markers: list[dict[str, Any]],
    layout_captions: dict[str, dict[str, Any]],
    counters: dict[str, int],
) -> tuple[list[tuple[int, int]], list[DocumentSegment]]:
    candidates: list[dict[str, Any]] = []
    image_lines_by_figure = {
        marker["figure_id"].replace("Fig. ", ""): marker["line"]
        for marker in image_markers
        if marker.get("figure_id") and marker.get("line")
    }
    for line_no, line in enumerate(lines, start=1):
        for raw_caption, figure_num, table_like in _caption_candidates_from_line(line.strip()):
            caption_lines = [raw_caption]
            end_line = line_no
            if not table_like:
                for next_line_no in range(line_no + 1, min(line_no + 4, len(lines)) + 1):
                    next_line = lines[next_line_no - 1].strip()
                    if not next_line:
                        continue
                    if _should_extend_caption(caption_lines[-1], next_line):
                        caption_lines.append(next_line)
                        end_line = next_line_no
                        continue
                    break
            text = normalize_text(" ".join(caption_lines))
            marker_line = image_lines_by_figure.get(figure_num)
            near_image_marker = marker_line is not None and abs(line_no - marker_line) <= 2
            from_layout = figure_num in layout_captions and normalize_text(layout_captions[figure_num].get("content") or "") == normalize_text(raw_caption)
            score = _caption_score(text, near_image_marker, from_layout, table_like)
            candidates.append(
                {
                    "figure_num": figure_num,
                    "text": text,
                    "line_start": line_no,
                    "line_end": end_line,
                    "score": score,
                    "near_image_marker": near_image_marker,
                    "from_layout": from_layout,
                }
            )
    best_by_figure: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if candidate["score"] < 2:
            continue
        existing = best_by_figure.get(candidate["figure_num"])
        if existing is None or (candidate["score"], -candidate["line_start"]) > (existing["score"], -existing["line_start"]):
            best_by_figure[candidate["figure_num"]] = candidate

    marker_by_figure = {marker["figure_id"]: marker for marker in image_markers if marker.get("figure_id")}
    segments: list[DocumentSegment] = []
    ranges: list[tuple[int, int]] = []
    for figure_num in sorted(best_by_figure, key=lambda item: int(item)):
        candidate = best_by_figure[figure_num]
        figure_id = f"Fig. {figure_num}"
        marker = marker_by_figure.get(figure_id)
        segments.append(
            _segment(
                counters,
                paper_id,
                "figure_caption",
                candidate["text"],
                figure_id=figure_id,
                image_path=marker.get("resolved_path") if marker else None,
                line_start=candidate["line_start"],
                line_end=candidate["line_end"],
                source="layout_json" if candidate["from_layout"] else "markdown",
            )
        )
        ranges.append((candidate["line_start"], candidate["line_end"]))
    return ranges, segments


def _tables_from_markdown(
    paper_id: str,
    lines: list[str],
    counters: dict[str, int],
) -> tuple[list[tuple[int, int]], list[DocumentSegment]]:
    ranges: list[tuple[int, int]] = []
    segments: list[DocumentSegment] = []
    for line_no, line in enumerate(lines, start=1):
        match = TABLE_RE.match(line.strip())
        if not match:
            continue
        table_id = f"Table {match.group('num')}"
        text = normalize_text(line.strip())
        segments.append(
            _segment(
                counters,
                paper_id,
                "table",
                text,
                table_id=table_id,
                line_start=line_no,
                line_end=line_no,
                source="markdown",
            )
        )
        ranges.append((line_no, line_no))
    return ranges, segments


def _caption_candidates_from_line(line: str) -> list[tuple[str, str, bool]]:
    stripped = line.strip()
    if not stripped:
        return []
    table_like = stripped.startswith("|") or "<br" in stripped.lower()
    cleaned = stripped.strip().strip("|").strip()
    candidates: list[tuple[str, str, bool]] = []
    for fragment in re.split(r"<br\s*/?>+", cleaned, flags=re.IGNORECASE):
        fragment = fragment.strip().strip("|").strip()
        if not fragment:
            continue
        match = FIGURE_RE.match(fragment)
        if match:
            candidates.append((fragment, match.group("num"), table_like))
    if candidates:
        return candidates
    for match in INLINE_FIGURE_RE.finditer(cleaned):
        fragment = normalize_text(match.group(0).strip().strip("|").strip())
        if fragment:
            candidates.append((fragment, match.group("num"), True))
    return candidates


def _caption_score(text: str, near_image_marker: bool, from_layout: bool, table_like: bool) -> int:
    score = 0
    if from_layout:
        score += 4
    if near_image_marker:
        score += 2
    if table_like:
        score += 2
    if len(re.findall(r"\b[a-z]\)", text)) >= 2:
        score += 3
    if re.search(r"\b(schematic|characteristics|demonstration|design|architecture|diagram|photograph|image|output waveforms?)\b", text, flags=re.IGNORECASE):
        score += 1
    if re.search(r"(?:Figure|Fig\.?)\s*\d+[a-z]", text):
        score -= 2
    if re.match(r"(?:Figure|Fig\.?)\s*\d+[\.:]\s+The\s+\w+", text, flags=re.IGNORECASE) and len(re.findall(r"\b[a-z]\)", text)) < 2:
        score -= 2
    return score


def _should_extend_caption(previous_line: str, next_line: str) -> bool:
    if IMAGE_RE.match(next_line) or FIGURE_RE.match(next_line) or TABLE_RE.match(next_line):
        return False
    if _is_noise_line(next_line):
        return False
    if previous_line.rstrip().endswith((".", "!", "?", ";", ":")):
        return False
    if re.match(r"^[a-z(]", next_line):
        return True
    return False


def _split_heading_line(line: str, layout_headings: set[str]) -> tuple[str | None, str | None]:
    stripped = line.strip().lstrip("#").strip()
    if stripped in layout_headings and len(stripped) > 8:
        return stripped, None
    if stripped.startswith("- "):
        stripped = stripped[2:].strip()
    lowered = stripped.lower()
    if lowered in BACK_MATTER_HEADINGS:
        return stripped, None
    if re.match(r"^(abstract|introduction|conclusions?|experimental(?: section)?|methods?|materials and methods|references|supporting information)$", stripped, flags=re.IGNORECASE):
        return stripped, None
    match = NUMBERED_HEADING_RE.match(stripped)
    if not match:
        return None, None
    rest = match.group("rest").strip()
    if len(rest) < 4:
        return None, None
    if _looks_like_measurement_prefixed_sentence(match.group("num"), rest):
        return None, None
    if len(stripped) > 220 and not re.match(r"^\d+(?:\.\d+)*\.\s+", stripped):
        return None, None
    split = _split_numbered_heading_body(match.group("num"), rest)
    return split


def _looks_like_measurement_prefixed_sentence(number: str, rest: str) -> bool:
    if "." not in number:
        return False
    return bool(
        re.match(
            r"^(?:hz|khz|mhz|ghz|v|mv|ma|ua|µa|μa|a|ns|ps|ms|s|ppm|dbm|db|nm|µm|μm|um|mm|cm|%)\b",
            rest.strip(),
            flags=re.IGNORECASE,
        )
    )


def _split_numbered_heading_body(number: str, rest: str) -> tuple[str, str | None]:
    body_starters = (" The ", " This ", " These ", " We ", " Here ", " In this ", " Before ", " A ", " An ")
    split_at: int | None = None
    for starter in body_starters:
        pos = rest.find(starter)
        if pos >= 20:
            split_at = pos
            break
    if split_at is None:
        return f"{number} {rest}".strip(), None
    heading = f"{number} {rest[:split_at].strip()}".strip()
    body = rest[split_at:].strip()
    return heading, body or None


def _starts_back_matter(text: str) -> bool:
    lowered = text.lower().strip()
    return any(lowered.startswith(item) for item in BACK_MATTER_HEADINGS)


def _is_main_section_heading(text: str) -> bool:
    stripped = text.strip()
    lowered = stripped.lower()
    if re.match(r"^\d+(?:\.\d+)*\.?\s+", stripped):
        return True
    if _starts_back_matter(stripped):
        return True
    return bool(
        re.match(
            r"^(abstract|introduction|results?|discussion|results and discussion|conclusions?|experimental(?: section)?|methods?|materials and methods)$",
            lowered,
            flags=re.IGNORECASE,
        )
    )


def _is_noise_line(line: str) -> bool:
    normalized = normalize_text(line)
    if not normalized:
        return True
    return any(pattern.search(normalized) for pattern in NOISE_PATTERNS)


def _exclusion_reason(normalized: str, back_matter: bool) -> tuple[bool, str | None]:
    if back_matter:
        return True, "back_matter"
    if _is_noise_line(normalized):
        return True, "parser_or_publisher_noise"
    return False, None
