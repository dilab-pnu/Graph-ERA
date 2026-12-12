from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


ADMIN_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(supporting information|acknowledg(e)?ments?|conflict of interest|data availability(?: statement)?|references)\b.*$",
    re.IGNORECASE,
)
SECTION_HEADING_RE = re.compile(r"^\s*-?\s*\d+(?:\.\d+)?\.?\s+[A-Z]")
DOI_RE = re.compile(r"https?://doi\.org/[^\s\])]+|10\.\d{4,9}/[^\s\])]+", re.IGNORECASE)


@dataclass
class MarkdownCleanReport:
    source_path: str
    output_path: str
    raw_chars: int
    cleaned_chars: int
    removed_lines: int
    removed_admin_tail: bool
    retained_doi_lines: int
    retained_year_lines: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def clean_markdown_text(text: str) -> tuple[str, dict[str, int | bool]]:
    """Remove publication boilerplate while preserving paper order and scientific evidence."""
    lines = text.splitlines()
    cleaned: list[str] = []
    document_metadata_lines = _document_metadata_lines(text)
    removed_lines = 0
    retained_doi_lines = 0
    retained_year_lines = 0
    removed_admin_tail = False
    before_first_section = True
    skip_tail = False

    for line in lines:
        stripped = line.strip()
        compact = re.sub(r"\s+", "", stripped).lower()

        if skip_tail:
            removed_lines += 1
            continue

        if SECTION_HEADING_RE.match(stripped):
            before_first_section = False

        if _is_admin_tail_heading(stripped):
            skip_tail = True
            removed_admin_tail = True
            removed_lines += 1
            continue

        if _is_orcid_metadata_line(stripped):
            doi_line = _doi_line(stripped)
            if doi_line:
                cleaned.append(doi_line)
                retained_doi_lines += 1
            removed_lines += 1
            continue

        if _is_boilerplate_line(stripped, compact):
            metadata_lines = _metadata_lines_from_boilerplate(stripped)
            for metadata_line in metadata_lines:
                if not _append_metadata_once(cleaned, metadata_line):
                    continue
                if metadata_line.startswith("DOI:"):
                    retained_doi_lines += 1
                elif metadata_line.startswith("Publication year:"):
                    retained_year_lines += 1
            removed_lines += 1
            continue

        if _is_affiliation_or_author_line(stripped):
            title_fragment = _front_matter_title_fragment(stripped) if before_first_section else ""
            if title_fragment:
                _append_cleaned_once(cleaned, title_fragment)
            doi_line = _doi_line(stripped)
            if doi_line:
                cleaned.append(doi_line)
                retained_doi_lines += 1
            removed_lines += 1
            continue

        if before_first_section and _is_front_matter_author_or_affiliation(stripped):
            title_fragment = _front_matter_title_fragment(stripped)
            if title_fragment:
                _append_cleaned_once(cleaned, title_fragment)
            doi_line = _doi_line(stripped)
            if doi_line:
                cleaned.append(doi_line)
                retained_doi_lines += 1
            removed_lines += 1
            continue

        normalized = _normalize_ocr_artifacts(line).rstrip()
        if normalized:
            cleaned.append(normalized)
        else:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")

    cleaned = _squash_blank_lines(cleaned)
    inserted_metadata_lines = _insert_document_metadata_lines(cleaned, document_metadata_lines)
    for metadata_line in inserted_metadata_lines:
        if metadata_line.startswith("DOI:"):
            retained_doi_lines += 1
        elif metadata_line.startswith("Publication year:"):
            retained_year_lines += 1

    cleaned_text = "\n".join(_squash_blank_lines(cleaned)).strip() + "\n"
    return cleaned_text, {
        "removed_lines": removed_lines,
        "removed_admin_tail": removed_admin_tail,
        "retained_doi_lines": retained_doi_lines,
        "retained_year_lines": retained_year_lines,
    }


def clean_markdown_file(source_path: Path, output_path: Path, *, report_path: Path | None = None) -> MarkdownCleanReport:
    source_text = source_path.read_text(encoding="utf-8", errors="replace")
    cleaned_text, stats = clean_markdown_text(source_text)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(cleaned_text, encoding="utf-8")
    report = MarkdownCleanReport(
        source_path=str(source_path),
        output_path=str(output_path),
        raw_chars=len(source_text),
        cleaned_chars=len(cleaned_text),
        removed_lines=int(stats["removed_lines"]),
        removed_admin_tail=bool(stats["removed_admin_tail"]),
        retained_doi_lines=int(stats["retained_doi_lines"]),
        retained_year_lines=int(stats["retained_year_lines"]),
    )
    if report_path:
        report_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _is_admin_tail_heading(stripped: str) -> bool:
    return bool(ADMIN_HEADING_RE.match(stripped))


def _is_boilerplate_line(stripped: str, compact_lower: str) -> bool:
    if not stripped:
        return False
    lower = stripped.lower()
    if stripped in {"### RESEARCH ARTICLE", "RESEARCH ARTICLE"}:
        return True
    if re.match(r"^\d{1,4}-\d+\s*/\s+.+\b(invited paper|regular paper|poster paper|oral paper)\b", lower):
        return True
    if re.match(r"^sid\s+\d{4}\s+digest\b", lower):
        return True
    if lower in {"www.afm-journal.de", "www.advancedsciencenews.com"}:
        return True
    if "downloadedfrom" in compact_lower and ("wileyonlinelibrary" in compact_lower or "termsandconditions" in compact_lower):
        return True
    if "downloaded from" in lower and "wiley online library" in lower:
        return True
    if "terms-and-conditions" in lower and "wiley" in lower:
        return True
    if "supporting information is available" in lower:
        return True
    if re.match(r"^\d{6,},\d{4},\d+,downloadedfrom", compact_lower):
        return True
    if re.match(r"^received:\s+.*revised:\s+.*published online:", lower):
        return True
    if lower.startswith("received:") and ("accepted:" in lower or "revised:" in lower or "published" in lower):
        return True
    if "equal contribution" in lower and ("email" in lower or "e-mail" in lower):
        return True
    return False


def _is_orcid_metadata_line(stripped: str) -> bool:
    lower = stripped.lower()
    return "orcid" in lower and ("author" in lower or "doi.org" in lower)


def _is_affiliation_or_author_line(stripped: str) -> bool:
    if not stripped:
        return False
    lower = stripped.lower()
    if DOI_RE.search(stripped):
        return False
    affiliation_terms = [
        "department of",
        "school of",
        "university",
        "graduate school",
        "research fund",
        "national natural science foundation",
        "e-mail:",
        "email:",
    ]
    if any(term in lower for term in affiliation_terms):
        return True
    if stripped.startswith("## ") and "," in stripped and not SECTION_HEADING_RE.match(stripped.lstrip("# ")):
        return True
    return False


def _is_front_matter_author_or_affiliation(stripped: str) -> bool:
    if not stripped:
        return False
    lower = stripped.lower()
    if stripped.startswith("## ") and "," in stripped:
        return True
    front_matter_terms = [
        "department of",
        "school of",
        "university",
        "institute",
        "e-mail:",
        "email:",
        "orcid",
        "correspondence",
        "contributed equally",
    ]
    return any(term in lower for term in front_matter_terms)


def _front_matter_title_fragment(stripped: str) -> str:
    """Recover title text when PDF extraction joins title, authors, and affiliations."""
    if not stripped or len(stripped) < 40:
        return ""
    lower = stripped.lower()
    if not any(term in lower for term in ("university", "department", "division", "school", "institute")):
        return ""
    for match in re.finditer(r"\s{2,}", stripped):
        candidate = stripped[: match.start()].strip(" #")
        tail = stripped[match.end() :].strip()
        if _looks_like_title(candidate) and _looks_like_author_affiliation_tail(tail):
            return candidate
    return ""


def _looks_like_title(candidate: str) -> bool:
    if not candidate:
        return False
    lower = candidate.lower()
    if lower.startswith(("abstract", "author keywords", "keywords", "figure", "fig.", "table")):
        return False
    if "@" in candidate or "doi.org" in lower:
        return False
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", candidate)
    return len(words) >= 5 and len(candidate) >= 35


def _looks_like_author_affiliation_tail(tail: str) -> bool:
    lower = tail.lower()
    if any(term in lower for term in ("university", "department", "division", "school", "institute")):
        return True
    return bool(re.search(r"\b[A-Z][A-Za-z.\-']+\s+[A-Z][A-Za-z.\-']+\d?\s*,", tail))


def _append_cleaned_once(cleaned: list[str], value: str) -> None:
    if value and (not cleaned or cleaned[-1] != value):
        cleaned.append(value)


def _append_metadata_once(cleaned: list[str], value: str) -> bool:
    if not value or value in cleaned:
        return False
    cleaned.append(value)
    return True


def _doi_line(text: str) -> str:
    match = DOI_RE.search(text)
    if not match:
        return ""
    doi = match.group(0).rstrip(".")
    if doi.lower().startswith("http"):
        return f"DOI: {doi}"
    return f"DOI: https://doi.org/{doi}"


def _metadata_lines_from_boilerplate(text: str) -> list[str]:
    lines: list[str] = []
    doi_line = _doi_line(text)
    if doi_line:
        lines.append(doi_line)
    return lines


def _document_metadata_lines(text: str) -> list[str]:
    lines: list[str] = []
    year_line = _publication_year_line(_front_matter_text(text))
    if year_line:
        lines.append(year_line)
    return lines


def _front_matter_text(text: str, max_chars: int = 12000) -> str:
    candidates = [len(text), max_chars]
    for pattern in (
        r"(?im)^\s*(?:#{1,6}\s*)?references\b",
        r"(?im)^\s*(?:#{1,6}\s*)?acknowledg(?:e)?ments?\b",
        r"(?im)^\s*(?:#{1,6}\s*)?supporting information\b",
    ):
        match = re.search(pattern, text)
        if match:
            candidates.append(match.start())
    return text[: max(0, min(candidates))]


def _publication_year_line(text: str) -> str:
    patterns = [
        r"\bSID\s+(20[0-3]\d)\s+DIGEST\b",
        r"\bCite\s+This\s*:\s*[^\n]{0,160}\b(20[0-3]\d)\b",
        r"\b(?:Nano\s+Lett\.|Small|Nature|Science|Adv\.|Advanced|ACS|IEEE|Materials\s+Science\s+in\s+Semiconductor\s+Processing)[^\n]{0,160}\b(20[0-3]\d)\b",
        r"\b(?:Symposium|Conference|IEDM|VLSI)[^\n]{0,160}\b(20[0-3]\d)\b",
        r"\bPublished\s+online\s*:\s*[^\n]{0,160}\b(20[0-3]\d)\b",
        r"\bPublished\s*:\s*[^\n]{0,160}\b(20[0-3]\d)\b",
        r"\bPublication\s+date\s*:\s*[^\n]{0,160}\b(20[0-3]\d)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return f"Publication year: {match.group(1)}"
    return ""

def _insert_document_metadata_lines(cleaned: list[str], metadata_lines: list[str]) -> list[str]:
    to_insert = [line for line in metadata_lines if line and line not in cleaned]
    if not to_insert:
        return []

    insert_at = _document_metadata_insert_index(cleaned)
    for offset, line in enumerate(to_insert):
        cleaned.insert(insert_at + offset, line)
    return to_insert


def _document_metadata_insert_index(cleaned: list[str]) -> int:
    for index, line in enumerate(cleaned[:40]):
        if line.startswith("DOI:"):
            return index + 1
    for index, line in enumerate(cleaned[:20]):
        if line.strip():
            return index + 1
    return 0


def _normalize_ocr_artifacts(line: str) -> str:
    """Normalize common parser/OCR encoding artifacts without adding scientific content."""
    normalized = line
    replacements = {
        "\u00c2\u00b0C": "\u00b0C",
        "\u2103": "\u00b0C",
        "\uc9f8C": "\u00b0C",
        "\uc9d9C": "\u00b0C",
        "\uf9de\ud1d2": "\u00b0C",
        "cm\uc9fc/V\uca0cs": "cm\u00b2/V\u00b7s",
        "\u95dcm2": "\u00b5m\u00b2",
        "\u95dcm": "\u00b5m",
    }
    for src, dst in replacements.items():
        normalized = normalized.replace(src, dst)
    normalized = re.sub(r"\uc9f8\s+C", "\u00b0C", normalized)
    normalized = re.sub(r"cm\s*\uc9fc\s*/\s*V\s*\uca0c\s*s", "cm\u00b2/V\u00b7s", normalized)
    return normalized

def _squash_blank_lines(lines: list[str]) -> list[str]:
    squashed: list[str] = []
    blank_count = 0
    for line in lines:
        if line.strip():
            blank_count = 0
            squashed.append(line)
        else:
            blank_count += 1
            if blank_count <= 1:
                squashed.append("")
    return squashed


def main() -> None:
    parser = argparse.ArgumentParser(description="Create cleaned_full.md from a parsed paper markdown file.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    report = clean_markdown_file(
        Path(args.input),
        Path(args.output),
        report_path=Path(args.report) if args.report else None,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
