from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.schema.source_schema import METADATA_COLUMNS, normalize_rows


_DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)?(10\.\d{4,9}/[^\s\"<>|]+)", re.IGNORECASE)


@dataclass
class MetadataExtractorResult:
    paper_id: str
    metadata_rows: list[dict[str, str]]
    sources: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MetadataExtractor:
    """Deterministically recover bibliographic metadata without an LLM.

    The scientific source extraction agents do not infer bibliographic
    metadata. Metadata is recovered from the raw parser markdown front matter
    plus lightweight PDF internal metadata for date/venue/DOI support.
    """

    def run(self, package_dir: Path) -> MetadataExtractorResult:
        package_dir = Path(package_dir)
        paper_id = _paper_id_from_package(package_dir)
        raw_text = _raw_markdown_metadata_window(package_dir)
        pdf_lines = _pdf_metadata_lines(package_dir)
        source_text = "\n".join([raw_text, *pdf_lines])
        front = _front_window(source_text)
        doi = _extract_doi(front, source_text)

        row = {
            "paper_id": paper_id,
            "title": _extract_title(source_text),
            "journal": _extract_journal(source_text, doi),
            "doi": doi,
            "year": _extract_year(source_text, doi),
        }
        return MetadataExtractorResult(
            paper_id=paper_id,
            metadata_rows=normalize_rows("metadata", [row], paper_id=paper_id),
            sources=["raw_parsed_markdown", "pdf_internal_metadata"],
        )


def write_metadata_result(result: MetadataExtractorResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_metadata_csv(result: MetadataExtractorResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "metadata.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in result.metadata_rows:
            writer.writerow({column: row.get(column, "") for column in METADATA_COLUMNS})


def _paper_id_from_package(package_dir: Path) -> str:
    manifest_path = package_dir / "paper_package_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        paper_id = _clean(manifest.get("paper_id", ""))
        if paper_id:
            return paper_id
    if package_dir.name.startswith("paper_"):
        return package_dir.name
    raise ValueError(f"Cannot infer paper_id from package directory: {package_dir}")


def _raw_markdown_metadata_window(package_dir: Path) -> str:
    raw_md_path = package_dir / f"{package_dir.name}.md"
    if not raw_md_path.exists():
        return ""
    try:
        markdown = raw_md_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return _metadata_source_window(markdown)


def _pdf_metadata_lines(package_dir: Path) -> list[str]:
    pdf_path = _package_pdf_path(package_dir)
    if not pdf_path or not pdf_path.exists():
        return []
    try:
        from pypdf import PdfReader
    except Exception:
        return []
    try:
        metadata = PdfReader(str(pdf_path)).metadata or {}
    except Exception:
        return []

    lines: list[str] = []
    for key, label in [
        ("/Subject", "subject"),
        ("/CreationDate", "creation date"),
        ("/ModDate", "modification date"),
        ("/Meeting Starting Date", "meeting starting date"),
        ("/Meeting Ending Date", "meeting ending date"),
    ]:
        value = _clean(metadata.get(key, ""))
        if value:
            lines.append(f"PDF metadata {label}: {value}")

    for key, value in metadata.items():
        key_text = str(key)
        if key_text in {"/Title", "/Subject", "/CreationDate", "/ModDate", "/Meeting Starting Date", "/Meeting Ending Date"}:
            continue
        value_text = _clean(value)
        if value_text:
            lines.append(f"PDF metadata {key_text.strip('/').lower()}: {value_text}")
    return lines


def _package_pdf_path(package_dir: Path) -> Path | None:
    for manifest_name in ("parse_manifest.json", "paper_package_manifest.json"):
        manifest_path = package_dir / manifest_name
        if not manifest_path.exists():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            data = {}
        pdf_path = _clean(data.get("pdf_path", ""))
        if pdf_path:
            candidate = Path(pdf_path)
            if candidate.exists():
                return candidate
    local_candidate = package_dir / f"{package_dir.name}.pdf"
    if local_candidate.exists():
        return local_candidate
    return None


def _extract_title(text: str) -> str:
    lines = [_clean(line) for line in _title_window(text).splitlines()]
    for i, line in enumerate(lines[:160]):
        if not line.startswith("#"):
            continue
        candidate = re.sub(r"^#+\s*", "", line).strip()
        candidate = re.sub(r"\s+\?+\s*$", "", candidate).strip()
        candidate = _strip_inline_authors(candidate)
        if not _looks_like_title(candidate):
            continue
        next_line = re.sub(r"^#+\s*", "", lines[i + 1]).strip().lower() if i + 1 < len(lines) else ""
        if next_line == "n p" or "using -type" in candidate:
            candidate = re.sub(r"\busing\s+-type\b", "using n-type", candidate)
            candidate = re.sub(r"\band\s+-type\b", "and p-type", candidate)
        return candidate

    for line in lines[:140]:
        candidate = _strip_inline_authors(line)
        if _looks_like_title(candidate):
            return candidate
    return ""


def _strip_inline_authors(value: str) -> str:
    author_match = re.search(
        r"\s+[A-Z][a-z]+(?:-[A-Z][a-z]+)?\s+[A-Z][a-z]+(?:-[A-Z][a-z]+)?\d?(?:,|\s+\d)",
        value,
    )
    tail = value[author_match.start() : author_match.start() + 260].lower() if author_match else ""
    if author_match and author_match.start() >= 40 and re.search(
        r"\b(?:university|department|division|institute|laboratory|school|college|seoul|korea|taiwan|china)\b",
        tail,
    ):
        return value[: author_match.start()].strip()

    parts = [part.strip() for part in re.split(r"\s{2,}", value) if part.strip()]
    if len(parts) < 2:
        return value
    first = parts[0]
    if len(first) >= 25 and re.search(r"\b(?:3d|monolithic|stack|transistor|fet|tft|cmos|device|semiconductor)\b", first.lower()):
        return first
    return value


def _looks_like_title(value: str) -> bool:
    text = _clean(value)
    lower = text.lower()
    if len(text) < 25 or len(text) > 340:
        return False
    bad = (
        "pdf metadata",
        "doi:",
        "http",
        "article history",
        "received",
        "accepted",
        "published",
        "abstract",
        "contents lists",
        "journal homepage",
        "copyright",
        "authorized licensed use",
        "downloaded",
        "articles you may be interested",
        "research article",
        "communication",
        "publication year",
        "open access",
        "contents list",
        "view online",
        "cite this",
        "check for updates",
        "funding information",
        "keywords",
        "invited paper",
        "letter pubs.acs.org",
    )
    if any(item in lower for item in bad):
        return False
    if re.search(r"\b(?:vol\.?|volume|no\.?|issue|pp\.?|page)\s*\d+\b", lower):
        return False
    if re.search(r"\b(?:university|department|laboratory|institute|school)\b", lower):
        return False
    if _venue_from_line(text):
        return False
    return bool(
        re.search(
            r"\b(?:3d|three-dimensional|monolithic|stack|stacked|transistor|transistors|fet|fets|tft|tfts|cfet|cfets|cmos|inverter|circuit|integration|nanotube|mos2|wse2|igzo|semiconductor|electronics|logic|sram|dram)\b",
            lower,
        )
    )


def _extract_doi(front: str, text: str) -> str:
    for scope in (front, text[:50000]):
        for match in _DOI_RE.finditer(scope):
            doi = _clean_doi(match.group(1))
            if doi and not _is_reference_context(scope, match.start()):
                return doi
    return ""


def _clean_doi(value: str) -> str:
    doi = _clean(value)
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    doi = re.sub(r"^doi\s*:\s*", "", doi, flags=re.IGNORECASE)
    # Remove generic download-banner suffixes that can be concatenated to a DOI by PDF text extraction.
    doi = re.split(r"by(?:[A-Z][a-z]+){1,3}|Downloaded|downloaded|WileyOnlineLibrary|Authorized|See(?:the)?Terms", doi)[0]
    doi = doi.rstrip(".,;:)]}>⟩")
    return doi


def _is_reference_context(scope: str, pos: int) -> bool:
    before = scope[max(0, pos - 5000) : pos].lower()
    return (
        bool(re.search(r"(?im)^\s*(?:#{1,6}\s*)?references\b", before))
        or "articles you may be interested" in before[-1200:]
        or "article recommendations" in before[-1200:]
    )


def _extract_journal(text: str, doi: str) -> str:
    doi_venue = _venue_from_doi(doi)
    if doi_venue:
        return doi_venue

    lines = [_clean(line) for line in text[:50000].splitlines() if _clean(line)]
    joined_front = "\n".join(lines[:180])
    compact_first = _compact(joined_front[:1500])
    if "ieeeelectrondevicestechnologymanufacturingconferenceedtm" in compact_first:
        return "2025 9th IEEE Electron Devices Technology & Manufacturing Conference (EDTM)"
    if "ieeeinternationalelectrondevicesmeetingiedm" in compact_first:
        return "IEEE International Electron Devices Meeting (IEDM)"
    if re.search(r"\bIEDM\d{2}[-\s]", joined_front):
        return "IEDM"
    if "9781479973750/15/" in compact_first:
        return "VLSI-TSA"

    for line in lines[:260]:
        venue = _venue_from_line(line)
        if venue:
            return venue
    return ""


def _venue_from_doi(doi: str) -> str:
    doi_l = _clean_doi(doi).lower()
    if not doi_l:
        return ""
    if "10.1038/s41467" in doi_l:
        return "Nature Communications"
    if "10.1038/s41928" in doi_l:
        return "Nature Electronics"
    if "10.1038/s41586" in doi_l:
        return "Nature"
    if "10.1038/s41699" in doi_l:
        return "npj 2D Materials and Applications"
    if "10.1021/acs.nanolett" in doi_l:
        return "Nano Letters"
    if "10.1021/acsnano" in doi_l:
        return "ACS Nano"
    if "10.1002/smll" in doi_l:
        return "Small"
    if "10.1002/advs" in doi_l:
        return "Advanced Science"
    if "10.1002/adma" in doi_l:
        return "Advanced Materials"
    if "10.1002/aelm" in doi_l:
        return "Advanced Electronic Materials"
    if "10.1002/sdtp" in doi_l:
        return "SID Symposium Digest of Technical Papers"
    if "10.1002/inf2" in doi_l:
        return "InfoMat"
    if "10.1063/" in doi_l:
        return "Applied Physics Letters"
    if "10.1016/j.mssp" in doi_l:
        return "Materials Science in Semiconductor Processing"
    if "10.1016/j.sse" in doi_l:
        return "Solid-State Electronics"
    if "10.1016/j.orgel" in doi_l:
        return "Organic Electronics"
    if "10.1039/" in doi_l:
        return "Nanoscale"
    if "10.1109/ted" in doi_l:
        return "IEEE Transactions on Electron Devices"
    if "10.1109/led" in doi_l:
        return "IEEE Electron Device Letters"
    if "10.1109/iedm" in doi_l:
        return "IEEE International Electron Devices Meeting (IEDM)"
    if "10.1109/edtm" in doi_l:
        return "2025 9th IEEE Electron Devices Technology & Manufacturing Conference (EDTM)"
    if "10.1109/vlsi-tsa" in doi_l:
        return "VLSI-TSA"
    return ""


def _venue_from_line(line: str) -> str:
    if _looks_like_nonvenue(line):
        return ""
    compact = _compact(line)
    if "organicelectronics" in compact:
        return "Organic Electronics"
    if "solidstateelectronics" in compact:
        return "Solid-State Electronics"
    if "materialsscienceinsemiconductorprocessing" in compact:
        return "Materials Science in Semiconductor Processing"
    if re.fullmatch(r"materials", compact) or re.search(r"\bMaterials\s+\d{4}\b", line):
        return "Materials"
    if "nanoscale" in compact:
        return "Nanoscale"
    if "smalljournal" in compact or re.fullmatch(r"small", compact):
        return "Small"
    if "naturecommunications" in compact:
        return "Nature Communications"
    if "natureelectronics" in compact:
        return "Nature Electronics"
    if re.fullmatch(r"nature", compact):
        return "Nature"
    if "npj2dmaterialsandapplications" in compact or "npj2dmaterials" in compact:
        return "npj 2D Materials and Applications"
    if "infomat" in compact and ("journal" in compact or re.search(r"\b20\d{2}\b", line)):
        return "InfoMat"
    if "ieeeelectrondeviceletters" in compact:
        return "IEEE Electron Device Letters"
    if "ieeetransactionsonelectrondevices" in compact:
        return "IEEE Transactions on Electron Devices"
    if "appliedphysicsletters" in compact or "applphyslett" in compact:
        return "Applied Physics Letters"
    if "advancedmaterials" in compact or "advmat" in compact or "wwwadvmatde" in compact:
        return "Advanced Materials"
    if "advancedscience" in compact or "advsci" in compact:
        return "Advanced Science"
    if "advancedelectronicmaterials" in compact or "advelectronmater" in compact:
        return "Advanced Electronic Materials"
    if "nanoletters" in compact or "nanolett" in compact:
        return "Nano Letters"
    if "naturenanotechnology" in compact or "natnanotechnol" in compact:
        return "Nature Nanotechnology"
    if "acsnano" in compact:
        return "ACS Nano"
    if "acsappliedmaterialsinterfaces" in compact or "acsapplmaterinterfaces" in compact:
        return "ACS Applied Materials & Interfaces"
    if "sidsymposiumdigestoftechnicalpapers" in compact or "sid2025digest" in compact or ("sid" in compact and "digest" in compact):
        return "SID Symposium Digest of Technical Papers"
    if "symposiumonvlsitechnologyandcircuitsdigestoftechnicalpapers" in compact:
        return "Symposium on VLSI Technology and Circuits Digest of Technical Papers"
    if "vlsitsa" in compact:
        return "VLSI-TSA"
    return ""


def _looks_like_nonvenue(value: str) -> bool:
    lower = value.lower()
    bad = (
        "article history",
        "received",
        "accepted",
        "revised",
        "available online",
        "downloaded",
        "authorized licensed use",
        "all rights reserved",
        "personal use",
        "copyright",
        "doi:",
        "abstract",
        "keywords",
        "contents lists",
        "journal homepage",
        "view online",
        "export citation",
        "articles you may be interested",
    )
    return any(item in lower for item in bad)


def _extract_year(text: str, doi: str) -> str:
    lines = [_clean(line) for line in text[:50000].splitlines() if _clean(line)]
    joined = "\n".join(lines[:140])

    pub_match = re.search(r"\bPublication\s+year\s*:\s*(20\d{2}|19\d{2})\b", joined, flags=re.IGNORECASE)
    pub_year = pub_match.group(1) if pub_match else ""
    if pub_year:
        return pub_year

    patterns = [
        r"\bCite\s+This\s*:\s*[^\n]{0,140}\b(20\d{2}|19\d{2})\b",
        r"\b(?:Nano\s+Lett\.|ACS\s+Nano|ACS\s+Appl\.\s+Mater\.\s+Interfaces)\s+(20\d{2}|19\d{2})\b",
        r"\bSID\s+(20\d{2}|19\d{2})\s+DIGEST\b",
        r"\b(?:APPLIED PHYSICS LETTERS|Appl\. Phys\. Lett\.)\s+[^\n]{0,100}\(?\s*(20\d{2}|19\d{2})\s*\)?",
        r"\bOrganic Electronics\s+\d+\s*\((20\d{2}|19\d{2})\)",
        r"\bSolid-State Electronics\s+\d+\s*\((20\d{2}|19\d{2})\)",
        r"\bMaterials Science in Semiconductor Processing\s+\d+\s*\((20\d{2}|19\d{2})\)",
        r"\bNanoscale,\s*(20\d{2}|19\d{2})\b",
        r"\bMaterials\s+(20\d{2}|19\d{2}),\s*\d+",
        r"\bnpj 2D Materials and Applications\s*\((20\d{2}|19\d{2})\)",
        r"\bInfoMat\.\s*(20\d{2}|19\d{2})\b",
        r"\bIEEE ELECTRON DEVICE LETTERS[^\n]{0,100}\b(20\d{2}|19\d{2})\b",
        r"\b(?:\u00a9|Copyright|\(c\)|\?\?)\s*(20\d{2}|19\d{2})\s+(?:IEEE|The Authors|Elsevier|AIP|Wiley|Wiley-VCH|The Author)",
        r"\b(20\d{2}|19\d{2})\s+(?:IEEE|Wiley-VCH|The Authors|The Author|Elsevier|AIP)\b",
        r"\b(\d{8}),\s*(20\d{2}|19\d{2}),\s*\d+\b",
        r"\b(20\d{2}|19\d{2})\s+\d+(?:st|nd|rd|th)?\s+IEEE\s+Electron\s+Devices\s+Technology",
        r"\b(20\d{2}|19\d{2})\s*IEEE\s*International\s*Electron\s*Devices\s*Meeting",
        r"\b(?:RESEARCH ARTICLE\s*\|\s*)?[A-Z][A-Za-z]+\s+\d{1,2}\s+(20\d{2}|19\d{2})\b",
        r"\b(?:Date of publication|published online|published)\s*:?\s+[^\n]{0,100}\b(20\d{2}|19\d{2})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, joined, flags=re.IGNORECASE)
        if match:
            for group in match.groups()[::-1]:
                if group and re.fullmatch(r"(?:19|20)\d{2}", group):
                    return group

    compact = _compact(joined[:3000])
    match = re.search(r"(20\d{2})ieeeinternationalelectrondevicesmeeting", compact)
    if match:
        return match.group(1)
    if "9781479973750/15/" in compact:
        return "2015"
    match = re.search(r"iedm(\d{2})", compact)
    if match:
        return "20" + match.group(1)
    match = re.search(r"978\d{10,}/(\d{2})/", compact)
    if match:
        year = int(match.group(1))
        return f"20{year:02d}" if year < 40 else f"19{year:02d}"

    metadata_years = re.findall(r"\bPDF\s+metadata\s+(?:creation|modification)\s+date\s*:\s*D:\s*(20[0-3]\d)\b", text)
    if metadata_years and len(set(metadata_years)) == 1:
        return metadata_years[0]

    doi_year = _year_from_doi(doi)
    if doi_year:
        return doi_year
    return ""


def _year_from_doi(doi: str) -> str:
    doi_l = _clean_doi(doi).lower()
    match = re.search(r"10\.1038/s\d+-(\d{2,3})-", doi_l)
    if match:
        token = match.group(1)
        return "20" + token[-2:]
    match = re.search(r"10\.1109/[a-z0-9.-]*(20\d{2}|19\d{2})", doi_l)
    if match:
        return match.group(1)
    return ""


def _title_window(text: str, max_chars: int = 18000) -> str:
    candidates = [min(len(text), max_chars)]
    for pattern in (
        r"(?im)^\s*(?:#{1,6}\s*)?abstract\b",
        r"(?im)^\s*(?:#{1,6}\s*)?(?:introduction|1\s*\|\s*introduction|1\.\s*introduction|i\.\s*introduction)\b",
    ):
        match = re.search(pattern, text)
        if match and match.start() > 20:
            candidates.append(min(match.start(), max_chars))
    return text[: min(candidates)]


def _front_window(text: str, max_chars: int = 18000) -> str:
    candidates = [min(len(text), max_chars)]
    for pattern in (
        r"(?im)^\s*(?:#{1,6}\s*)?(?:abstract|introduction|1\s*\|\s*introduction|1\.\s*introduction)\b",
        r"(?im)^\s*(?:#{1,6}\s*)?references\b",
    ):
        match = re.search(pattern, text)
        if match and match.start() > 200:
            candidates.append(min(match.start(), max_chars))
    return text[: min(candidates)]


def _metadata_source_window(text: str, max_chars: int = 60000) -> str:
    text = _fix_text(text)
    candidates = [min(len(text), max_chars)]
    for pattern in (
        r"(?im)^\s*(?:#{1,6}\s*)?references\b",
        r"(?im)^\s*(?:#{1,6}\s*)?bibliography\b",
        r"(?im)^\s*[-*]?\s*(?:\[\d+\]|\(\d+\))\s+[A-Z][^\n]{20,}",
    ):
        match = re.search(pattern, text)
        if match and match.start() > 2000:
            candidates.append(min(match.start(), max_chars))
    return text[: min(candidates)]


def _clean_journal_name(value: str) -> str:
    text = _clean(value)
    text = re.sub(r"^(?:in|proc\.?|proceedings\s+of)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*(?:doi|isbn|issn|copyright|all rights reserved|downloaded).*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:19[8-9]\d|20[0-3]\d)\b.*$", "", text).strip(" ,;:-")
    return text


def _is_reference_like_line(line: str) -> bool:
    text = line.strip()
    if re.match(r"^(?:[-*]\s*)?\[\d+\]", text):
        return True
    if re.match(r"^(?:[-*]\s*)?\(\d+\)", text):
        return True
    if re.match(r"^(?:[-*]\s*)?\d+\.\s+[A-Z][A-Za-z\-]+,", text):
        return True
    return False


def _looks_like_title_or_author_text(value: str) -> bool:
    text = _clean(value)
    if len(text.split()) > 10:
        return True
    if "," in text and not re.search(r"\b(?:Inc\.|Lett\.|Adv\.|Sci\.|Proc\.|Trans\.)\b", text):
        return True
    return False


def _clean(value: Any) -> str:
    return " ".join(_fix_text(value).strip().split())


def _fix_text(value: Any) -> str:
    text = str(value or "")
    replacements = {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
        "μA/μm": "uA/um",
        "µA/µm": "uA/um",
        "μS/μm": "uS/um",
        "µS/µm": "uS/um",
        "μm": "um",
        "µm": "um",
        "μA": "uA",
        "µA": "uA",
        "μS": "uS",
        "µS": "uS",
        "��A/��m": "uA/um",
        "��S/��m": "uS/um",
        "��m": "um",
        "��A": "uA",
        "��S": "uS",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _fix_text(value).lower())
