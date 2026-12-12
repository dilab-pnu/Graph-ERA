from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def full_markdown_prompt_payload(package_dir: Path) -> dict[str, Any]:
    package_dir = Path(package_dir)
    md_path = _find_markdown(package_dir)
    markdown = md_path.read_text(encoding="utf-8", errors="replace")
    paper_id = _paper_id_from_package(package_dir)
    markdown_only = os.environ.get("V5_MARKDOWN_ONLY", "").strip().lower() in {"1", "true", "yes"}
    figures = [] if markdown_only else _select_figures(package_dir, limit=12)
    figure_text = "" if markdown_only else " ".join(
        " ".join((figure.get("caption_texts") or []) + (figure.get("linked_paragraph_texts") or []))
        for figure in figures
    )
    return {
        "paper_id": paper_id,
        "input_mode": "cleaned_full_markdown_only" if markdown_only else "full_markdown",
        "candidate_circuit_mentions": _candidate_circuit_mentions_from_text(f"{markdown}\n{figure_text}"),
        "figure_contexts": [_compact_figure(figure) for figure in figures],
        "full_paper_markdown": markdown,
    }


def payload_figure_ids(payload: dict[str, Any]) -> list[str]:
    figure_ids: list[str] = []
    for figure in payload.get("figure_contexts", []):
        if isinstance(figure, dict) and figure.get("figure_id"):
            figure_ids.append(str(figure["figure_id"]))
    return figure_ids


def _find_markdown(package_dir: Path) -> Path:
    cleaned = package_dir / "cleaned_full.md"
    if cleaned.exists():
        return cleaned
    candidates = [path for path in package_dir.glob("*.md") if path.name.lower() != "readme.md"]
    if not candidates:
        raise FileNotFoundError(f"No markdown file found in {package_dir}")
    return sorted(candidates, key=lambda path: (path.name != f"{package_dir.name}.md", path.name))[0]


def _paper_id_from_package(package_dir: Path) -> str:
    manifest_path = package_dir / "v5_paper_package_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8", errors="replace"))
        paper_id = str(manifest.get("paper_id", "")).strip()
        if paper_id:
            return paper_id
    if package_dir.name.startswith("paper_"):
        return package_dir.name
    raise ValueError(f"Cannot infer paper_id from package directory: {package_dir}")


def _compact_figure(figure: dict[str, Any], *, max_chars: int = 450) -> dict[str, Any]:
    return {
        "figure_id": figure.get("figure_id"),
        "caption_texts": [_clip(text, max_chars) for text in figure.get("caption_texts", [])[:1]],
        "linked_paragraph_texts": [_clip(text, max_chars) for text in figure.get("linked_paragraph_texts", [])[:1]],
        "needs_vision": figure.get("needs_vision", False),
    }


def _select_figures(package_dir: Path, *, limit: int = 8) -> list[dict[str, Any]]:
    figure_context_path = package_dir / "figure_context_index.json"
    if not figure_context_path.exists():
        return []
    figure_context = json.loads(figure_context_path.read_text(encoding="utf-8", errors="replace"))
    terms = {
        "stack",
        "schematic",
        "structure",
        "fabrication",
        "process",
        "inverter",
        "nand",
        "nor",
        "ring",
        "oscillator",
        "sram",
        "latch",
        "circuit",
        "waveform",
        "performance",
    }
    selected: list[dict[str, Any]] = []
    for figure in figure_context.get("figures", []):
        text = " ".join(
            (figure.get("caption_texts") or [])
            + (figure.get("cross_caption_texts") or [])
            + (figure.get("linked_paragraph_texts") or [])
        ).lower()
        if any(term in text for term in terms):
            selected.append(figure)
    return _dedupe_by_key(selected, "figure_id")[:limit]


def _candidate_circuit_mentions_from_text(text: str) -> list[str]:
    text = text.lower()
    candidates = [
        ("inverter", "inverter"),
        ("nand", "NAND gate"),
        ("nor", "NOR gate"),
        ("dram", "DRAM"),
        ("ring oscillator", "ring oscillator"),
        (" ro", "ring oscillator"),
        ("voltage-controlled oscillator", "voltage-controlled oscillator"),
        ("vco", "voltage-controlled oscillator"),
        ("sram", "SRAM"),
        ("d latch", "D latch"),
        ("latch", "latch"),
        ("memory cell", "memory cell"),
        ("oscillator", "oscillator"),
        ("differential amplifier", "differential amplifier"),
        ("common source amplifier", "common-source amplifier"),
        ("amplifier", "amplifier"),
        ("optical-synapse circuit", "optical-synapse circuit"),
        ("synapse circuit", "synapse circuit"),
    ]
    found: list[str] = []
    for needle, label in candidates:
        if needle in text and label not in found:
            found.append(label)
    return found


def _dedupe_by_key(items: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    seen: set[Any] = set()
    deduped: list[dict[str, Any]] = []
    for item in items:
        value = item.get(key)
        if value in seen:
            continue
        seen.add(value)
        deduped.append(item)
    return deduped


def _clip(text: str, max_chars: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."
