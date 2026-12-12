from __future__ import annotations

import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from m3d_extractor.parsing.pdf_parser import PDFParser


@dataclass
class ParsedPaperInput:
    paper_id: str
    pdf_path: str
    paper_dir: str
    markdown_path: str
    json_path: str
    image_dir: str
    image_paths: list[str]
    figure_map: dict[str, str]
    manifest_path: str


def parse_pdf_to_markdown_and_images(
    pdf_path: Path,
    output_root: Path,
    force: bool = False,
) -> ParsedPaperInput:
    pdf_path = Path(pdf_path).resolve()
    output_root = Path(output_root).resolve()
    paper_id = pdf_path.stem
    paper_dir = output_root / paper_id
    image_dir = paper_dir / f"{paper_id}_images"
    markdown_path = paper_dir / f"{paper_id}.md"
    json_path = paper_dir / f"{paper_id}.json"
    manifest_path = paper_dir / "parse_manifest.json"

    paper_dir.mkdir(parents=True, exist_ok=True)
    if force:
        _clear_v5_parse_artifacts(paper_dir, paper_id, output_root)

    parser = PDFParser(output_image_dir=image_dir)
    parsed = parser.parse(pdf_path, text_only=False)

    if not markdown_path.exists() and parsed.text:
        markdown_path.write_text(parsed.text + "\n", encoding="utf-8")

    image_paths = list(parsed.images) or _discover_images(image_dir)
    figure_map = {
        str(key): str(Path(value).resolve())
        for key, value in (parsed.fig_image_map or {}).items()
    }
    parsed_input = ParsedPaperInput(
        paper_id=paper_id,
        pdf_path=str(pdf_path),
        paper_dir=str(paper_dir),
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        image_dir=str(image_dir),
        image_paths=[str(Path(path).resolve()) for path in image_paths],
        figure_map=figure_map,
        manifest_path=str(manifest_path),
    )
    manifest_path.write_text(json.dumps(asdict(parsed_input), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return parsed_input


def _clear_v5_parse_artifacts(paper_dir: Path, paper_id: str, output_root: Path) -> None:
    resolved_paper_dir = paper_dir.resolve()
    resolved_output_root = output_root.resolve()
    if resolved_output_root not in resolved_paper_dir.parents and resolved_paper_dir != resolved_output_root:
        raise RuntimeError(f"Refusing to clear outside output root: {resolved_paper_dir}")
    for path in [
        paper_dir / f"{paper_id}.md",
        paper_dir / f"{paper_id}.json",
        paper_dir / f"{paper_id}_junk.log",
        paper_dir / "figure_grounding_report.json",
        paper_dir / "parse_manifest.json",
    ]:
        if path.exists():
            path.unlink()
    image_dir = paper_dir / f"{paper_id}_images"
    if image_dir.exists():
        shutil.rmtree(image_dir)


def _discover_images(image_dir: Path) -> list[Path]:
    if not image_dir.exists():
        return []
    return sorted(
        [
            path
            for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ],
        key=lambda path: path.name.lower(),
    )
