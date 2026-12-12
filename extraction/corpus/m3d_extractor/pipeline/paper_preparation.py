from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from m3d_extractor.parsing.document_segmenter import segment_document_to_file, summarize_segments
from m3d_extractor.parsing.figure_context import write_figure_context_index
from m3d_extractor.parsing.markdown_cleaner import clean_markdown_file
from m3d_extractor.parsing.parse_pdf import parse_pdf_to_markdown_and_images


@dataclass
class PreparedPaperPackage:
    paper_id: str
    elapsed_s: float
    pdf_path: str
    paper_dir: str
    markdown_path: str
    cleaned_markdown_path: str
    parser_json_path: str
    image_dir: str
    image_count: int
    clean_segments_path: str
    figure_context_path: str
    package_manifest_path: str
    segment_summary: dict[str, Any]
    figure_context_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class V5PaperPreparationModel:
    """Build the V5 evidence package for one paper PDF.

    This is not the extraction agent. It only prepares KG-ready source evidence:
    raw parser output, cleaned markdown, clean text segments, and linked figure context.
    """

    def prepare(
        self,
        pdf_path: Path,
        output_root: Path,
        *,
        force_parse: bool = False,
    ) -> PreparedPaperPackage:
        started = time.perf_counter()
        parsed = parse_pdf_to_markdown_and_images(
            pdf_path=pdf_path,
            output_root=output_root,
            force=force_parse,
        )
        paper_dir = Path(parsed.paper_dir)
        cleaned_markdown_path = paper_dir / "cleaned_full.md"
        cleaned_markdown_report_path = paper_dir / "cleaned_full_report.json"
        clean_markdown_file(
            Path(parsed.markdown_path),
            cleaned_markdown_path,
            report_path=cleaned_markdown_report_path,
        )
        clean_segments_path = paper_dir / "clean_segments.json"
        segments = segment_document_to_file(
            paper_id=parsed.paper_id,
            markdown_path=Path(parsed.markdown_path),
            parser_json_path=Path(parsed.json_path),
            image_dir=Path(parsed.image_dir),
            output_path=clean_segments_path,
        )
        figure_context_path = paper_dir / "figure_context_index.json"
        figure_context = write_figure_context_index(segments, figure_context_path)

        package_manifest_path = paper_dir / "v5_paper_package_manifest.json"
        package = PreparedPaperPackage(
            paper_id=parsed.paper_id,
            elapsed_s=round(time.perf_counter() - started, 3),
            pdf_path=parsed.pdf_path,
            paper_dir=parsed.paper_dir,
            markdown_path=parsed.markdown_path,
            cleaned_markdown_path=str(cleaned_markdown_path),
            parser_json_path=parsed.json_path,
            image_dir=parsed.image_dir,
            image_count=len(parsed.image_paths),
            clean_segments_path=str(clean_segments_path),
            figure_context_path=str(figure_context_path),
            package_manifest_path=str(package_manifest_path),
            segment_summary=summarize_segments(segments),
            figure_context_summary=figure_context["summary"],
        )
        package_manifest_path.write_text(json.dumps(package.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return package
