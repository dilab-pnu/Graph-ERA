import json
import os
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

import opendataloader_pdf


_TORCHVISION_NMS_STUB_LIB = None


def _ensure_java_path() -> None:
    homebrew_java = "/opt/homebrew/opt/openjdk/bin"
    if Path(homebrew_java, "java").exists():
        current = os.environ.get("PATH", "")
        if homebrew_java not in current.split(":"):
            os.environ["PATH"] = f"{homebrew_java}:{current}"


def _ensure_torchvision_nms_stub() -> None:
    """Let DocLayout-YOLO import on torch/torchvision builds missing nms.

    Some server environments have a CPU/CUDA torchvision mismatch where
    torchvision attempts to register a fake implementation for
    ``torchvision::nms`` before the operator exists. DocLayout-YOLO only needs
    the package import path for layout inference here, so defining the operator
    schema is enough to let torchvision finish importing.
    """
    global _TORCHVISION_NMS_STUB_LIB
    try:
        import torch
    except Exception:
        return

    try:
        import torchvision  # noqa: F401
        return
    except Exception:
        pass

    try:
        torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::nms", "Meta")
        return
    except RuntimeError as exc:
        if "does not exist" not in str(exc):
            return
    except Exception:
        return

    try:
        lib = torch.library.Library("torchvision", "DEF")
    except Exception:
        try:
            lib = torch.library.Library("torchvision", "FRAGMENT")
        except Exception:
            return
    try:
        lib.define("nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")
    except Exception:
        return
    _TORCHVISION_NMS_STUB_LIB = lib


@dataclass
class ParsedDocument:
    text: str
    images: List[Path]
    source_path: Path
    metadata: dict = field(default_factory=dict)
    fig_image_map: dict = field(default_factory=dict)  # {fig_num: imageFile_path}
    raw_text: str = ""


class PDFParser:
    """Parse PDFs into markdown plus figure images for the V5 extractor."""

    def __init__(self, output_image_dir: Path = None, dpi: int = 300):
        self.output_image_dir = output_image_dir
        self.dpi = dpi
        self.junk_log = []

    def _list_yolo_images(self, img_dir: Path) -> List[Path]:
        found = []
        for path in sorted(img_dir.glob("*.png")):
            name = path.name.lower()
            if name.startswith("fig_") or name.startswith("extended_data_fig_"):
                found.append(path)
        return found

    def parse(self, pdf_path: Path, text_only: bool = False) -> ParsedDocument:
        pdf_path = Path(pdf_path)
        img_dir = self.output_image_dir or pdf_path.parent / f"{pdf_path.stem}_images"
        img_dir.mkdir(parents=True, exist_ok=True)

        md_file = img_dir.parent / f"{pdf_path.stem}.md"
        json_file = img_dir.parent / f"{pdf_path.stem}.json"


        if not md_file.exists():
            _ensure_java_path()
            opendataloader_pdf.convert(
                input_path=[str(pdf_path)],
                output_dir=str(img_dir.parent),
                format="markdown,json",
                image_output="off",
                image_format="png",
                use_struct_tree=True,
                reading_order="xycut",
            )

        if not md_file.exists():
            md_files = list(img_dir.parent.glob("**/*.md"))
            md_file = md_files[0] if md_files else None

        text = ""
        images = []
        metadata = {}
        fig_image_map = {}

        if md_file and md_file.exists():
            raw = md_file.read_text(encoding="utf-8")
            if text_only:
                text = re.sub(r'\n{3,}', '\n\n', raw).strip()
                return ParsedDocument(
                    text=text,
                    images=[],
                    source_path=pdf_path,
                    metadata=metadata,
                    fig_image_map={},
                    raw_text=raw,
                )

            img_dir.mkdir(parents=True, exist_ok=True)
            yolo_result = self._try_extract_yolo_figures(pdf_path, img_dir)
            if yolo_result is not None:
                yolo_images, yolo_path_map = yolo_result
                rewritten = self._rewrite_markdown_with_yolo(raw, yolo_path_map, md_file)
                if json_file.exists():
                    rewritten = self._merge_missing_json_paragraphs(rewritten, json_file)
                text = re.sub(r'\n{3,}', '\n\n', rewritten).strip()
                images = yolo_images
                self._remove_original_image_exports(img_dir)
                fig_image_map = self._build_fig_image_map(text, img_dir)
            else:

                text = re.sub(r'\n{3,}', '\n\n', raw).strip()

                fig_image_map = self._build_fig_image_map(text, img_dir)

            text, repaired_images, repaired_map = self._repair_figure_grounding(
                text=text,
                pdf_path=pdf_path,
                img_dir=img_dir,
                output_path=md_file,
            )
            if repaired_map:
                fig_image_map = repaired_map
            if repaired_images:
                images = repaired_images
            md_file.write_text(text + "\n", encoding="utf-8")

        # Prefer verified figure links. If none are available, keep any YOLO-linked
        # figures rather than low-confidence parser image fragments.
        if not images:
            images = self._list_yolo_images(img_dir)
            if not images and not text_only:
                print("  [YOLO] no YOLO-linked figures available; vision extraction will be skipped for this paper")

        return ParsedDocument(
            text=text,
            images=images,
            source_path=pdf_path,
            metadata=metadata,
            fig_image_map=fig_image_map,
            raw_text=raw if md_file and md_file.exists() else "",
        )



    def _try_extract_yolo_figures(self, pdf_path: Path, img_dir: Path) -> Optional[tuple[List[Path], dict[str, Path]]]:
        img_dir.mkdir(parents=True, exist_ok=True)
        try:
            import fitz
            from PIL import Image
            from huggingface_hub import hf_hub_download
            _ensure_torchvision_nms_stub()
            from doclayout_yolo import YOLOv10
        except Exception:
            return None

        figure_pattern = re.compile(r"((?:Extended Data\s+)?Fig(?:ure)?\.?\s*\d+)", re.IGNORECASE)

        def normalize_label(label: str) -> str:
            label = re.sub(r"\s+", " ", label).strip()
            label = re.sub(r"^Figure\b", "Fig", label, flags=re.IGNORECASE)
            label = re.sub(r"\s*\.\s*", " ", label)
            return label.strip()

        def slugify(label: str) -> str:
            return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")

        def center_distance(rect_a, rect_b) -> float:
            ax = (rect_a.x0 + rect_a.x1) / 2
            ay = (rect_a.y0 + rect_a.y1) / 2
            bx = (rect_b.x0 + rect_b.x1) / 2
            by = (rect_b.y0 + rect_b.y1) / 2
            return (ax - bx) ** 2 + (ay - by) ** 2

        try:
            model_path = hf_hub_download(
                repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
                filename="doclayout_yolo_docstructbench_imgsz1024.pt",
            )
            model = YOLOv10(model_path)
            doc = fitz.open(str(pdf_path))
            labeled_figures = {}

            try:
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    results = model.predict(img, imgsz=1024, verbose=False)

                    figures = []
                    captions = []
                    for box in results[0].boxes:
                        cls = int(box.cls[0])
                        kind = model.names.get(cls, str(cls))
                        x0, y0, x1, y1 = box.xyxy[0].tolist()
                        rect = fitz.Rect(
                            x0 * page.rect.width / pix.width,
                            y0 * page.rect.height / pix.height,
                            x1 * page.rect.width / pix.width,
                            y1 * page.rect.height / pix.height,
                        )
                        if kind == "figure":
                            figures.append(rect)
                        elif kind == "figure_caption":
                            text = page.get_text("text", clip=rect).strip().replace("\n", " ")
                            match = figure_pattern.search(text)
                            if match:
                                captions.append((normalize_label(match.group(1)), rect))

                    for rect in figures:
                        best_label = None
                        best_distance = float("inf")
                        for label, cap_rect in captions:
                            dist = center_distance(rect, cap_rect)
                            if dist < best_distance:
                                best_distance = dist
                                best_label = label
                        if not best_label:
                            continue

                        current = labeled_figures.get(best_label)
                        if current is None or rect.get_area() > current["rect"].get_area():
                            labeled_figures[best_label] = {"page_num": page_num, "rect": rect}

                if not labeled_figures:
                    return None

                used_filenames = set()
                image_paths = []
                path_map = {}
                for label, item in sorted(labeled_figures.items()):
                    page = doc[item["page_num"]]
                    rect = fitz.Rect(item["rect"])
                    rect.x0 = max(0, rect.x0 - 2)
                    rect.y0 = max(0, rect.y0 - 2)
                    rect.x1 = min(page.rect.width, rect.x1 + 2)
                    rect.y1 = min(page.rect.height, rect.y1 + 2)

                    filename = f"{slugify(label)}.png"
                    if filename in used_filenames:
                        filename = f"{slugify(label)}_p{item['page_num'] + 1}.png"
                    used_filenames.add(filename)

                    out_path = img_dir / filename
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    crop = page.get_pixmap(matrix=fitz.Matrix(self.dpi / 72, self.dpi / 72), clip=rect, alpha=False)
                    crop.save(str(out_path))
                    image_paths.append(out_path)
                    path_map[label] = out_path

                return sorted(image_paths, key=lambda p: p.name), path_map
            finally:
                doc.close()
        except Exception as exc:
            print(f"  [YOLO] figure relinking skipped: {exc}")
            return None

    def _normalize_label(self, label: str) -> str:
        label = re.sub(r"\s+", " ", label).strip()
        label = re.sub(r"^Figure\b", "Fig", label, flags=re.IGNORECASE)
        label = re.sub(r"\s*\.\s*", " ", label)
        return label.strip()

    def _is_caption_line(self, line: str) -> Optional[re.Match]:
        caption_re = re.compile(
            r"^\s*(?:#+\s*)?-?\s*((?:Extended Data\s+)?Fig(?:ure)?\.?\s*\d+)\b(?:\s*[|.:].*|\s+.*)?$",
            re.IGNORECASE,
        )
        return caption_re.match(line.strip())

    def _is_image_line(self, line: str) -> bool:
        return bool(re.match(r"^\s*!\[.*?\]\(.*?\)\s*$", line.strip()))

    def _is_junk_line(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return True
        if stripped.startswith("#") and len(stripped.replace("#", "").strip()) <= 20:
            return True
        if self._is_image_line(stripped):
            return True
        if stripped.startswith("|") and len(stripped) < 120:
            return True
        if re.fullmatch(r"[\d.\-–—~µmknVApxX+/() ]+", stripped):
            return True
        if re.fullmatch(r"[-\sA-Za-z0-9µ~+/().,:;|]+", stripped):
            words = stripped.split()
            if len(words) <= 8:
                return True
            if len(stripped) <= 45 and not re.search(r"[.!?]$", stripped):
                return True
        if len(stripped) <= 60 and not re.search(r"[.!?]$", stripped):
            alpha_words = re.findall(r"[A-Za-z]+", stripped)
            if len(alpha_words) <= 10:
                return True
        if re.fullmatch(r"[A-Za-z]\s*[A-Za-z]?(?:\s+[A-Za-z]){0,4}", stripped):
            return True
        return False

    def _is_anchor_line(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        if stripped.startswith("#"):
            return True
        if self._is_caption_line(stripped):
            return True
        if len(stripped) >= 90 and re.search(r"[a-z].+\s[a-z]", stripped):
            return True
        return False

    def _trim_preceding_junk(self, lines: list[str]) -> list[str]:
        trimmed = list(lines)
        while trimmed and not trimmed[-1].strip():
            trimmed.pop()

        while trimmed:
            candidate = trimmed[-1]
            if self._is_junk_line(candidate):
                line_to_log = trimmed[-1]
                # Only drop obvious short junk immediately before a caption.
                # Never cascade into removing preceding body paragraphs.
                self.junk_log.append(f"[Trimming Junk] {line_to_log.strip()}")
                trimmed.pop()
                continue
            break

        while trimmed and not trimmed[-1].strip():
            trimmed.pop()
        return trimmed

    def _is_caption_continuation_line(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        if self._is_image_line(stripped) or self._is_caption_line(stripped):
            return False
        if stripped.startswith("<!--") or stripped.startswith("#"):
            return False
        if re.match(r"^- [a-z][,)]", stripped, re.IGNORECASE):
            return True
        if stripped[:1].islower():
            return True
        if len(stripped) <= 180 and not re.search(r"[.!?]$", stripped):
            return True
        return False

    def _normalize_caption_text(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"\bfilm\.([a-h][,)])", r"\1", text)
        text = re.sub(r"(?<=\w)\.(?=[A-Za-z])", ". ", text)
        text = re.sub(r"(?<=\))(?=[A-Za-z])", " ", text)
        text = re.sub(r"(?<=\.)\s*(?=[a-h](?:[,)]|–))", " ", text)
        text = re.sub(r"(?<=\w)([a-h][,)])", r" \1", text)
        text = re.sub(r"\s+", " ", text).strip()

        parts = re.split(r"(?<=\.)\s+(?=[a-z])", text)
        kept = [parts[0]] if parts else []
        for part in parts[1:]:
            stripped = part.strip()
            if re.match(r"^(?:[a-h][,)]|and [a-h][,)]|e\.g\.)", stripped, re.IGNORECASE):
                kept.append(stripped)
            else:
                break
        text = " ".join(kept).strip()
        text = re.sub(
            r"(?<=[.!?])\s+(?=(?:shows|which|thereby|additionally|can|the proper)\b).*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        return text.strip()

    def _clean_caption_block_lines(self, lines: list[str]) -> list[str]:
        # Keep caption text exactly as emitted by opendataloader.
        # Aggressive caption merging was deleting or reordering nearby body paragraphs.
        return lines

    def _rewrite_markdown_with_yolo(self, md_text: str, image_map: dict[str, Path], output_path: Path) -> str:
        caption_re = re.compile(
            r"^\s*(?:#+\s*)?-?\s*((?:Extended Data\s+)?Fig(?:ure)?\.?\s*\d+)\b(?:\s*[|.:].*|\s+.*)?$",
            re.IGNORECASE,
        )
        image_tag_re = re.compile(r"^\s*!\[.*?\]\(.*?\)\s*$")
        out = []
        inserted_labels = set()
        for line in md_text.splitlines():
            match = caption_re.match(line.strip())
            if match:
                label = self._normalize_label(match.group(1))
                out = self._trim_preceding_junk(out)
                img_path = image_map.get(label)
                if img_path and label not in inserted_labels:
                    rel_path = img_path.relative_to(output_path.parent)
                    out.append(f"![{label}]({rel_path.as_posix()})")
                    inserted_labels.add(label)
                cleaned_caption = re.sub(r"^\s*(?:#+\s*)?-?\s*", "", line).strip()
                out.append(cleaned_caption)
                continue

            if image_tag_re.match(line) and "imageFile" in line:
                self.junk_log.append(f"[Original Img Tag Removed] {line.strip()}")
                continue

            out.append(line)

        # Save junk log
        if self.junk_log:
            log_path = output_path.parent / f"{output_path.stem}_junk.log"
            log_path.write_text("\n".join(self.junk_log), encoding="utf-8")
            print(f"  [Log] Junk log saved to: {log_path.name}")
        self.junk_log = []

        out = self._clean_caption_block_lines(out)
        return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"

    def _repair_figure_grounding(
        self,
        text: str,
        pdf_path: Path,
        img_dir: Path,
        output_path: Path,
    ) -> tuple[str, List[Path], dict]:
        """Audit caption/image coverage and recover missing figure crops.

        YOLO layout detection can mis-link captions in dense multi-column
        papers. This pass treats PDF captions as the figure inventory, checks
        which Figure N labels have usable image links, and page-crops
        caption-bounded regions for pages with missing labels.
        """
        anchors = self._extract_pdf_caption_anchors(pdf_path)
        if not anchors:
            existing = self._build_fig_image_map(text, img_dir)
            return text, sorted(set(existing.values()), key=lambda p: p.name.lower()), existing

        existing = self._build_fig_image_map(text, img_dir)
        expected = {anchor["fig_num"] for anchor in anchors}
        linked = {fig_num for fig_num, path in existing.items() if Path(path).exists()}
        missing = sorted(expected - linked)
        pages_to_recover = {
            anchor["page_num"]
            for anchor in anchors
            if anchor["fig_num"] in missing
        }

        recovered: dict[int, Path] = {}
        if pages_to_recover:
            try:
                recovered = self._crop_caption_grounded_figures(pdf_path, anchors, pages_to_recover, img_dir)
            except Exception as exc:
                self.junk_log.append(f"[Figure Grounding Repair Failed] {exc}")

        final_map = dict(existing)
        final_map.update(recovered)
        if final_map:
            text = self._rewrite_markdown_with_verified_figures(text, final_map, output_path)

        final_images = sorted(set(final_map.values()), key=lambda p: p.name.lower())
        report = {
            "expected_figures": sorted(expected),
            "linked_before_repair": sorted(linked),
            "missing_before_repair": missing,
            "recovered_figures": sorted(recovered),
            "linked_after_repair": sorted(final_map),
            "recovered_pages": sorted(page + 1 for page in pages_to_recover),
        }
        try:
            (output_path.parent / "figure_grounding_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass
        return text, final_images, final_map

    def _extract_pdf_caption_anchors(self, pdf_path: Path) -> list[dict]:
        try:
            import fitz
        except Exception:
            return []

        caption_re = re.compile(
            r"^\s*((?:Extended Data\s+)?Fig(?:ure)?\.?\s*(\d+))\b",
            re.IGNORECASE,
        )
        anchors: list[dict] = []
        seen: set[tuple[int, int]] = set()
        try:
            doc = fitz.open(str(pdf_path))
            for page_num, page in enumerate(doc):
                for block in page.get_text("blocks"):
                    if len(block) < 5:
                        continue
                    x0, y0, x1, y1, block_text = block[:5]
                    normalized = re.sub(r"\s+", " ", str(block_text or "")).strip()
                    match = caption_re.match(normalized)
                    if not match:
                        continue
                    fig_num = int(match.group(2))
                    key = (page_num, fig_num)
                    if key in seen:
                        continue
                    seen.add(key)
                    anchors.append(
                        {
                            "fig_num": fig_num,
                            "label": self._normalize_label(match.group(1)),
                            "page_num": page_num,
                            "rect": fitz.Rect(x0, y0, x1, y1),
                            "caption": normalized,
                        }
                    )
            doc.close()
        except Exception:
            return []
        return sorted(anchors, key=lambda item: (item["page_num"], item["rect"].y0, item["fig_num"]))

    def _crop_caption_grounded_figures(
        self,
        pdf_path: Path,
        anchors: list[dict],
        pages_to_recover: set[int],
        img_dir: Path,
    ) -> dict[int, Path]:
        import fitz

        by_page: dict[int, list[dict]] = {}
        for anchor in anchors:
            by_page.setdefault(anchor["page_num"], []).append(anchor)

        recovered: dict[int, Path] = {}
        doc = fitz.open(str(pdf_path))
        try:
            for page_num in sorted(pages_to_recover):
                if page_num < 0 or page_num >= len(doc):
                    continue
                page = doc[page_num]
                page_anchors = sorted(by_page.get(page_num, []), key=lambda item: item["rect"].y0)
                for idx, anchor in enumerate(page_anchors):
                    rect = self._caption_band_rect(page, page_anchors, idx)
                    filename = self._figure_filename(anchor["label"])
                    out_path = img_dir / filename
                    pix = page.get_pixmap(
                        matrix=fitz.Matrix(self.dpi / 72, self.dpi / 72),
                        clip=rect,
                        alpha=False,
                    )
                    pix.save(str(out_path))
                    recovered[anchor["fig_num"]] = out_path
                    self.junk_log.append(
                        f"[Figure Grounding Repair] Fig.{anchor['fig_num']} page {page_num + 1} -> {filename}"
                    )
        finally:
            doc.close()
        return recovered

    def _caption_band_rect(self, page, page_anchors: list[dict], idx: int):
        import fitz

        anchor = page_anchors[idx]
        caption_rect = anchor["rect"]
        page_rect = page.rect
        margin = 8

        if idx == 0:
            y0 = 0
        else:
            y0 = page_anchors[idx - 1]["rect"].y1 + margin
        y1 = min(page_rect.height, caption_rect.y1 + margin)

        min_height = min(page_rect.height * 0.35, 280)
        if y1 - y0 < min_height:
            y0 = max(0, caption_rect.y0 - min_height)

        return fitz.Rect(0, max(0, y0), page_rect.width, min(page_rect.height, y1))

    def _figure_filename(self, label: str) -> str:
        slug = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
        if not slug:
            slug = "Fig"
        return f"{slug}.png"

    def _rewrite_markdown_with_verified_figures(
        self,
        text: str,
        fig_image_map: dict[int, Path],
        output_path: Path,
    ) -> str:
        caption_re = re.compile(
            r"^\s*(?:#+\s*)?-?\s*((?:Extended Data\s+)?Fig(?:ure)?\.?\s*(\d+))\b(?:\s*[|.:].*|\s+.*)?$",
            re.IGNORECASE,
        )
        image_tag_re = re.compile(r"^\s*!\[.*?\]\(.*?\)\s*$")
        out: list[str] = []
        inserted: set[int] = set()
        for line in text.splitlines():
            if image_tag_re.match(line.strip()):
                continue
            match = caption_re.match(line.strip())
            if match:
                fig_num = int(match.group(2))
                img_path = fig_image_map.get(fig_num)
                if img_path and fig_num not in inserted:
                    try:
                        rel_path = img_path.relative_to(output_path.parent)
                    except ValueError:
                        rel_path = img_path
                    out.append(f"![Fig {fig_num}]({Path(rel_path).as_posix()})")
                    inserted.add(fig_num)
                cleaned_caption = re.sub(r"^\s*(?:#+\s*)?-?\s*", "", line).strip()
                out.append(cleaned_caption)
                continue
            out.append(line)
        return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()

    def _normalize_search_text(self, text: str) -> str:
        text = text.replace("\u00a0", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _is_substantive_json_paragraph(self, text: str) -> bool:
        normalized = self._normalize_search_text(text)
        if len(normalized) < 180:
            return False
        if normalized.count(".") + normalized.count("।") < 2:
            return False
        if re.fullmatch(r"[\d\s.,;:()/%+\-–—µA-Za-z]+", normalized) and len(normalized.split()) < 25:
            return False
        # Skip obvious figure/caption/table debris.
        lowered = normalized.lower()
        if lowered.startswith(("fig.", "figure ", "extended data fig.", "table ")):
            return False
        return True

    def _merge_missing_json_paragraphs(self, md_text: str, json_file: Path) -> str:
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception:
            return md_text

        kids = data.get("kids", [])
        md_lines = md_text.splitlines()
        md_normalized = self._normalize_search_text(md_text)

        def paragraph_present(paragraph: str) -> bool:
            normalized = self._normalize_search_text(paragraph)
            if not normalized:
                return True
            if normalized in md_normalized:
                return True
            prefix = normalized[:120]
            return prefix and prefix in md_normalized

        for idx, item in enumerate(kids):
            if item.get("type") != "paragraph":
                continue
            paragraph = item.get("content") or ""
            if not self._is_substantive_json_paragraph(paragraph):
                continue
            if paragraph_present(paragraph):
                continue

            anchor = None
            for later in kids[idx + 1:]:
                later_content = later.get("content") or ""
                if later.get("type") not in {"paragraph", "heading", "caption"}:
                    continue
                later_norm = self._normalize_search_text(later_content)
                if len(later_norm) < 40:
                    continue
                prefix = later_norm[:120]
                if prefix and prefix in md_normalized:
                    anchor = later_content
                    break

            if not anchor:
                continue

            anchor_prefix = self._normalize_search_text(anchor)[:120]
            insert_at = None
            for line_idx, line in enumerate(md_lines):
                if anchor_prefix and anchor_prefix in self._normalize_search_text(line):
                    insert_at = line_idx
                    break

            if insert_at is None:
                continue

            paragraph_lines = ["", paragraph.strip(), ""]
            md_lines[insert_at:insert_at] = paragraph_lines
            md_text = "\n".join(md_lines)
            md_normalized = self._normalize_search_text(md_text)

        return md_text

    def _remove_original_image_exports(self, img_dir: Path) -> None:
        for path in img_dir.glob("imageFile*.png"):
            try:
                path.unlink()
            except FileNotFoundError:
                continue

    def _build_fig_image_map(self, text: str, img_dir: Path) -> dict:
        """Build a mapping from figure numbers to linked image files in markdown."""
        fig_image_map = {}
        image_pattern = re.compile(r'!\[.*?\]\((.*?)\)')
        caption_pattern = re.compile(r'^-?\s*Fig(?:ure)?\.?\s*(\d+)', re.IGNORECASE)

        lines = text.splitlines()
        last_img_path = None

        for line in lines:
            stripped = line.strip()
            img_m = image_pattern.search(stripped)
            if img_m:
                last_img_path = img_dir.parent / img_m.group(1).strip()
                continue
            if last_img_path is not None:
                if not stripped:
                    continue
                cap_m = caption_pattern.match(stripped)
                if cap_m:
                    fig_num = int(cap_m.group(1))
                    fig_image_map[fig_num] = last_img_path
                    last_img_path = None
                else:
                    last_img_path = None

        return fig_image_map

