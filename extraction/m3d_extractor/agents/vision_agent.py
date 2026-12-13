from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except Exception:  # pragma: no cover - optional image aid
    Image = None


VISION_OBSERVATION_COLUMNS = [
    "paper_id",
    "source_agent",
    "table",
    "field",
    "target",
    "figure_id",
    "image_paths",
    "answer",
    "unit",
    "confidence",
    "reason",
    "unresolved",
]


@dataclass
class VisionAgentResult:
    paper_id: str
    vision_observations: list[dict[str, str]]
    unresolved_requests: list[dict[str, Any]]
    missing_questions: list[str]
    prompt_paths: list[str]
    llm_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VisionAgent:
    """Answer explicit FIGURE_NEEDED requests from image files."""

    def __init__(
        self,
        llm: Any | None = None,
        *,
        max_images_per_request: int = 5,
        max_requests_per_batch: int = 10,
    ):
        self.llm = llm
        self.max_images_per_request = max_images_per_request
        self.max_requests_per_batch = max_requests_per_batch

    def run(
        self,
        package_dir: Path,
        *,
        image_requests: list[dict[str, Any]],
        dry_run: bool = False,
        prompt_dir: Path | None = None,
    ) -> VisionAgentResult:
        package_dir = Path(package_dir)
        paper_id = package_dir.name
        figure_index = _load_figure_index(package_dir)
        observations: list[dict[str, str]] = []
        unresolved: list[dict[str, Any]] = []
        missing_questions: list[str] = []
        prompt_paths: list[str] = []

        request_items: list[dict[str, Any]] = []
        for index, request in enumerate(image_requests, start=1):
            figures = _select_figures(figure_index, request, limit=self.max_images_per_request)
            image_paths = _resolve_image_paths(package_dir, figures, limit=self.max_images_per_request)
            image_paths = _add_zoom_tiles_for_process_requests(
                package_dir,
                image_paths,
                request,
                limit=self.max_images_per_request,
            )
            request_items.append(
                {
                    "request_id": f"request_{index:03d}",
                    "request": request,
                    "figures": figures,
                    "image_paths": image_paths,
                }
            )
            if not image_paths:
                observation = _observation_row(
                    paper_id,
                    request,
                    image_paths=[],
                    answer="",
                    unit="",
                    confidence="low",
                    reason="No matching local image file was available for this FIGURE_NEEDED request.",
                    unresolved=True,
                )
                observations.append(observation)
                unresolved.append({"request": request, "reason": observation["reason"]})
                missing_questions.append(_missing_question(request, observation["reason"]))
        request_batches = _batch_requests_by_images(
            [item for item in request_items if item["image_paths"]],
            max_requests_per_batch=self.max_requests_per_batch,
        )

        for index, batch in enumerate(request_batches, start=1):
            batch_items = batch["items"]
            figures = batch["figures"]
            image_paths = batch["image_paths"]
            prompt = self._build_batch_prompt(paper_id, batch_items, figures)
            prompt_path = None
            if prompt_dir:
                prompt_dir.mkdir(parents=True, exist_ok=True)
                prompt_path = prompt_dir / f"vision_batch_{index:03d}.txt"
                prompt_path.write_text(prompt, encoding="utf-8")
                prompt_paths.append(str(prompt_path))

            if dry_run:
                parsed = {
                    "observations": [
                        {
                            "request_id": item["request_id"],
                            "answer": "",
                            "unit": "",
                            "confidence": "low",
                            "reason": "dry_run_only_no_llm_called",
                            "unresolved": True,
                        }
                        for item in batch_items
                    ]
                }
            else:
                if self.llm is None:
                    raise RuntimeError("VisionAgent requires an llm client unless dry_run=True.")
                parsed = self.llm.generate_vision_json(prompt, image_paths)

            parsed_observations = _extract_batch_observations(parsed)
            parsed_by_id = {
                _clean(item.get("request_id")): item
                for item in parsed_observations
                if _clean(item.get("request_id"))
            }

            for item_index, item in enumerate(batch_items):
                request = item["request"]
                parsed_item = parsed_by_id.get(item["request_id"])
                if parsed_item is None and len(parsed_observations) == len(batch_items):
                    parsed_item = parsed_observations[item_index]
                if parsed_item is None:
                    parsed_item = {
                        "answer": "",
                        "unit": "",
                        "confidence": "low",
                        "reason": "Vision batch response did not include this request_id.",
                        "unresolved": True,
                    }
                observation = _observation_row(
                    paper_id,
                    request,
                    image_paths=[str(path) for path in image_paths],
                    answer=_clean(parsed_item.get("answer")),
                    unit=_clean(parsed_item.get("unit")),
                    confidence=_confidence(parsed_item.get("confidence")),
                    reason=_clean(parsed_item.get("reason")),
                    unresolved=_truthy(parsed_item.get("unresolved")),
                )
                observations.append(observation)
                if observation["unresolved"] == "true":
                    unresolved.append({"request": request, "reason": observation["reason"]})
                    missing_questions.append(_missing_question(request, observation["reason"]))

        return VisionAgentResult(
            paper_id=paper_id,
            vision_observations=observations,
            unresolved_requests=unresolved,
            missing_questions=missing_questions,
            prompt_paths=prompt_paths,
            llm_stats=self.llm.stats() if self.llm is not None and hasattr(self.llm, "stats") else None,
        )

    def _build_batch_prompt(self, paper_id: str, request_items: list[dict[str, Any]], figures: list[dict[str, Any]]) -> str:
        expected = {
            "observations": [
                {
                    "request_id": "request_001",
                    "answer": "",
                    "unit": "",
                    "confidence": "low|medium|high",
                    "reason": "",
                    "unresolved": False,
                }
            ]
        }
        requests = [
            {"request_id": item["request_id"], **item["request"]}
            for item in request_items
        ]
        figure_contexts = [_compact_figure(figure) for figure in figures]
        return f"""You are VisionAgent in the M3D source extraction pipeline.

Goal:
Answer explicit image-needed extraction requests by inspecting the provided figure image(s) plus caption/context.

Rules:
1. Return strict JSON only.
2. Return exactly one observation for each request_id.
3. Answer only each requested table/field/target. Do not extract unrelated information.
4. Treat each request independently even when several requests use the same figure.
5. Use only information directly visible in the provided image pixels, labels, scale annotations, caption, or linked context. If zoomed crop images are provided, use them only to read the same figure more clearly.
6. If a requested value is not visible or is ambiguous, leave answer empty and set unresolved=true for that request.
7. Do not repair or rewrite CSV rows. This agent only records image-based observations.
8. Material answers must be material names only. Units belong in unit when the answer is numeric.
9. If the request field is transistor tier_order, answer only a numeric string. Use 1 for the bottom/lower active device tier, 2 for the next upper active device tier, and 3 for the next tier. Do not answer with words such as top, bottom, upper, lower, BEOL, or FEOL.
10. Do not infer hidden material formulas, methods, thicknesses, or device roles from general semiconductor knowledge. For example, do not convert an element map label into a compound unless the figure/caption/context explicitly states the compound.
11. If the request names a figure id but the provided figure does not contain that field, keep answer empty and explain that the requested value is not directly visible.
12. For fabrication process-flow figures, inspect the zoomed crops as well as the original figure before answering. Read the step labels and legend labels before using schematic colors or unlabeled shapes. A process-flow label such as sputter, ALD, PE-ALD, T-ALD, CVD, etch, lift-off, transfer, anneal, activation, or CMP is stronger process evidence than a nearby device schematic label.
13. For transistor_process requests, answer the requested process field exactly: process_raw_text is the visible target/process wording and method is the visible source method phrase/acronym.
14. For transistor_process requests on a fabrication-flow figure, first identify the requested target role from layer_type, target, reason, or source_tag, then identify the visible flow label that matches that role and transistor/device. Do not answer from a nearby schematic label, terminal label, color block, or unrelated flow step.
15. Role matching is mandatory. channel must use a channel/active/semiconductor label, source_drain must use a source/drain/S-D/contact label, gate_dielectric must use a gate dielectric/gate insulator/GI label, and gate_electrode must use a gate/gate electrode/gate metal label. A semiconductor channel label is not gate_electrode evidence, and a gate/electrode/contact label is not channel evidence.
16. If the matching flow label cannot be read exactly or cannot be matched to the requested role and target device, leave answer empty and set unresolved=true. Do not guess a common semiconductor method or material.
17. For the same transistor_process target, method must be extracted from the same visible label used for process_raw_text. Do not use one flow label for process_raw_text and a different flow label for method.
18. When a figure step combines an action and a material, put only the fabrication action/method in method and keep the full visible label in process_raw_text.
19. If a figure has both a device schematic and a fabrication flow, use the fabrication flow/legend for process_raw_text, method, process_temperature, process_time, process_ambient, and layer-material formation evidence. Use the schematic only for geometry, connectivity, or labels when the fabrication flow does not provide the requested value.
20. If several requests refer to the same process-flow step, keep the answers consistent across them, but still return one observation per request_id.
21. Preserve ALD subtype labels in method answers. If the visible label says PE-ALD, plasma-enhanced ALD, or plasma-enhanced atomic layer deposition, answer PE-ALD. If it says T-ALD, thermal ALD, or thermal atomic layer deposition, answer T-ALD. If it only says ALD, answer ALD. Do not collapse PE-ALD or T-ALD into generic ALD.
22. If a visible process-flow label contains a reactant or medium in parentheses, answer that parenthetical value for process_ambient requests. Examples: PE-ALD Al2O3 (O3) -> O3; T-ALD SnO (H2O) -> H2O; PE-ALD IGZO (O2*) -> O2 plasma.
23. For process_temperature requests, RT means room temperature. If the matching visible process-flow label says RT, answer RT. In compact labels such as "5 nm IGZO (Sputter, RT)" or "20/10 nm Ni/Pd (E-beam, RT)", answer RT for process_temperature and answer the stated method for method.
24. For transistor_process gate_dielectric requests, use the label for the transistor gate insulator/GI layer. Do not use passivation, ILD, interlayer dielectric, substrate oxide, buffer oxide, or channel deposition labels as transistor gate dielectric evidence.
25. For gate_electrode requests, do not use channel/active semiconductor deposition labels, gate dielectric/GI labels, or source/drain contact labels. If the only visible label is a semiconductor channel material such as IGZO, SnO, MoS2, WSe2, CNT, IWO, or oxide semiconductor, it is not gate_electrode evidence unless the figure explicitly labels it as a gate electrode.
26. For material answers, copy the visible material string exactly. Do not substitute a common electrode material from prior knowledge. If the image says ITO, answer ITO; do not answer Al unless Al is visibly stated.

Paper ID:
{paper_id}

FIGURE_NEEDED requests:
{json.dumps(requests, ensure_ascii=False, indent=2)}

Figure contexts:
{json.dumps(figure_contexts, ensure_ascii=False, indent=2)}

Expected JSON shape:
{json.dumps(expected, ensure_ascii=False, indent=2)}
"""


def write_vision_agent_result(result: VisionAgentResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _batch_requests_by_images(
    request_items: list[dict[str, Any]],
    *,
    max_requests_per_batch: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], dict[str, Any]] = {}
    for item in request_items:
        image_key = tuple(str(path) for path in item["image_paths"])
        group = grouped.setdefault(
            image_key,
            {
                "items": [],
                "figures": [],
                "image_paths": item["image_paths"],
            },
        )
        group["items"].append(item)
        group["figures"] = _merge_figures(group["figures"], item["figures"])

    batches: list[dict[str, Any]] = []
    batch_size = max(1, int(max_requests_per_batch))
    for group in grouped.values():
        for chunk in _chunks(group["items"], batch_size):
            batches.append(
                {
                    "items": chunk,
                    "figures": group["figures"],
                    "image_paths": group["image_paths"],
                }
            )
    return batches


def _merge_figures(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for figure in [*left, *right]:
        key = _clean(figure.get("figure_id")) or json.dumps(figure, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        merged.append(figure)
        seen.add(key)
    return merged


def _chunks(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _extract_batch_observations(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    observations = parsed.get("observations")
    if isinstance(observations, list):
        return [item for item in observations if isinstance(item, dict)]
    if isinstance(observations, dict):
        items: list[dict[str, Any]] = []
        for key, value in observations.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("request_id", key)
                items.append(item)
        return items
    if any(key in parsed for key in ("answer", "unit", "confidence", "reason", "unresolved")):
        return [parsed]
    return []


def write_vision_observations_csv(result: VisionAgentResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "vision_observations.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=VISION_OBSERVATION_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in result.vision_observations:
            writer.writerow({column: row.get(column, "") for column in VISION_OBSERVATION_COLUMNS})


def _load_figure_index(package_dir: Path) -> dict[str, Any]:
    path = package_dir / "figure_context_index.json"
    if not path.exists():
        return {"figures": []}
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError:
        return {"figures": []}


def _select_figures(figure_index: dict[str, Any], request: dict[str, Any], *, limit: int) -> list[dict[str, Any]]:
    figures = [figure for figure in figure_index.get("figures", []) if isinstance(figure, dict)]
    requested_id = _clean(request.get("figure_id"))
    if requested_id and requested_id.lower() not in {"unknown", "figure_unknown", "fig_unknown"}:
        requested_norms = _requested_figure_norms(requested_id)
        matched = [figure for figure in figures if _norm_figure_id(figure.get("figure_id", "")) in requested_norms]
        if matched:
            return matched[:limit]
    query = " ".join(
        _clean(request.get(key))
        for key in ("field", "target", "reason", "table", "agent")
        if _clean(request.get(key))
    )
    scored = sorted(
        ((figure, _score_figure(figure, query)) for figure in figures),
        key=lambda item: item[1],
        reverse=True,
    )
    selected = [figure for figure, score in scored if score > 0]
    return selected[:limit]


def _resolve_image_paths(package_dir: Path, figures: list[dict[str, Any]], *, limit: int) -> list[Path]:
    paths: list[Path] = []
    for figure in figures:
        for raw_path in figure.get("image_paths", []):
            path = _resolve_local_image_path(package_dir, Path(str(raw_path)))
            if path and path not in paths:
                paths.append(path)
            if len(paths) >= limit:
                return paths
    return paths


def _add_zoom_tiles_for_process_requests(
    package_dir: Path,
    image_paths: list[Path],
    request: dict[str, Any],
    *,
    limit: int,
) -> list[Path]:
    if not _needs_zoom_tiles(request) or not image_paths or Image is None:
        return image_paths[:limit]
    paths = list(image_paths[:1])
    for crop_path in _zoom_tiles(package_dir, image_paths[0]):
        if crop_path not in paths:
            paths.append(crop_path)
        if len(paths) >= limit:
            break
    return paths[:limit]


def _needs_zoom_tiles(request: dict[str, Any]) -> bool:
    table = _clean(request.get("table")).lower()
    field = _clean(request.get("field")).lower()
    text = " ".join(
        _clean(request.get(key)).lower()
        for key in ("reason", "question", "target", "field")
    )
    if table == "transistor_process":
        return True
    if table == "transistor" and field in {"layer_material", "layer_thickness"}:
        return True
    if "process-flow" in text or "fabrication-flow" in text or "fabrication flow" in text:
        return True
    return field in {"process_raw_text", "method", "process_ambient", "process_temperature", "process_time"}


def _zoom_tiles(package_dir: Path, image_path: Path) -> list[Path]:
    crop_dir = package_dir / "_vision_zoom_tiles"
    crop_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", image_path.stem)
    tiles = [
        ("upper_left", 0.0, 0.0, 0.62, 0.62),
        ("upper_right", 0.38, 0.0, 1.0, 0.62),
        ("lower_left", 0.0, 0.38, 0.62, 1.0),
        ("lower_right", 0.38, 0.38, 1.0, 1.0),
    ]
    output_paths: list[Path] = []
    try:
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            width, height = rgb.size
            for name, x0f, y0f, x1f, y1f in tiles:
                out_path = crop_dir / f"{stem}_{name}_2x.png"
                output_paths.append(out_path)
                if out_path.exists():
                    continue
                x0 = int(width * x0f)
                y0 = int(height * y0f)
                x1 = max(x0 + 1, int(width * x1f))
                y1 = max(y0 + 1, int(height * y1f))
                crop = rgb.crop((x0, y0, x1, y1))
                crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
                crop.save(out_path)
    except Exception:
        return []
    return [path for path in output_paths if path.exists()]


def _resolve_local_image_path(package_dir: Path, path: Path) -> Path | None:
    if path.exists():
        return path
    candidates = [
        package_dir / path.name,
        package_dir / f"{package_dir.name}_images" / path.name,
        package_dir / "images" / path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = list(package_dir.rglob(path.name))
    return matches[0] if matches else None


def _compact_figure(figure: dict[str, Any]) -> dict[str, Any]:
    return {
        "figure_id": _clean(figure.get("figure_id")),
        "caption_texts": [_clip(text) for text in figure.get("caption_texts", [])],
        "cross_caption_texts": [_clip(text) for text in figure.get("cross_caption_texts", [])],
        "linked_paragraph_texts": [_clip(text) for text in figure.get("linked_paragraph_texts", [])],
        "has_image": bool(figure.get("has_image")),
    }


def _observation_row(
    paper_id: str,
    request: dict[str, Any],
    *,
    image_paths: list[str],
    answer: str,
    unit: str,
    confidence: str,
    reason: str,
    unresolved: bool,
) -> dict[str, str]:
    return {
        "paper_id": paper_id,
        "source_agent": _clean(request.get("agent") or request.get("stage")),
        "table": _clean(request.get("table")),
        "field": _clean(request.get("field")),
        "target": _clean(request.get("target")),
        "figure_id": _clean(request.get("figure_id")),
        "image_paths": "; ".join(image_paths),
        "answer": answer,
        "unit": unit,
        "confidence": confidence,
        "reason": reason,
        "unresolved": "true" if unresolved else "false",
    }


def _score_figure(figure: dict[str, Any], query: str) -> int:
    query_terms = {term for term in re.split(r"[^A-Za-z0-9]+", query.lower()) if len(term) >= 3}
    if not query_terms:
        return 0
    text = " ".join(
        str(item)
        for key in ("figure_id", "caption_texts", "cross_caption_texts", "linked_paragraph_texts")
        for item in ([figure.get(key)] if isinstance(figure.get(key), str) else figure.get(key, []))
    ).lower()
    return sum(text.count(term) for term in query_terms)


def _missing_question(request: dict[str, Any], reason: str) -> str:
    table = _clean(request.get("table"))
    field = _clean(request.get("field"))
    target = _clean(request.get("target"))
    return f"Vision unresolved for {table}.{field} ({target}): {reason}".strip()


def _norm_figure_id(value: Any) -> str:
    text = _clean(value).lower()
    text = text.replace("figure", "fig")
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text


def _requested_figure_norms(value: Any) -> set[str]:
    text = _clean(value).lower().replace("figure", "fig")
    matches = re.findall(r"\bfig[\s._-]*([0-9]+[a-z]?)\b", text)
    if not matches:
        matches = re.findall(r"\b([0-9]+[a-z]?)\b", text)
    norms = {f"fig{match}" for match in matches}
    if not norms:
        norm = _norm_figure_id(value)
        if norm:
            norms.add(norm)
    return norms


def _confidence(value: Any) -> str:
    text = _clean(value).lower()
    return text if text in {"low", "medium", "high"} else "low"


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return _clean(value).lower() in {"1", "true", "yes", "y", "unresolved"}


def _clip(value: Any, limit: int = 1400) -> str:
    text = _clean(value)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())
