#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from m3d_extractor.agents.planning_agent import PlanningAgent, write_planning_agent_result, write_planning_csv
from m3d_extractor.agents.stack_agent import StackAgent, write_stack_agent_result, write_stack_csvs
from m3d_extractor.agents.interlayer_dielectric_agent import (
    InterlayerDielectricAgent,
    write_interlayer_dielectric_agent_result,
    write_interlayer_dielectric_csv,
)
from m3d_extractor.agents.interlayer_dielectric_process_agent import (
    InterlayerDielectricProcessAgent,
    write_interlayer_dielectric_process_agent_result,
    write_interlayer_dielectric_process_csv,
)
from m3d_extractor.agents.ild_judge_agent import (
    ILDJudgeAgent,
    write_ild_judge_agent_result,
    write_ild_judge_csvs,
)
from m3d_extractor.agents.transistor_agent import (
    TransistorAgent,
    write_transistor_agent_result,
    write_transistor_csv,
)
from m3d_extractor.agents.transistor_completeness_agent import (
    TransistorCompletenessAgent,
    write_transistor_completeness_result,
)
from m3d_extractor.agents.direct_transistor_process_agent import (
    DirectTransistorProcessAgent,
    write_direct_transistor_process_csv,
    write_direct_transistor_process_result,
)
from m3d_extractor.agents.transistor_performance_agent import (
    TransistorPerformanceAgent,
    write_transistor_performance_agent_result,
    write_transistor_performance_csv,
)
from m3d_extractor.agents.circuit_agent import CircuitAgent, write_circuit_agent_result, write_circuit_csv
from m3d_extractor.agents.circuit_link_agent import (
    CircuitLinkAgent,
    read_transistor_labels_csv,
    sanitize_circuit_csv_links,
    write_circuit_link_result,
)
from m3d_extractor.agents.circuit_performance_agent import (
    CircuitPerformanceAgent,
    write_circuit_performance_agent_result,
    write_circuit_performance_csv,
)
from m3d_extractor.agents.vision_agent import VisionAgent, write_vision_agent_result, write_vision_observations_csv
from m3d_extractor.llm.llm_client import LocalLLMClient
from m3d_extractor.pipeline.metadata_extractor import MetadataExtractor, write_metadata_csv, write_metadata_result
from m3d_extractor.pipeline.paper_preparation import V5PaperPreparationModel
from m3d_extractor.vision.vision_merge import apply_vision_observations_to_csv_dir


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Run the M3D V5 PDF-to-source-CSV extraction pipeline with one loaded local LLM."
    )
    parser.add_argument("--pdf-dir", required=True, help="Directory containing paper_XXX.pdf files.")
    parser.add_argument("--output-dir", required=True, help="Batch output directory.")
    parser.add_argument(
        "--paper-ids",
        default="",
        help="Comma-separated paper ids. If omitted, all paper_*.pdf files in --pdf-dir are processed.",
    )
    parser.add_argument("--model", required=True, help="Local LLM backend, for example vllm:http://127.0.0.1:18000/v1.")
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--force-parse", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Run text agents only and do not call VisionAgent or merge image-derived observations.",
    )
    parser.add_argument(
        "--markdown-only",
        action="store_true",
        help="Use only cleaned_full.md as agent input: no figure_context payload, no VisionAgent, and no image merge.",
    )
    parser.add_argument(
        "--stack-ild-only",
        action="store_true",
        help=(
            "Run preparation, MetadataExtractor, PlanningAgent, StackAgent, InterlayerDielectricAgent, "
            "ILDJudgeAgent, InterlayerDielectricProcessAgent, and optional ILD vision merge only."
        ),
    )
    parser.add_argument(
        "--transistor-only",
        action="store_true",
        help=(
            "Run preparation, MetadataExtractor, PlanningAgent, Stack/ILD context agents, and TransistorAgent only. "
            "Stop before transistor process, performance, circuit, and final vision stages."
        ),
    )
    args = parser.parse_args()
    if args.markdown_only:
        args.skip_vision = True
        os.environ["V5_MARKDOWN_ONLY"] = "1"
    else:
        os.environ.pop("V5_MARKDOWN_ONLY", None)

    pdf_dir = Path(args.pdf_dir)
    output_dir = Path(args.output_dir)
    package_root = output_dir / "packages"
    runs_root = output_dir / "runs"
    csv_root = output_dir / "csv"
    paper_ids = [item.strip() for item in args.paper_ids.split(",") if item.strip()]
    if not paper_ids:
        paper_ids = sorted(path.stem for path in pdf_dir.glob("paper_*.pdf"))
    if not paper_ids:
        raise ValueError("No paper ids were provided and no paper_*.pdf files were found in --pdf-dir.")

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    preparer = V5PaperPreparationModel()
    llm = None if args.dry_run else LocalLLMClient(
        args.model,
        max_new_tokens=args.max_new_tokens,
        verbose=args.verbose,
    )
    metadata_extractor = MetadataExtractor()
    stack_agent = StackAgent(llm=llm)
    interlayer_dielectric_agent = InterlayerDielectricAgent(llm=llm)
    ild_judge_agent = ILDJudgeAgent(llm=llm)
    interlayer_dielectric_process_agent = InterlayerDielectricProcessAgent(llm=llm)
    planning_agent = PlanningAgent(llm=llm)
    transistor_agent = TransistorAgent(llm=llm)
    transistor_completeness_agent = TransistorCompletenessAgent(llm=llm)
    direct_transistor_process_agent = DirectTransistorProcessAgent(llm=llm)
    transistor_performance_agent = TransistorPerformanceAgent(llm=llm)
    circuit_agent = CircuitAgent(llm=llm)
    circuit_link_agent = CircuitLinkAgent(llm=llm)
    circuit_performance_agent = CircuitPerformanceAgent(llm=llm)
    vision_agent = None if args.skip_vision else VisionAgent(llm=llm)

    results: list[dict[str, Any]] = []
    try:
        for paper_id in paper_ids:
            paper_started = time.perf_counter()
            paper_summary: dict[str, Any] = {
                "paper_id": paper_id,
                "status": "started",
                "stage_times": {},
            }
            results.append(paper_summary)
            try:
                pdf_path = pdf_dir / f"{paper_id}.pdf"
                if not pdf_path.exists():
                    raise FileNotFoundError(pdf_path)

                if args.verbose:
                    print(f"[{paper_id}] prepare from {pdf_path}", flush=True)
                prepare_started = time.perf_counter()
                package = preparer.prepare(
                    pdf_path=pdf_path,
                    output_root=package_root,
                    force_parse=args.force_parse,
                )
                package_dir = Path(package.paper_dir)
                paper_summary["stage_times"]["prepare_s"] = round(time.perf_counter() - prepare_started, 3)
                paper_summary["package_dir"] = str(package_dir)

                paper_run_dir = runs_root / paper_id
                metadata_dir = paper_run_dir / "metadata"
                planning_dir = paper_run_dir / "planning"
                stack_dir = paper_run_dir / "paper_stack"
                interlayer_dielectric_dir = paper_run_dir / "interlayer_dielectric"
                ild_judge_dir = paper_run_dir / "ild_judge"
                interlayer_dielectric_process_dir = paper_run_dir / "interlayer_dielectric_process"
                transistor_dir = paper_run_dir / "transistor"
                transistor_completeness_dir = paper_run_dir / "transistor_completeness"
                transistor_process_dir = paper_run_dir / "transistor_process"
                transistor_performance_dir = paper_run_dir / "transistor_performance"
                circuit_dir = paper_run_dir / "circuit"
                circuit_link_dir = paper_run_dir / "circuit_link"
                circuit_performance_dir = paper_run_dir / "circuit_performance"
                vision_dir = paper_run_dir / "vision"
                paper_csv_dir = csv_root / paper_id
                if args.verbose:
                    print(f"[{paper_id}] MetadataExtractor", flush=True)
                metadata_started = time.perf_counter()
                metadata_result = metadata_extractor.run(package_dir)
                write_metadata_result(metadata_result, metadata_dir / "metadata_result.json")
                write_metadata_csv(metadata_result, metadata_dir)
                paper_summary["stage_times"]["metadata_s"] = round(time.perf_counter() - metadata_started, 3)

                if args.verbose:
                    print(f"[{paper_id}] PlanningAgent screening+inventory", flush=True)
                planning_started = time.perf_counter()
                planning_result = planning_agent.run(
                    package_dir,
                    dry_run=args.dry_run,
                    prompt_path=planning_dir / "planning_prompt.txt",
                )
                write_planning_agent_result(
                    planning_result,
                    planning_dir / "planning_agent_result.json",
                )
                write_planning_csv(planning_result, planning_dir)
                paper_summary["stage_times"]["planning_s"] = round(time.perf_counter() - planning_started, 3)
                planning_decision = getattr(planning_result, "decision", "include")
                paper_summary["screening_decision"] = planning_decision

                if planning_decision == "exclude":
                    paper_csv_dir.mkdir(parents=True, exist_ok=True)
                    for csv_path in [
                        metadata_dir / "metadata.csv",
                        planning_dir / "paper_screening.csv",
                        planning_dir / "circuit_transistor_inventory.csv",
                    ]:
                        if csv_path.exists():
                            shutil.copy2(csv_path, paper_csv_dir / csv_path.name)
                    paper_summary.update(
                        {
                            "status": "excluded",
                            "elapsed_s": round(time.perf_counter() - paper_started, 3),
                            "rows": {
                                "metadata": len(metadata_result.metadata_rows),
                                "paper_screening": len(getattr(planning_result, "screening_rows", [])),
                                "planning": len(planning_result.inventory_rows),
                            },
                            "missing_questions": {"planning": planning_result.missing_questions},
                        }
                    )
                    if args.verbose:
                        print(f"[{paper_id}] excluded by PlanningAgent screening gate", flush=True)
                    continue

                planning_context = {
                    "circuit_transistor_inventory_rows": planning_result.inventory_rows,
                    "planning_missing_questions": planning_result.missing_questions,
                    "planning_figure_ids": planning_result.figure_ids,
                }

                if args.verbose:
                    print(f"[{paper_id}] StackAgent thermal_budget", flush=True)
                stack_started = time.perf_counter()
                stack_result = stack_agent.run(
                    package_dir,
                    planning_context=planning_context,
                    planning_context_path=planning_dir / "planning_agent_result.json",
                    dry_run=args.dry_run,
                    prompt_path=stack_dir / "paper_stack_prompt.txt",
                )
                write_stack_agent_result(
                    stack_result,
                    stack_dir / "paper_stack_agent_result.json",
                )
                write_stack_csvs(stack_result, stack_dir)
                paper_summary["stage_times"]["paper_stack_s"] = round(
                    time.perf_counter() - stack_started,
                    3,
                )

                if args.verbose:
                    print(f"[{paper_id}] InterlayerDielectricAgent", flush=True)
                ild_started = time.perf_counter()
                ild_result = interlayer_dielectric_agent.run(
                    package_dir,
                    planning_context=planning_context,
                    planning_context_path=planning_dir / "planning_agent_result.json",
                    dry_run=args.dry_run,
                    prompt_path=interlayer_dielectric_dir / "interlayer_dielectric_prompt.txt",
                )
                paper_summary["stage_times"]["interlayer_dielectric_s"] = round(
                    time.perf_counter() - ild_started,
                    3,
                )

                if args.verbose:
                    print(f"[{paper_id}] ILDJudgeAgent", flush=True)
                ild_judge_started = time.perf_counter()
                ild_judge_result = ild_judge_agent.run(
                    package_dir,
                    candidate_rows=ild_result.interlayer_dielectric_rows,
                    stack_context_path=interlayer_dielectric_dir / "interlayer_dielectric_agent_result.json",
                    dry_run=args.dry_run,
                    prompt_path=ild_judge_dir / "ild_judge_prompt.txt",
                )
                write_ild_judge_agent_result(
                    ild_judge_result,
                    ild_judge_dir / "ild_judge_agent_result.json",
                )
                write_ild_judge_csvs(ild_judge_result, ild_judge_dir)
                ild_result.interlayer_dielectric_rows = ild_judge_result.interlayer_dielectric_rows
                ild_result.missing_questions = _dedupe_strings(
                    [*ild_result.missing_questions, *ild_judge_result.missing_questions]
                )
                write_interlayer_dielectric_agent_result(
                    ild_result,
                    interlayer_dielectric_dir / "interlayer_dielectric_agent_result.json",
                )
                write_interlayer_dielectric_csv(ild_result, interlayer_dielectric_dir)
                paper_summary["stage_times"]["ild_judge_s"] = round(time.perf_counter() - ild_judge_started, 3)

                if args.verbose:
                    print(f"[{paper_id}] InterlayerDielectricProcessAgent", flush=True)
                ild_process_started = time.perf_counter()
                ild_process_result = interlayer_dielectric_process_agent.run(
                    package_dir,
                    interlayer_dielectric_rows=ild_result.interlayer_dielectric_rows,
                    interlayer_dielectric_context_path=interlayer_dielectric_dir
                    / "interlayer_dielectric_agent_result.json",
                    dry_run=args.dry_run,
                    prompt_path=interlayer_dielectric_process_dir / "interlayer_dielectric_process_prompt.txt",
                )
                write_interlayer_dielectric_process_agent_result(
                    ild_process_result,
                    interlayer_dielectric_process_dir / "interlayer_dielectric_process_agent_result.json",
                )
                write_interlayer_dielectric_process_csv(ild_process_result, interlayer_dielectric_process_dir)
                paper_summary["stage_times"]["interlayer_dielectric_process_s"] = round(
                    time.perf_counter() - ild_process_started,
                    3,
                )

                if args.stack_ild_only:
                    image_requests = _image_requests_by_stage(
                        {
                            "paper_stack": stack_result,
                            "interlayer_dielectric": ild_result,
                            "interlayer_dielectric_process": ild_process_result,
                        }
                    )
                    if args.skip_vision:
                        if args.verbose:
                            request_count = sum(len(items) for items in image_requests.values())
                            print(f"[{paper_id}] VisionAgent skipped requests={request_count}", flush=True)
                        vision_result = None
                        vision_merge_summary = {
                            "applied": [],
                            "skipped": [],
                            "mode": "skip_vision",
                        }
                    else:
                        if args.verbose:
                            request_count = sum(len(items) for items in image_requests.values())
                            print(f"[{paper_id}] VisionAgent stack/ILD requests={request_count}", flush=True)
                        vision_started = time.perf_counter()
                        assert vision_agent is not None
                        vision_result = vision_agent.run(
                            package_dir,
                            image_requests=_flatten_image_requests(image_requests),
                            dry_run=args.dry_run,
                            prompt_dir=vision_dir / "prompts",
                        )
                        write_vision_agent_result(vision_result, vision_dir / "vision_agent_result.json")
                        write_vision_observations_csv(vision_result, vision_dir)
                        paper_summary["stage_times"]["vision_s"] = round(time.perf_counter() - vision_started, 3)

                    paper_csv_dir.mkdir(parents=True, exist_ok=True)
                    for csv_path in [
                        metadata_dir / "metadata.csv",
                        planning_dir / "paper_screening.csv",
                        planning_dir / "circuit_transistor_inventory.csv",
                        stack_dir / "paper_stack.csv",
                        interlayer_dielectric_dir / "interlayer_dielectric.csv",
                        interlayer_dielectric_process_dir / "interlayer_dielectric_process.csv",
                    ]:
                        if csv_path.exists():
                            shutil.copy2(csv_path, paper_csv_dir / csv_path.name)

                    if vision_result is not None:
                        if (vision_dir / "vision_observations.csv").exists():
                            shutil.copy2(
                                vision_dir / "vision_observations.csv",
                                paper_csv_dir / "vision_observations.csv",
                            )
                        vision_merge_summary = apply_vision_observations_to_csv_dir(
                            paper_csv_dir,
                            vision_result.vision_observations,
                        )

                    paper_summary.update(
                        {
                            "status": "ok",
                            "elapsed_s": round(time.perf_counter() - paper_started, 3),
                            "rows": {
                                "metadata": len(metadata_result.metadata_rows),
                                "paper_stack": len(stack_result.paper_stack_rows),
                                "paper_screening": len(getattr(planning_result, "screening_rows", [])),
                                "planning": len(planning_result.inventory_rows),
                                "interlayer_dielectric": len(ild_result.interlayer_dielectric_rows),
                                "interlayer_dielectric_rejected": len(
                                    ild_judge_result.rejected_interlayer_dielectric_rows
                                ),
                                "interlayer_dielectric_process": len(
                                    ild_process_result.interlayer_dielectric_process_rows
                                ),
                                "vision_observations": (
                                    len(vision_result.vision_observations) if vision_result is not None else 0
                                ),
                                "vision_unresolved": (
                                    len(vision_result.unresolved_requests) if vision_result is not None else 0
                                ),
                            },
                            "missing_questions": {
                                "paper_stack": stack_result.missing_questions,
                                "interlayer_dielectric": ild_result.missing_questions,
                                "ild_judge": ild_judge_result.missing_questions,
                                "interlayer_dielectric_process": ild_process_result.missing_questions,
                                "planning": planning_result.missing_questions,
                                "vision": vision_result.missing_questions if vision_result is not None else [],
                            },
                            "needs_images": any(image_requests.values()),
                            "image_requests": image_requests,
                            "skip_vision": args.skip_vision,
                            "markdown_only": args.markdown_only,
                            "stack_ild_only": True,
                            "vision_merge": vision_merge_summary,
                        }
                    )
                    if args.verbose:
                        print(
                            f"[{paper_id}] stack_ild_only ok rows={paper_summary['rows']} "
                            f"elapsed={paper_summary['elapsed_s']}s",
                            flush=True,
                        )
                    continue

                stack_context = {
                    "metadata_rows": metadata_result.metadata_rows,
                    "paper_stack_rows": stack_result.paper_stack_rows,
                    "interlayer_dielectric_rows": ild_result.interlayer_dielectric_rows,
                    "interlayer_dielectric_process_rows": ild_process_result.interlayer_dielectric_process_rows,
                    "interlayer_dielectric_missing_questions": ild_result.missing_questions,
                    "interlayer_dielectric_process_missing_questions": ild_process_result.missing_questions,
                    "interlayer_dielectric_figure_ids": ild_result.figure_ids,
                }

                if args.verbose:
                    print(f"[{paper_id}] TransistorAgent", flush=True)
                transistor_started = time.perf_counter()
                transistor_result = transistor_agent.run(
                    package_dir,
                    stack_context=stack_context,
                    stack_context_path=interlayer_dielectric_dir / "interlayer_dielectric_agent_result.json",
                    planning_context=planning_context,
                    planning_context_path=planning_dir / "planning_agent_result.json",
                    dry_run=args.dry_run,
                    prompt_path=transistor_dir / "transistor_prompt.txt",
                )
                write_transistor_agent_result(
                    transistor_result,
                    transistor_dir / "transistor_agent_initial_result.json",
                )
                if args.verbose:
                    print(f"[{paper_id}] TransistorCompletenessAgent", flush=True)
                completeness_started = time.perf_counter()
                transistor_completeness_result = transistor_completeness_agent.run(
                    package_dir,
                    planning_context=planning_context,
                    transistor_rows=transistor_result.transistor_rows,
                    dry_run=args.dry_run,
                    prompt_path=transistor_completeness_dir / "transistor_completeness_prompt.txt",
                )
                write_transistor_completeness_result(
                    transistor_completeness_result,
                    transistor_completeness_dir / "transistor_completeness_agent_result.json",
                )
                transistor_result.transistor_rows = transistor_completeness_result.transistor_rows
                transistor_result.missing_questions = list(dict.fromkeys(
                    transistor_result.missing_questions + transistor_completeness_result.missing_questions
                ))
                write_transistor_agent_result(transistor_result, transistor_dir / "transistor_agent_result.json")
                write_transistor_csv(transistor_result, transistor_dir)
                paper_summary["stage_times"]["transistor_s"] = round(time.perf_counter() - transistor_started, 3)
                paper_summary["stage_times"]["transistor_completeness_s"] = round(
                    time.perf_counter() - completeness_started, 3
                )

                if args.transistor_only:
                    image_requests = _image_requests_by_stage({"transistor": transistor_result})
                    if args.skip_vision:
                        if args.verbose:
                            request_count = sum(len(items) for items in image_requests.values())
                            print(f"[{paper_id}] VisionAgent transistor skipped requests={request_count}", flush=True)
                        vision_result = None
                        vision_merge_summary = {
                            "applied": [],
                            "skipped": [],
                            "mode": "skip_vision",
                        }
                    else:
                        if args.verbose:
                            request_count = sum(len(items) for items in image_requests.values())
                            print(f"[{paper_id}] VisionAgent transistor requests={request_count}", flush=True)
                        vision_started = time.perf_counter()
                        assert vision_agent is not None
                        vision_result = vision_agent.run(
                            package_dir,
                            image_requests=_flatten_image_requests(image_requests),
                            dry_run=args.dry_run,
                            prompt_dir=vision_dir / "prompts",
                        )
                        write_vision_agent_result(vision_result, vision_dir / "vision_agent_result.json")
                        write_vision_observations_csv(vision_result, vision_dir)
                        paper_summary["stage_times"]["vision_s"] = round(time.perf_counter() - vision_started, 3)

                    paper_csv_dir.mkdir(parents=True, exist_ok=True)
                    for csv_path in [
                        metadata_dir / "metadata.csv",
                        planning_dir / "paper_screening.csv",
                        planning_dir / "circuit_transistor_inventory.csv",
                        stack_dir / "paper_stack.csv",
                        interlayer_dielectric_dir / "interlayer_dielectric.csv",
                        interlayer_dielectric_process_dir / "interlayer_dielectric_process.csv",
                        transistor_dir / "transistor.csv",
                    ]:
                        if csv_path.exists():
                            shutil.copy2(csv_path, paper_csv_dir / csv_path.name)

                    if vision_result is not None:
                        if (vision_dir / "vision_observations.csv").exists():
                            shutil.copy2(vision_dir / "vision_observations.csv", paper_csv_dir / "vision_observations.csv")
                        vision_merge_summary = apply_vision_observations_to_csv_dir(
                            paper_csv_dir,
                            vision_result.vision_observations,
                        )

                    paper_summary.update(
                        {
                            "status": "ok",
                            "elapsed_s": round(time.perf_counter() - paper_started, 3),
                            "rows": {
                                "metadata": len(metadata_result.metadata_rows),
                                "paper_stack": len(stack_result.paper_stack_rows),
                                "paper_screening": len(getattr(planning_result, "screening_rows", [])),
                                "planning": len(planning_result.inventory_rows),
                                "interlayer_dielectric": len(ild_result.interlayer_dielectric_rows),
                                "interlayer_dielectric_rejected": len(
                                    ild_judge_result.rejected_interlayer_dielectric_rows
                                ),
                                "interlayer_dielectric_process": len(
                                    ild_process_result.interlayer_dielectric_process_rows
                                ),
                                "transistor": len(transistor_result.transistor_rows),
                                "vision_observations": (
                                    len(vision_result.vision_observations) if vision_result is not None else 0
                                ),
                                "vision_unresolved": (
                                    len(vision_result.unresolved_requests) if vision_result is not None else 0
                                ),
                            },
                            "missing_questions": {
                                "paper_stack": stack_result.missing_questions,
                                "interlayer_dielectric": ild_result.missing_questions,
                                "ild_judge": ild_judge_result.missing_questions,
                                "interlayer_dielectric_process": ild_process_result.missing_questions,
                                "planning": planning_result.missing_questions,
                                "transistor": transistor_result.missing_questions,
                                "vision": vision_result.missing_questions if vision_result is not None else [],
                            },
                            "needs_images": any(image_requests.values()),
                            "image_requests": image_requests,
                            "skip_vision": args.skip_vision,
                            "markdown_only": args.markdown_only,
                            "transistor_only": True,
                            "vision_merge": vision_merge_summary,
                        }
                    )
                    if args.verbose:
                        print(
                            f"[{paper_id}] transistor_only ok rows={paper_summary['rows']} "
                            f"elapsed={paper_summary['elapsed_s']}s",
                            flush=True,
                        )
                    continue

                def run_transistor_process_stage() -> tuple[Any, float]:
                    if args.verbose:
                        print(f"[{paper_id}] DirectTransistorProcessAgent", flush=True)
                    stage_started = time.perf_counter()
                    stage_result = direct_transistor_process_agent.run(
                        package_dir,
                        transistor_rows=transistor_result.transistor_rows,
                        dry_run=args.dry_run,
                        prompt_path=transistor_process_dir / "transistor_process_prompt.txt",
                    )
                    write_direct_transistor_process_result(
                        stage_result,
                        transistor_process_dir / "transistor_process_agent_result.json",
                    )
                    write_direct_transistor_process_csv(stage_result, transistor_process_dir)
                    return stage_result, round(time.perf_counter() - stage_started, 3)

                def run_transistor_performance_stage() -> tuple[Any, float]:
                    if args.verbose:
                        print(f"[{paper_id}] TransistorPerformanceAgent", flush=True)
                    stage_started = time.perf_counter()
                    stage_result = transistor_performance_agent.run(
                        package_dir,
                        transistor_rows=transistor_result.transistor_rows,
                        transistor_context_path=transistor_dir / "transistor_agent_result.json",
                        dry_run=args.dry_run,
                        prompt_path=transistor_performance_dir / "transistor_performance_prompt.txt",
                    )
                    write_transistor_performance_agent_result(
                        stage_result,
                        transistor_performance_dir / "transistor_performance_agent_result.json",
                    )
                    write_transistor_performance_csv(stage_result, transistor_performance_dir)
                    return stage_result, round(time.perf_counter() - stage_started, 3)

                def run_circuit_stage() -> tuple[Any, float]:
                    if args.verbose:
                        print(f"[{paper_id}] CircuitAgent", flush=True)
                    stage_started = time.perf_counter()
                    stage_result = circuit_agent.run(
                        package_dir,
                        planning_context=planning_context,
                        planning_context_path=planning_dir / "planning_agent_result.json",
                        transistor_rows=transistor_result.transistor_rows,
                        transistor_context_path=transistor_dir / "transistor_agent_result.json",
                        dry_run=args.dry_run,
                        prompt_path=circuit_dir / "circuit_prompt.txt",
                    )
                    write_circuit_agent_result(stage_result, circuit_dir / "circuit_agent_result.json")
                    write_circuit_csv(stage_result, circuit_dir)
                    return stage_result, round(time.perf_counter() - stage_started, 3)

                transistor_process_result, paper_summary["stage_times"]["transistor_process_s"] = (
                    run_transistor_process_stage()
                )
                transistor_performance_result, paper_summary["stage_times"]["transistor_performance_s"] = (
                    run_transistor_performance_stage()
                )
                circuit_result, paper_summary["stage_times"]["circuit_s"] = run_circuit_stage()

                write_circuit_agent_result(
                    circuit_result,
                    circuit_dir / "circuit_agent_initial_result.json",
                )
                if args.verbose:
                    print(f"[{paper_id}] CircuitTransistorLinkAgent", flush=True)
                circuit_link_started = time.perf_counter()
                circuit_link_result = circuit_link_agent.run(
                    package_dir,
                    planning_context=planning_context,
                    transistor_rows=transistor_result.transistor_rows,
                    circuit_rows=circuit_result.circuit_rows,
                    dry_run=args.dry_run,
                    prompt_path=circuit_link_dir / "circuit_link_prompt.txt",
                )
                write_circuit_link_result(
                    circuit_link_result,
                    circuit_link_dir / "circuit_link_agent_result.json",
                )
                circuit_result.circuit_rows = circuit_link_result.circuit_rows
                circuit_result.missing_questions = list(dict.fromkeys(
                    circuit_result.missing_questions + circuit_link_result.missing_questions
                ))
                write_circuit_agent_result(circuit_result, circuit_dir / "circuit_agent_result.json")
                write_circuit_csv(circuit_result, circuit_dir)
                paper_summary["stage_times"]["circuit_link_s"] = round(
                    time.perf_counter() - circuit_link_started, 3
                )

                if args.verbose:
                    print(f"[{paper_id}] CircuitPerformanceAgent", flush=True)
                circuit_performance_started = time.perf_counter()
                circuit_performance_result = circuit_performance_agent.run(
                    package_dir,
                    circuit_rows=circuit_result.circuit_rows,
                    circuit_context_path=circuit_dir / "circuit_agent_result.json",
                    dry_run=args.dry_run,
                    prompt_path=circuit_performance_dir / "circuit_performance_prompt.txt",
                )
                write_circuit_performance_agent_result(
                    circuit_performance_result,
                    circuit_performance_dir / "circuit_performance_agent_result.json",
                )
                write_circuit_performance_csv(circuit_performance_result, circuit_performance_dir)
                paper_summary["stage_times"]["circuit_performance_s"] = round(
                    time.perf_counter() - circuit_performance_started,
                    3,
                )

                image_requests = _image_requests_by_stage(
                    {
                        "planning": planning_result,
                        "paper_stack": stack_result,
                        "interlayer_dielectric": ild_result,
                        "interlayer_dielectric_process": ild_process_result,
                        "transistor": transistor_result,
                        "transistor_process": transistor_process_result,
                        "transistor_performance": transistor_performance_result,
                        "circuit": circuit_result,
                        "circuit_performance": circuit_performance_result,
                    }
                )

                if args.skip_vision:
                    if args.verbose:
                        request_count = sum(len(items) for items in image_requests.values())
                        print(f"[{paper_id}] VisionAgent skipped requests={request_count}", flush=True)
                    vision_result = None
                    vision_merge_summary = {
                        "applied": [],
                        "skipped": [],
                        "mode": "skip_vision",
                    }
                else:
                    if args.verbose:
                        request_count = sum(len(items) for items in image_requests.values())
                        print(f"[{paper_id}] VisionAgent requests={request_count}", flush=True)
                    vision_started = time.perf_counter()
                    assert vision_agent is not None
                    vision_result = vision_agent.run(
                        package_dir,
                        image_requests=_flatten_image_requests(image_requests),
                        dry_run=args.dry_run,
                        prompt_dir=vision_dir / "prompts",
                    )
                    write_vision_agent_result(vision_result, vision_dir / "vision_agent_result.json")
                    write_vision_observations_csv(vision_result, vision_dir)
                    paper_summary["stage_times"]["vision_s"] = round(time.perf_counter() - vision_started, 3)

                paper_csv_dir.mkdir(parents=True, exist_ok=True)
                for csv_path in [
                    metadata_dir / "metadata.csv",
                    planning_dir / "paper_screening.csv",
                    planning_dir / "circuit_transistor_inventory.csv",
                    stack_dir / "paper_stack.csv",
                    interlayer_dielectric_dir / "interlayer_dielectric.csv",
                    interlayer_dielectric_process_dir / "interlayer_dielectric_process.csv",
                    transistor_dir / "transistor.csv",
                    transistor_process_dir / "transistor_process.csv",
                    transistor_performance_dir / "transistor_performance.csv",
                    circuit_dir / "circuit.csv",
                    circuit_performance_dir / "circuit_performance.csv",
                ]:
                    if csv_path.exists():
                        shutil.copy2(csv_path, paper_csv_dir / csv_path.name)

                if vision_result is not None:
                    if (vision_dir / "vision_observations.csv").exists():
                        shutil.copy2(vision_dir / "vision_observations.csv", paper_csv_dir / "vision_observations.csv")
                    vision_merge_summary = apply_vision_observations_to_csv_dir(
                        paper_csv_dir,
                        vision_result.vision_observations,
                    )

                circuit_link_sanitize_summary = sanitize_circuit_csv_links(
                    paper_csv_dir / "circuit.csv",
                    read_transistor_labels_csv(paper_csv_dir / "transistor.csv"),
                )

                paper_summary.update(
                    {
                        "status": "ok",
                        "elapsed_s": round(time.perf_counter() - paper_started, 3),
                        "rows": {
                            "metadata": len(metadata_result.metadata_rows),
                            "paper_stack": len(stack_result.paper_stack_rows),
                            "paper_screening": len(getattr(planning_result, "screening_rows", [])),
                            "interlayer_dielectric": len(ild_result.interlayer_dielectric_rows),
                            "interlayer_dielectric_rejected": len(
                                ild_judge_result.rejected_interlayer_dielectric_rows
                            ),
                            "interlayer_dielectric_process": len(
                                ild_process_result.interlayer_dielectric_process_rows
                            ),
                            "planning": len(planning_result.inventory_rows),
                            "transistor": len(transistor_result.transistor_rows),
                            "transistor_process": len(transistor_process_result.transistor_process_rows),
                            "transistor_performance": len(transistor_performance_result.transistor_performance_rows),
                            "circuit": len(circuit_result.circuit_rows),
                            "circuit_performance": len(circuit_performance_result.circuit_performance_rows),
                            "vision_observations": len(vision_result.vision_observations) if vision_result is not None else 0,
                            "vision_unresolved": len(vision_result.unresolved_requests) if vision_result is not None else 0,
                        },
                        "missing_questions": {
                            "paper_stack": stack_result.missing_questions,
                            "interlayer_dielectric": ild_result.missing_questions,
                            "ild_judge": ild_judge_result.missing_questions,
                            "interlayer_dielectric_process": ild_process_result.missing_questions,
                            "planning": planning_result.missing_questions,
                            "transistor": transistor_result.missing_questions,
                            "transistor_process": transistor_process_result.missing_questions,
                            "transistor_performance": transistor_performance_result.missing_questions,
                            "circuit": circuit_result.missing_questions,
                            "circuit_performance": circuit_performance_result.missing_questions,
                            "vision": vision_result.missing_questions if vision_result is not None else [],
                        },
                        "needs_images": any(image_requests.values()),
                        "image_requests": image_requests,
                        "skip_vision": args.skip_vision,
                        "markdown_only": args.markdown_only,
                        "vision_merge": vision_merge_summary,
                        "circuit_link_sanitize": circuit_link_sanitize_summary,
                    }
                )
                if args.verbose:
                    print(
                        f"[{paper_id}] ok rows={paper_summary['rows']} "
                        f"elapsed={paper_summary['elapsed_s']}s",
                        flush=True,
                    )
            except Exception as exc:
                paper_summary.update(
                    {
                        "status": "error",
                        "elapsed_s": round(time.perf_counter() - paper_started, 3),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(f"[{paper_id}] ERROR {paper_summary['error']}", file=sys.stderr, flush=True)
                if not args.continue_on_error:
                    raise
            finally:
                _write_batch_summary(output_dir, pdf_dir, paper_ids, started, results, llm)
    finally:
        if llm is not None:
            llm.close()
        _write_batch_summary(output_dir, pdf_dir, paper_ids, started, results, llm)

    print((output_dir / "batch_summary.json").read_text(encoding="utf-8"))
    return 0


def _write_batch_summary(
    output_dir: Path,
    pdf_dir: Path,
    paper_ids: list[str],
    started: float,
    results: list[dict[str, Any]],
    llm: Any | None,
) -> None:
    summary = {
        "output_dir": str(output_dir),
        "pdf_dir": str(pdf_dir),
        "paper_ids": paper_ids,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "results": results,
        "llm_stats": llm.stats() if llm is not None and hasattr(llm, "stats") else None,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _image_requests_by_stage(stage_results: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    performance_stages = {"transistor_performance", "circuit_performance"}
    performance_tables = {"transistor_performance", "circuit_performance"}
    requests: dict[str, list[dict[str, str]]] = {}
    for stage, result in stage_results.items():
        if stage in performance_stages:
            requests[stage] = []
            continue
        data = result.to_dict() if hasattr(result, "to_dict") else {}
        stage_requests = data.get("image_requests", [])
        if not isinstance(stage_requests, list):
            requests[stage] = []
            continue
        requests[stage] = [
            request
            for request in stage_requests
            if str(request.get("table", "")).strip() not in performance_tables
        ]
    return requests


def _flatten_image_requests(image_requests: dict[str, list[dict[str, str]]]) -> list[dict[str, str]]:
    flattened: list[dict[str, str]] = []
    for stage, requests in image_requests.items():
        for request in requests:
            item = dict(request)
            item.setdefault("stage", stage)
            flattened.append(item)
    return flattened


def _dedupe_strings(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value).strip().split())
        if not text or text in seen:
            continue
        seen.add(text)
        deduped.append(text)
    return deduped


if __name__ == "__main__":
    raise SystemExit(main())
