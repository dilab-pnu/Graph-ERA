"""Run one investigation against the M3D literature graph."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("benchmark", "planning"), default="benchmark")
    question = parser.add_mutually_exclusive_group(required=True)
    question.add_argument("--id", help="Item in questions/<profile>.jsonl.")
    question.add_argument("--question", help="A new question; no reference answer is used.")
    parser.add_argument("--model", required=True, type=Path, help="Local generation tokenizer/checkpoint.")
    parser.add_argument("--embedding-model", required=True, type=Path, help="Local Nemotron embedding checkpoint.")
    parser.add_argument("--served-model", required=True, help="Model name reported by the vLLM server.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--output", required=True, type=Path, help="New directory for this question.")
    parser.add_argument("--cache", type=Path, default=Path(".cache/m3d"), help="Parent of per-profile embedding caches.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom generation-tokenizer code from the supplied local checkpoint.")
    return parser.parse_args()


def select_question(profile, question_id, text):
    if text is not None:
        if not text.strip():
            raise ValueError("Question cannot be blank.")
        return {"question_id": "custom", "question": text}
    path = ROOT / "questions" / (profile + ".jsonl")
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        item = json.loads(line)
        if item["question_id"] == question_id:
            return item
    raise ValueError(f"{question_id!r} not found in {path.name}.")


def controller_arguments(args, item, settings):
    flags = {
        "--model": args.model.resolve(), "--embedding-model": args.embedding_model.resolve(),
        "--served-model-name": args.served_model, "--vllm-base-url": args.url,
        "--kg-release": ROOT / "graph" / args.profile, "--output-dir": args.output,
        "--questions": args.output / "question.jsonl", "--question-id": item["question_id"],
        "--embedding-cache-dir": args.cache / args.profile,
        "--seed": settings["seed"], "--seed-fusion": "normalized_combsum",
        "--seed-retrieval-backend": "dense_embedding", "--embedding-device": "cpu",
        "--embedding-batch-size": 1, "--embedding-max-length": 512,
        "--max-controller-steps": settings["max_controller_actions"],
        "--max-seed-nodes": settings["max_seed_nodes"], "--candidate-display-limit": settings["candidate_page_size"],
        "--path-batch-limit": settings["path_page_size"], "--controller-state-token-budget": settings["controller_state_token_budget"],
        "--request-timeout": 1800,
    }
    for stage in ("planner", "controller", "answer", "verifier"):
        flags[f"--{stage}-max-new-tokens"] = settings["output_tokens_per_call"]
    result = [part for key, value in flags.items() for part in (key, str(value))]
    return result + ["--log-llm-calls"] + (["--trust-remote-code"] if args.trust_remote_code else [])


def main():
    args = arguments()
    try:
        item = select_question(args.profile, args.id, args.question)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    for path in (args.model, args.embedding_model):
        if not path.is_dir():
            raise SystemExit(f"Local checkpoint directory not found: {path}")
    profile_dir = ROOT / "graphrag" / args.profile
    settings = json.loads((profile_dir / "settings.json").read_text(encoding="utf-8"))
    sys.path[:0] = [str(profile_dir), str(profile_dir.parent)]
    from budget_client import limited_client_class
    import run_m3d_agentic_graphrag as controller

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "question.jsonl").write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
    controller.VLLMClient = limited_client_class(controller.VLLMClient, settings)
    sys.argv = [controller.__file__, *controller_arguments(args, item, settings)]
    controller.main()


if __name__ == "__main__":
    main()
