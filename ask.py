"""Graph-ERA: run a single investigation or a batch against an indexed snapshot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from pathlib import Path
import json
import os
import sys

import mtp
from r32.__main__ import server
from r32.agent import Agent, replay
from r32.graph import Graph, dump, file_hash, key, require
from r32.runtime import MODEL, WORKERS, LocalModel, command, save, scrape, verification
from r32.search import Encoder, Search


def inputs(args):
    if args.question is not None:
        questions = [args.question]
    else:
        questions = json.loads(args.questions.read_text(encoding="utf-8-sig"))
    require(isinstance(questions, list) and questions
            and all(isinstance(q, str) and q.strip() for q in questions),
            "Use a non-empty JSON array of question strings, without answers.")
    return questions


def investigate(number, question, graph, search, url, model, output, instruction):
    prefix = f"{number:04d}"
    path = output / (prefix + ".jsonl")
    with closing(Graph(graph.path)) as private:
        require(private.version == graph.version, "Graph changed during the run.")
        client = LocalModel(url, model, seed=17, high=True)
        result = Agent(question, private, search, client, path,
                       output_instruction=instruction).run()
        save(output / (prefix + ".json"), result)
        require(dump(replay(path, private, search)) == dump(result), "Journal replay mismatch.")
    print(prefix, result["status"], result.get("resolution", ""), result.get("reason", ""),
          flush=True)
    return result["status"]


def run(args):
    questions = inputs(args)
    require(1 <= args.workers <= WORKERS, "Choose between 1 and 6 workers.")
    require(args.checkpoint, "Set EMBEDDING_CHECKPOINT or pass --checkpoint.")
    require(not args.output.exists(), "Use a new --output directory.")
    local = args.weights is not None
    url = f"http://127.0.0.1:{args.port}"
    model = MODEL if local else args.served_model
    if not local:
        LocalModel(url + "/v1", model, seed=17, high=True)
    cmd = mtp.enable(command(args.weights, args.port)) if local else None
    if local:
        require(args.weights.is_dir(), "Expected a local Qwen model directory.")
    with closing(Graph(args.db)) as graph:
        search = Search(graph, Encoder(args.checkpoint), args.index)
        out = args.output
        out.mkdir(parents=True, exist_ok=False)
        save(out / "manifest.json", dict(
            graph=graph.version, index=search.digest, model=model, server=cmd,
            workers=args.workers, seed=17, temperature=0, reasoning="high",
            questions=key(questions), output_instruction=args.output_instruction,
            sources={p.name: file_hash(p) for p in Path(__file__).with_name("r32").glob("*.py")},
        ))
        def one(pair):
            return investigate(*pair, graph, search, url + "/v1", model,
                               out, args.output_instruction)

        with server(cmd, url, out) if local else nullcontext():
            if local:
                start = mtp.counters(scrape(url))
                verification(url, model, out, graph.path, search)
                stats = mtp.counters(scrape(url)) - start
                save(out / "mtp_probe.json", dict(stats))
                mtp.validate(stats, True)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                states = list(pool.map(one, enumerate(questions, start=1)))
        save(out / "summary.json", dict(statuses=states))
        if len(states) == 1:
            print(json.loads((out / "0001.json").read_bytes())["answer"])
        return int("interrupted" in states)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", type=Path, required=True)
    cli.add_argument("--index", type=Path, required=True)
    cli.add_argument("--checkpoint", default=os.getenv("EMBEDDING_CHECKPOINT"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=WORKERS)
    cli.add_argument("--port", default=8000, type=int)
    cli.add_argument("--output-instruction", help="Optional answer-only formatting instruction")
    prompt = cli.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--question")
    prompt.add_argument("--questions", type=Path)
    backend = cli.add_mutually_exclusive_group(required=True)
    backend.add_argument("--weights", type=Path, help="Start and verify the Qwen vLLM + MTP server")
    backend.add_argument("--served-model", help="Use an existing loopback vLLM server instead")
    args = cli.parse_args()
    if args.weights and sys.platform != "linux":
        cli.error("Managed vLLM requires Linux. Use --served-model for an existing server.")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
