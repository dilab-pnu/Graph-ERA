"""Run one model on a blind question bank using the study's local vLLM profile."""

import argparse
import json
import os
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from graph_era import Graph, GraphERA, mtp, replay
from graph_era.ask import server
from graph_era.graph import dump, file_hash, key, require
from graph_era.runtime import MODEL, WORKERS, LocalModel, command, metrics, save, scrape
from graph_era.search import Encoder, Search

from . import catalogue, controls, mag, rag, upstream, wire
from .projection import project

EXACT = (
    "For the final answer give just the requested exact values, names or titles, not IDs. "
    "Separate multiple items with comma and space. Do not add punctuation."
)


def make_trial(args, encoder, url, work, manifest):
    m3d = args.dataset == "m3d"
    method = args.method
    if method in ("static", "vector"):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(args.tokenizer))
        tok.no_truncation()
        tok.no_padding()
        source = args.graph
        if method == "static":
            files = ("nodes.csv", "relationships.csv", "provenance/node_origins.csv")
            manifest["graph"] = {k: file_hash(source / k) for k in files}
        else:
            manifest["pages"] = file_hash(source)
        manifest["tokenizer"] = file_hash(args.tokenizer)
        index = rag.prepare(method, source, encoder.model)
        # Preserve the study's serial retrieval and parallel, independent decoding.
        for i, question in enumerate(manifest["questions"].values()):
            messages, trace = rag.prompt(index, question, tok)
            save(work / f"{i}.json", {"messages": messages, "tokens": trace["content_tokens"]})
            save(args.output / f"{i:04}.evidence.json", trace)

        def single(i, question):
            request = json.loads((work / f"{i}.json").read_bytes())
            stats = {"seed": 17}
            text = wire.generate(url, request["messages"], stats, None)
            require(text.strip() and stats.get("usage"), "Missing text or token counts")
            require(
                stats["usage"]["prompt_tokens"] + 32 >= request["tokens"], "Possible truncation"
            )
            return {"status": "answered", "model_answer": text, "stats": stats}

        return single

    if m3d:
        with closing(Graph(args.graph)) as graph:
            search = Search(graph, encoder, args.index)
            manifest.update(graph=graph.version, index=search.digest)
            if method in upstream.REPOS:
                raw, schema, info = project(graph.db)
                manifest["projection"] = info
                stage = work / "graph.json"
                stage.write_bytes(raw)
                (table,) = [(ids, m) for label, ids, m in search.tables if label == "record"]
                kwargs = {"schema": schema, "table": table}

        def view():
            return Graph(args.graph)
    else:
        spec = catalogue.validate(args.index, encoder, args.graph)
        manifest.update(graph=spec["identity"]["corpus"], index=key(spec))
        if method in upstream.REPOS:
            stage = args.graph
            kwargs = {"folder": args.index}
        else:
            raw_graph = mag.Records(args.index / "graph.db")
            names = mag.labels(raw_graph)

            def view():
                return mag.Projection(raw_graph, names, spec)

            first = view()
            search = mag.Retrieval(first, args.index, spec, encoder)
            manifest.update(projection=first.version)

    if method in upstream.REPOS:
        from types import SimpleNamespace

        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        manifest["tokenizer"] = file_hash(args.tokenizer)
        kwargs["tokenizer"] = SimpleNamespace(
            encode=lambda s: tokenizer.encode(s, add_special_tokens=False).ids
        )
        manifest["upstream"] = upstream.REPOS[method][0]
        modules = upstream.load(method, args.checkout, work)
        agent = controls.bind(method, url, stage, encoder, modules, **kwargs)
        controls.instrument(agent)

        def control(i, question):
            return controls.trial(agent, question, args.output / f"{i:04}.trace.json")

        return control

    instruction = None if m3d else EXACT
    manifest["output_instruction"] = instruction

    def investigate(i, question):
        log = args.output / f"{i:04}.jsonl"
        model = LocalModel(url + "/v1", MODEL, seed=17, high=True)
        graph = view()
        try:
            result = GraphERA(
                question, graph, search, model, log, output_instruction=instruction
            ).run()
            save(args.output / f"{i:04}.answer.json", result)
            require(dump(replay(log, graph, search)) == dump(result), "Journal replay mismatch")
            return {
                "status": result["status"],
                "reason": result["reason"],
                "model_answer": result["answer"],
                "calls": len(model.trace),
                "replay": True,
            }
        finally:
            if m3d:
                graph.close()

    return investigate


def probe(url, out, pool):
    """Check real concurrent decode and MTP using unrelated synthetic prompts."""

    def choose(i):
        options = list("ABCDEF")
        values = {k: [9 if j == i else 1, 2] for j, k in enumerate(options)}
        model = LocalModel(url + "/v1", MODEL, seed=17, high=True)
        choice = model.choose(
            "check", "Choose the identifier with the largest sum.", values, options
        )
        require(
            choice == options[i] and model.trace[-1].get("reasoning_chars"), "Qwen probe failed"
        )

    start = scrape(url)
    list(pool.map(choose, range(WORKERS)))
    before = metrics(start)
    for _ in range(12):
        end = scrape(url)
        stats = mtp.counters(end) - mtp.counters(start)
        after = metrics(end)
        steps = after["count"] - before["count"]
        tokens = after["sum"] - before["sum"]
        if stats["accepted"] and tokens > steps > 0:
            break
        time.sleep(1)
    save(out / "probe.json", {"mtp": dict(stats), "steps": steps, "tokens": tokens})
    mtp.validate(stats, True)
    require(tokens > steps > 0, "No concurrent CUDA graph decode")


def bank(path):
    def unique(items):
        mapping = dict(items)
        require(len(items) == len(mapping), "Duplicate question IDs")
        return mapping

    prompts = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(
        isinstance(prompts, dict)
        and prompts
        and all(i.strip() and isinstance(q, str) and q.strip() for i, q in prompts.items()),
        "Expected an object mapping IDs to nonempty questions only",
    )
    return prompts


def run(args):
    questions = bank(args.questions)
    if args.limit:
        questions = dict(list(questions.items())[: args.limit])
    args.output.mkdir(parents=True, exist_ok=False)
    cmd = mtp.enable(command(args.weights.resolve(), args.port))
    url = f"http://127.0.0.1:{args.port}"
    encoder = Encoder(args.encoder)
    manifest = {
        "method": args.method,
        "dataset": args.dataset,
        "questions": questions,
        "order": list(questions),
        "model": MODEL,
        "encoder": encoder.identity,
        "server": cmd,
        "workers": WORKERS,
        "initial_seed": 17,
        "sources": {
            p.relative_to(Path(__file__).resolve().parents[1]).as_posix(): file_hash(p)
            for package in ("benchmarks", "graph_era")
            for p in (Path(__file__).resolve().parents[1] / package).rglob("*.py")
        },
    }
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        trial = make_trial(args, encoder, url, Path(tmp), manifest)
        save(args.output / "manifest.json", manifest)

        def one(entry):
            i, (qid, question) = entry
            start = time.monotonic()
            try:
                result = trial(i, question)
            except Exception:  # noqa: BLE001 - keep per-question failures in the denominator
                result = {
                    "status": "execution_or_audit_error",
                    "model_answer": "",
                    "error": traceback.format_exc(),
                }
                print(result["error"], flush=True)
            result.update(qid=qid, seconds=time.monotonic() - start)
            save(args.output / f"{i:04}.result.json", result)
            print(qid, result["status"], flush=True)
            return result["status"]

        entries = list(enumerate(questions.items()))
        with server(cmd, url, args.output), ThreadPoolExecutor(WORKERS) as pool:
            probe(url, args.output, pool)
            statuses = list(pool.map(one, entries[:WORKERS]))
            save(args.output / "pilot.json", statuses)
            require(
                not {"execution_or_audit_error", "interrupted"}.intersection(statuses),
                "Inspect pilot before running the remaining questions",
            )
            statuses.extend(pool.map(one, entries[WORKERS:]))
            save(args.output / "summary.json", statuses)
            require("execution_or_audit_error" not in statuses, "Inspect execution failures")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["grbench", "m3d"])
    cli.add_argument("method", choices=["era", "cot", "counselor", "static", "vector"])
    cli.add_argument("questions", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--graph", type=Path, required=True)
    cli.add_argument("--index", type=Path)
    cli.add_argument("--checkout", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    cli.add_argument("--encoder", type=Path, default=os.getenv("GRAPH_ERA_ENCODER"))
    cli.add_argument("--weights", type=Path, default=os.getenv("GRAPH_ERA_GENERATOR"))
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    if not args.encoder or not args.weights or not args.weights.is_dir() or not args.graph.exists():
        cli.error("Supply the graph, Nemotron encoder and local Qwen weights")
    if args.method in upstream.REPOS and not args.checkout:
        cli.error("Supply --checkout for the selected upstream method")
    if args.method != "era" and not args.tokenizer:
        compat = args.weights / "tokenizer-compat" / "tokenizer.json"
        args.tokenizer = compat if compat.exists() else args.weights / "tokenizer.json"
        if not args.tokenizer.is_file():
            cli.error("Supply --tokenizer pointing to the Qwen tokenizer.json")
    if args.method in ("static", "vector"):
        if args.dataset != "m3d" or not args.tokenizer:
            cli.error("Static and vector controls require M3D and --tokenizer")
    elif not args.index:
        cli.error("Supply --index for this method")
    if args.limit is not None and args.limit < 1:
        cli.error("--limit must be positive")
    run(args)
