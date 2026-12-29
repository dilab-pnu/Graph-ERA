"""Run an investigation or batch with Graph-ERA and a local vLLM server."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

from . import mtp
from .agent import GraphERA, replay
from .graph import Graph, dump, file_hash, key, require
from .runtime import MODEL, WORKERS, LocalModel, command, save, scrape, verification
from .search import Encoder, Search


@contextmanager
def server(cmd, url, out):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with (out / "vllm.log").open("x", encoding="utf8") as f:
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while proc.poll() is None:
                try:
                    with client.open(url + "/v1/models", timeout=5) as response:
                        models = json.load(response)["data"]
                except OSError:
                    time.sleep(3)
                    continue
                require(
                    any(
                        m["id"] == MODEL and m["max_model_len"] == 262144
                        for m in models
                    ),
                    "Wrong vLLM server",
                )
                yield
                return
            raise RuntimeError("vLLM stopped before readiness; see vllm.log")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()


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
        result = GraphERA(question, private, search, client, path,
                          output_instruction=instruction).run()
        save(output / (prefix + ".json"), result)
        require(dump(replay(path, private, search)) == dump(result), "Journal replay mismatch.")
    print(prefix, result["status"], result.get("resolution", ""), result.get("reason", ""),
          flush=True)
    return result["status"]


def run(args):
    questions = inputs(args)
    require(1 <= args.workers <= WORKERS, "Choose between 1 and 6 workers.")
    require(args.checkpoint, "Set GRAPH_ERA_ENCODER or pass --checkpoint.")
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
            sources={p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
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
