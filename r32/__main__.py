"""Create a snapshot, embed it, then run independent questions on the study profile."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.error
import urllib.request

from .agent import Agent, replay
from .graph import Graph, build, key, require, file_hash, dump
from .importers import records
from .runtime import LocalModel, MODEL, WORKERS, command, save, verification
from .search import Encoder, Search, index


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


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


def evaluate(a, g, search):
    questions = load(a.questions)
    require(
        isinstance(questions, list)
        and questions
        and all(isinstance(q, str) and q.strip() for q in questions),
        "Supply a list of questions without answers",
    )
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    url = "http://127.0.0.1:" + str(a.port)
    cmd = command(a.weights, a.port)
    save(
        out / "manifest.json",
        dict(
            graph=g.version,
            index=search.digest,
            server=cmd,
            seed=17,
            temperature=0,
            reasoning="high",
            questions=key(questions),
            sources={p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
        ),
    )

    def one(pair):
        number, q = pair
        with closing(Graph(g.path)) as private:
            require(private.version == g.version, "Snapshot changed")
            m = LocalModel(url + "/v1", MODEL, seed=17, high=True)
            log = out / f"{number}.jsonl"
            answer = Agent(q, private, search, m, log).run()
            save(out / f"{number}.json", answer)
            require(dump(replay(log, private, search)) == dump(answer), "Replay failed")
            print(number, answer["status"], flush=True)
            return answer["status"]

    with server(cmd, url, out):
        verification(url, MODEL, out, g.path, search)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            statuses = list(pool.map(one, enumerate(questions)))
    save(out / "summary.json", dict(statuses=statuses))


def main():
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="mode", required=True)
    ingest = commands.add_parser("build")
    ingest.add_argument("input")
    ingest.add_argument("db")
    profile = ingest.add_mutually_exclusive_group()
    profile.add_argument("--dictionary")
    profile.add_argument("--profile", choices=["m3d"])
    ingest.add_argument("--mapping")
    ingest.add_argument("--scope", default="provided snapshot")
    for task in ["index", "run", "replay"]:
        sub = commands.add_parser(task)
        sub.add_argument("db")
        sub.add_argument("index")
        sub.add_argument("--checkpoint", default=os.getenv("DESIGNRAG_EMBEDDINGS"))
        if task == "run":
            sub.add_argument("questions")
            sub.add_argument("output")
            sub.add_argument("--weights", required=True, type=Path)
            sub.add_argument("--port", default=40917, type=int)
        elif task == "replay":
            sub.add_argument("log")
    a = cli.parse_args()
    if a.mode == "build":
        if a.profile:
            from profiles.m3d import dictionary
            metadata = dictionary()
        else:
            metadata = load(a.dictionary) if a.dictionary else None
        print(
            build(
                a.db,
                records(a.input, load(a.mapping) if a.mapping else None),
                dictionary=metadata,
                scope=a.scope,
            )
        )
        return
    if not a.checkpoint:
        cli.error("Pinned Nemotron BF16 checkpoint required: set DESIGNRAG_EMBEDDINGS")
    with closing(Graph(a.db)) as g:
        enc = Encoder(a.checkpoint)
        if a.mode == "index":
            return index(g, enc, a.index)
        search = Search(g, enc, a.index)
        if a.mode == "replay":
            print(dump(replay(a.log, g, search)))
        else:
            evaluate(a, g, search)


if __name__ == "__main__":
    main()
