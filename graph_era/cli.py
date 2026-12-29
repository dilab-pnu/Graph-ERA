"""Build, index, query and replay investigations with Graph-ERA."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys

from . import __version__
from .agent import replay
from .ask import run
from .graph import Graph, build, dump
from .importers import records
from .runtime import WORKERS
from .search import Encoder, Search, index


def parser():
    cli = argparse.ArgumentParser(prog="graph-era", description=__doc__)
    cli.add_argument("--version", action="version", version="Graph-ERA " + __version__)
    commands = cli.add_subparsers(dest="mode", required=True)
    ingest = commands.add_parser("build", help="Create a SQLite snapshot from JSON, JSONL or CSV")
    ingest.add_argument("input", type=Path)
    ingest.add_argument("db", type=Path, help="New SQLite file")
    profile = ingest.add_mutually_exclusive_group()
    profile.add_argument("--dictionary", type=Path, help="Custom fields and units (JSON)")
    profile.add_argument("--profile", choices=["m3d"], help="Use the supplied M3D dictionary")
    ingest.add_argument("--mapping", type=Path, help="Relation map for an adjacency database")
    ingest.add_argument("--scope", default="provided snapshot")

    embed = commands.add_parser("index", help="Embed a snapshot with Nemotron")
    ask = commands.add_parser("ask", help="Investigate a question or batch with a local model")
    audit = commands.add_parser("replay", help="Recheck a journal against its snapshot and index")
    for sub in (embed, audit):
        sub.add_argument("db", type=Path, help="Graph snapshot")
        sub.add_argument("index", type=Path, help="Dense index directory")
    audit.add_argument("log", type=Path, help="Question journal (.jsonl)")
    for sub in (embed, ask, audit):
        sub.add_argument("--checkpoint", default=os.getenv("GRAPH_ERA_ENCODER"),
                         help="Local Nemotron directory (default: GRAPH_ERA_ENCODER)")
    ask.add_argument("--db", type=Path, required=True, help="Graph snapshot")
    ask.add_argument("--index", type=Path, required=True, help="Matching dense index")
    ask.add_argument("--output", type=Path, required=True, help="New directory for results and logs")
    ask.add_argument("--workers", type=int, default=WORKERS, help=f"Concurrent questions (1 to {WORKERS})")
    ask.add_argument("--port", default=8000, type=int, help="Loopback vLLM port (default: 8000)")
    ask.add_argument("--output-instruction", help="Optional answer-only formatting instruction")
    prompt = ask.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--question", help="One research question")
    prompt.add_argument("--questions", type=Path, help="JSON array of question strings")
    backend = ask.add_mutually_exclusive_group(required=True)
    backend.add_argument("--weights", type=Path, help="Start vLLM with Qwen weights and MTP")
    backend.add_argument("--served-model", help="Use this alias on a running local vLLM server")
    return cli


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path else None


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.mode == "build":
            if args.profile == "m3d":
                from .profiles.m3d import dictionary
                metadata = dictionary()
            else:
                metadata = load(args.dictionary)
            rows = records(args.input, load(args.mapping))
            print(build(args.db, rows, dictionary=metadata, scope=args.scope))
            return 0
        if not args.checkpoint:
            cli.error("Set GRAPH_ERA_ENCODER or pass --checkpoint for Nemotron BF16.")
        if args.mode == "ask":
            if args.weights and sys.platform != "linux":
                cli.error("Managed vLLM requires Linux. Use --served-model for an existing server.")
            return run(args)
        with closing(Graph(args.db)) as graph:
            encoder = Encoder(args.checkpoint)
            if args.mode == "index":
                index(graph, encoder, args.index)
            else:
                print(dump(replay(args.log, graph, Search(graph, encoder, args.index))))
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        cli.error(str(error))
