"""Smoke-test an upstream controller with a scripted model, without GPU or downloads."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from graph_era.graph import Graph

from . import catalogue, qwen, upstream, wire
from .controls import bind, instrument, trial
from .projection import project


def smoke(method, graph, schema, ids, mat, dest, modules):
    """Offline interface fixture only; never used for GPU answers."""
    from unittest.mock import patch

    paper = graph["Paper_nodes"]
    nid = next(i for i, row in paper.items() if len(row["neighbors"]["REPORTS"]) == 1)
    pos = list(map(str, ids)).index(nid)
    query = SimpleNamespace(encode=lambda texts, query: mat[pos : pos + 1])
    template = bind(
        method,
        "offline",
        dest / "graph.json",
        query,
        modules,
        tokenizer=SimpleNamespace(encode=str.split),
        schema=schema,
        table=(ids, mat),
    )
    instrument(template)
    if method == "cot":
        scripted = [
            "Find paper",
            "RetrieveNode[fixture]",
            "Inspect",
            f"NodeFeature[{nid}, title]",
            "Count",
            f"NodeDegree[{nid}, REPORTS]",
            "Return",
            "Finish[1]",
        ]
    else:
        scripted = [
            "Find paper",
            "Count",
            "Degree[Retrieve[fixture], REPORTS]",
            "Respond",
            "Answer",
            "Finish[1]",
            "Judgment: [No]",
            "Judgment: [No]",
            "Check degree again. END OF REFLECTION",
            "Look up",
            "Count",
            f"Degree[{nid}, REPORTS]",
            "Respond",
            "Done",
            "Finish[1]",
            "Judgment: [Yes]",
        ]
    with patch.object(wire, "generate", side_effect=lambda *args: scripted.pop(0)):
        result = trial(template, "How many outgoing REPORTS links?", dest / "fixture.json")
    assert result["model_answer"] == "1" and not scripted and not result["tool_errors"]
    assert qwen.local.tools[0]["value"] == nid and "check_degree" in result["actions"]
    assert method == "cot" or any(c["role"] == "reflect" for c in qwen.local.calls)
    print("OFFLINE PASS", method, result)


def smoke_mag(method, dest, modules):
    """Check typed MAG IDs, controller actions and the separate GRBench transport."""
    from unittest.mock import patch

    rows = [
        ("paper", "12", {"title": "Test film"}, {"author": ["4"], "venue": ["8"]}),
        ("author", "4", {"name": "A"}, {"paper": ["12"]}),
        ("venue", "8", {"name": "B"}, {"paper": ["12"]}),
    ]
    graph = {t + "_nodes": {i: {"features": f, "neighbors": n}} for t, i, f, n in rows}
    path = dest / "mag.json"
    path.write_text(json.dumps(graph), encoding="utf8")
    with closing(sqlite3.connect(dest / "graph.db")) as db:
        catalogue.build(db, rows)
    mat = np.eye(3, dtype=np.float32)
    np.save(dest / "nodes.npy", mat)
    query = SimpleNamespace(encode=lambda texts, query: mat[:1])
    agent = bind(
        method,
        "offline",
        path,
        query,
        modules,
        tokenizer=SimpleNamespace(encode=str.split),
        folder=dest,
    )
    instrument(agent)
    script = (
        [
            "Find paper",
            "RetrieveNode[fixture]",
            "Inspect",
            "NodeDegree[12, author]",
            "Answer",
            "Finish[1]",
        ]
        if method == "cot"
        else [
            "Find paper",
            "Count",
            "Degree[Retrieve[fixture], author]",
            "Respond",
            "Answer",
            "Finish[1]",
            "Judgment: [Yes]",
        ]
    )
    try:
        with patch.object(qwen, "generate", side_effect=lambda *a: (script.pop(0), {}, 0)):
            result = trial(agent, "How many authors?", dest / "mag-trace.json")
        assert not script and not result["tool_errors"] and result["model_answer"] == "1"
        assert qwen.local.tools[0]["value"] == "12"
        print("MAG PASS", method, result)
    finally:
        agent.node_retriever.obj.db.close()
        del agent.node_retriever.obj.matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=upstream.REPOS)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("db", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, closing(Graph(args.db)) as g:
        path = Path(tmp)
        modules = upstream.load(args.method, args.checkout, path)
        raw, schema, info = project(g.db)
        (path / "graph.json").write_bytes(raw)
        graph = json.loads(raw)
        ids = [int(i) for group in graph.values() for i in group]
        # Feed an unambiguous synthetic vector for a paper with one stack.
        paper = next(
            k for k, n in graph["Paper_nodes"].items() if len(n["neighbors"]["REPORTS"]) == 1
        )
        mat = np.zeros((len(ids), 2), dtype=np.float32)
        mat[ids.index(int(paper)), 0] = 1
        smoke(args.method, graph, schema, ids, mat, path, modules)
        smoke_mag(args.method, path, modules)
