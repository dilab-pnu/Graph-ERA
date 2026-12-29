"""Inspect a graph node, its immediate neighbors and their edge sources without a GPU."""
import argparse
from contextlib import closing
from pathlib import Path

from graph_era.graph import Graph, dump


def describe(graph, ref):
    node = graph[ref]
    if node["kind"] != "node":
        raise ValueError("Expected a node reference starting with n:")
    yield f'{ref}  {node["label"]}'
    if node["props"]:
        yield dump(node["props"])
    yield "Sources: " + (", ".join(node["sources"]) or "not supplied")
    for arc in graph.menu(ref):
        side, relation = arc["side"], arc["relation"]
        for other, edge in graph.steps(ref, relation, side):
            sources = ", ".join(graph[edge]["sources"]) or "not supplied"
            neighbor = graph[other]
            yield f'  {side} {relation}  {other}  {neighbor["label"]}  [{edge}; {sources}]'
            if neighbor["props"]:
                yield "    " + dump(neighbor["props"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("ref", help="Node reference, including the n: prefix")
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error("Build the database first with python -m graph_era build.")
    try:
        with closing(Graph(args.db)) as graph:
            for line in describe(graph, args.ref):
                print(line)
    except ValueError as error:
        parser.error(str(error))
