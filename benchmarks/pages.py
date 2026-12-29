"""Prepare Vector RAG passages from locally supplied, paper-ID-named PDFs."""

import argparse
import json
import re
from contextlib import closing
from pathlib import Path

from graph_era.graph import Graph, file_hash, require


def clean_page_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\u00ad", "")
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    text = re.sub(r"-\s*\n\s*", "-", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def manifest(graph):
    rows = {}
    for ref in graph.find(tag="Paper"):
        record = graph[ref]
        (pid,) = record["sources"]
        require(
            re.fullmatch(r"[A-Za-z0-9_-]+", pid) and pid not in rows,
            "Invalid or duplicate source ID",
        )
        rows[pid] = record["props"]
    require(rows, "No paper records")
    return rows


def extract(records, folder):
    from pypdf import PdfReader

    pages = []
    for pid, meta in sorted(records.items()):
        path = folder / (pid + ".pdf")
        digest = file_hash(path)
        start = len(pages)
        with path.open("rb") as source:
            reader = PdfReader(source)
            for n, page in enumerate(reader.pages, 1):
                text = clean_page_text(page.extract_text() or "")
                if text:
                    pages.append(
                        {
                            "paper_id": pid,
                            "title": meta.get("title", ""),
                            "year": meta.get("year", ""),
                            "doi": meta.get("doi", ""),
                            "pdf_page": n,
                            "text": text,
                            "source_pdf_sha256": digest,
                        }
                    )
        require(len(pages) > start, "No readable pages: " + pid)
    return pages


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("db", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--pdf-dir", type=Path, help="Without this, export the ID-to-paper mapping only"
    )
    args = cli.parse_args()
    with closing(Graph(args.db)) as graph:
        rows = manifest(graph)
    result = extract(rows, args.pdf_dir) if args.pdf_dir else rows
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        if args.pdf_dir:
            for row in result:
                print(json.dumps(row, ensure_ascii=False), file=out)
        else:
            json.dump(result, out, ensure_ascii=False, indent=2)
    print(f"{len(rows)} papers, SHA-256 {file_hash(args.output)}")
