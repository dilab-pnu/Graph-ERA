# Graph-ERA

**Graph-ERA** (graph exploration and record-level assessment) is an agentic GraphRAG system for scientific question answering. It connects experimental observations to the devices, materials and conditions they describe, and uses those links to assess what the evidence supports.

The agent identifies what the question requires, searches the graph and decides what to inspect next. It can follow a relationship, revise a search, compare values or stop. It tracks which records support or contradict each requirement. The same language model then answers in a fresh context using the evidence, without the investigator's draft or verdict.

Use the included knowledge graph of monolithic three-dimensional (M3D) integration or bring your own graph. The [multi-agent PDF extractor](docs/study.md#pdf-extraction) is a separate tool for preparing records from papers.

| Goal | Start here | Requirements |
| --- | --- | --- |
| Inspect the graph and its sources | [Quick start](#quick-start) | Python, no GPU |
| Ask a question or run a batch | [Run Graph-ERA](#run-graph-era) | Linux, CUDA, Nemotron and Qwen |
| Use another knowledge graph | [Custom graphs](#custom-graphs) | JSON, JSONL or graph CSV files |
| Use the paper's Supplementary Data 1 and 2 | [Paper data](#paper-data) | CPU and the workbooks |
| Extract records from PDFs | [Study guide](docs/study.md#pdf-extraction) | Local multimodal inference |
| Build a KG from extracted tables | [KG construction](docs/construction.md) | CPU, builder dependencies |
| Run GRBench or the five M3D methods | [Benchmark guide](docs/benchmarks.md) | CPU for preparation and checks, GPU for inference |

## Quick start

Use Python 3.10 or newer with SQLite FTS5. Run the commands from the repository root. No weights, PDFs or API keys are needed for this example.

```bash
git clone https://github.com/dilab-pnu/Graph-ERA.git
cd Graph-ERA
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
graph-era --help
graph-era build graph m3d.sqlite --profile m3d
python -X utf8 examples/inspect_node.py m3d.sqlite n:Stack:m3d-0001:55d7774d
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead of `source`.

The last command lists the paper reporting the stack, four transistors and seven circuits. Each line gives the direction, relation, neighboring node, edge ID and source IDs. Try the same command with any of the printed `n:` references. This reads real records, **not** an LLM-generated answer.

The [M3D snapshot](graph/) covers 393 publications, with 14,956 nodes and 24,556 edges. Its version starts with `42d9551ed6c9`. See [graph provenance](docs/study.md#graph-provenance) for the source mapping and full snapshot ID.

## Run Graph-ERA

First [prepare the GPU environment and local checkpoints](docs/study.md#gpu-environment). The managed runner starts its own vLLM server on loopback with multi-token prediction (MTP). It needs an unused port and enough GPU memory for the encoder, generator and context cache. Do not install the PDF extraction stack for graph queries.

```bash
# Set these to the actual local directories, not model IDs.
export GRAPH_ERA_ENCODER="$PWD/weights/nemotron"
export GRAPH_ERA_GENERATOR="$PWD/weights/qwen"

# Build once, using the database from Quick start.
graph-era index m3d.sqlite m3d-index

# Use a new output directory for each run.
graph-era ask --db m3d.sqlite --index m3d-index --weights "$GRAPH_ERA_GENERATOR" \
  --question "Which channel materials and polarities were reported for the transistors in DOI 10.1002/adfm.202305379?" \
  --output outputs/devices
```

For a batch, replace `--question "..."` with `--questions path/to/questions.json`. Supply a nonempty JSON array of strings, [one prompt per entry](examples/questions.json). Use `--workers 1` to `--workers 6` for independent questions. Each investigation runs sequentially. Reuse the database and index for later runs; do not reuse an output directory.

For an existing compatible vLLM server, replace `--weights "$GRAPH_ERA_GENERATOR"` with `--served-model YOUR_ALIAS --port 8000`. This still needs the local CUDA encoder and skips managed startup checks. See [server requirements and troubleshooting](docs/study.md#serving-and-troubleshooting).

### Read the result

| File in `outputs/devices/` | Contents |
| --- | --- |
| `0001.json` | Answer, status, coverage and source records for the first question |
| `0001.jsonl` | Ordered investigation events, evidence choices and final decision |
| `manifest.json` | Snapshot, index, model, run settings and code digests |
| `summary.json` | Statuses in input order after the batch finishes |

`answered` can include a partial answer. Check `resolution`, `coverage` and `sources` before using a result. `unresolved` indicates that no answer was returned; for `interrupted`, inspect `reason`. Journals can contain sensitive questions and evidence.

To replay the evidence trail without generating another answer, use the same database, index and GPU encoder:

```bash
graph-era replay m3d.sqlite m3d-index outputs/devices/0001.jsonl
```

Replay checks consistency, not scientific correctness. Verify claims and proposed experiments against the original publications.

## Custom graphs

Start with [a small synthetic graph](examples/coatings.json). Inspection shows why deposition at 90 degrees Celsius and annealing at 210 degrees Celsius are different records for the same film.

```bash
graph-era build examples/coatings.json coatings.sqlite
python examples/inspect_node.py coatings.sqlite n:film
```

Give nodes stable string IDs, types, labels and structured properties. Edges reference node IDs through `from` and `to` and carry a `relation`. Include `sources` on both nodes and edges when available. Label units explicitly. For JSONL, put nodes before edges and set `kind` to `node` or `edge`. See [import formats](graph_era/importers.py) and the optional [M3D unit dictionary](graph_era/profiles/m3d.py). Omit `--profile m3d` for unrelated data.

With the GPU setup above, build a separate index and ask both sample questions:

```bash
graph-era index coatings.sqlite coatings-index
graph-era ask --db coatings.sqlite --index coatings-index --weights "$GRAPH_ERA_GENERATOR" \
  --questions examples/questions.json --workers 2 --output outputs/coatings
```

## Paper data

For the paper's experiments, obtain the workbooks accompanying the article and put them in `inputs/` under the names below. The [quick start](#quick-start) and [custom graph](#custom-graphs) need neither file.

| File | Connection to this repository |
| --- | --- |
| `Supplementary_Data_1.xlsx` | Fig. 6: archived scores, 200 M3D questions and 20 research questions |
| `Supplementary_Data_2.xlsx` | Fig. 3: reference records and paper IDs for the [two prediction sets](predictions/extraction_50/) |

```bash
python -m pip install -e ".[study]"
python -m examples.prepare_study --data2 inputs/Supplementary_Data_2.xlsx
```

This prints the archived scores, checks the paper IDs and writes question-only files to `outputs/study/`. Omit `--data2` for Fig. 6 alone. See the [worksheet and command map](docs/study.md#paper-data) for the next steps.

## Python package

All commands are also available via `python -m graph_era`. To inspect the graph directly in Python:

```python
from contextlib import closing
from graph_era import Graph

with closing(Graph("m3d.sqlite")) as graph:
    print(len(graph.find(tag="Paper")))  # 393
    for ref, edge in graph.steps("n:Stack:m3d-0001:55d7774d", "HAS_TRANSISTOR", "out"):
        print(graph[ref]["label"], graph[edge]["sources"])
```

## Implementation and tests

- [Controller](graph_era/agent.py) and [tool definitions](graph_era/dialogue.py): question decomposition, retrieval and action selection.
- [Search](graph_era/search.py) and [notebook](graph_era/notebook.py): exact, lexical and dense retrieval, graph observations and stalled-branch recovery.
- [Evidence packet](graph_era/synthesis.py) and [final reader](graph_era/terminal.py): requirement-level evidence, missing information and answer generation.

Run the offline tests, including scripted agent decisions, journal replay, graph provenance and extractor checks:

```bash
python -m pip install -e ".[test,study]"
python -m unittest discover -s tests
```

See the [study guide](docs/study.md) for the tested software versions, benchmark question export, score aggregation and the separate extraction workflow. Weights, publisher PDFs, supplementary workbooks and private investigation logs are not included.

## License

The original Graph-ERA source code, including the research runners and KG builder, is licensed under [Apache License 2.0](LICENSE). You may use, modify and redistribute it under those terms. This grant does not cover data, publication content, model weights, or third-party software. The comparison runners load [Graph-CoT](https://github.com/PeterGriffinJin/Graph-CoT) and [Graph Counselor](https://github.com/gjq100/Graph-Counselor) from separate checkouts. No upstream controller source is bundled. Check the applicable terms before using or distributing those materials.
