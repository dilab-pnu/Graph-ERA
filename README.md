# Graph-ERA

**Graph Exploration and Record-level Assessment** is an agentic GraphRAG method for scientific question answering. Graph-ERA assesses each record against specific requirements for a given entity. It can revise one link without discarding the others and use the remaining gaps to decide where to look next.

[Example](#example-investigation) · [Quick start](#quick-start) · [GPU inference](#run-graph-era) · [Custom graphs](#custom-graphs) · [Benchmarks](docs/benchmarks.md) · [Study guide](docs/study.md)

[![Graph-ERA workflow: the controller revises evidence for each requirement, chooses the next graph operation and passes the records to a separate answer step.](docs/assets/graph-era.png)](docs/assets/graph-era.png)

*For inverter B, record e₄ confirms material Y only for the lower channel. Graph-ERA keeps that link, removes the unsupported upper-channel link and traces the upper channel to material X (e₅).*

## How it works

1. **Define the requirements.** The planner identifies what the answer must establish. The first search uses the original question, with no fixed path or traversal depth.
2. **Reassess evidence and choose the next action.** In one model call, the controller updates the role of each relevant record (direct evidence, indirect evidence, context or counterevidence) and decides whether to follow a relation, change the query, inspect a property, calculate a value or stop.
3. **Answer independently.** In a fresh context, the same model reviews the retained records, tentative links and missing fields without the controller's verdicts. It can give a full or partial answer or abstain.

## Example investigation

**M3D question L3-29** (Extended Data Fig. 3)

> For the two transistors in [10.1016/j.mssp.2024.108871](https://doi.org/10.1016/j.mssp.2024.108871), map each numbered tier to its channel material and polarity. Do the two tiers use the same semiconductor?

Graph-ERA tracked five requirements: two polarities, two channel materials and whether the materials matched.

| Steps | Evidence and next action | Supported |
| --- | --- | ---: |
| 1–4 | The initial search missed the paper. When `108871` matched no paper label, Graph-ERA filtered the `doi` field and found the paper. | 0/5 |
| 5–7 | With no direct paper-to-transistor link, Graph-ERA followed `REPORTS` to the stack and `HAS_TRANSISTOR` to both devices. Their records provided **direct evidence for polarity but only context for channel material**. | 2/5 |
| 8–9 | To verify the materials, Graph-ERA followed `HAS_LAYER` and selected the channel among four layers per device. | 2/5 |
| 10–11 | Following `MADE_OF` from each channel identified Si first, then IGTO, resolving the comparison. | 3/5 → 5/5 |

**Result:** The tiers used different semiconductors: a p-type Si transistor in tier 1 and an n-type IGTO transistor in tier 2.

## Quick start

**Inspect the graph without a GPU.** The included [M3D knowledge graph](graph/) contains 14,956 nodes and 24,556 directed edges from 393 publications on monolithic three-dimensional integration. This example needs Python 3.10+ with SQLite FTS5, but no model weights, PDFs or API keys.

```bash
git clone https://github.com/dilab-pnu/Graph-ERA.git
cd Graph-ERA
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
graph-era --help
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`. Run the remaining commands from the repository root.

```bash
graph-era build graph m3d.sqlite --profile m3d
python -X utf8 examples/inspect_node.py m3d.sqlite n:Stack:m3d-0001:55d7774d
```

The second command lists the paper reporting the stack, four transistors and seven circuits. Each row includes the edge direction, relation, neighboring node and source IDs. Pass any printed `n:` reference to the same script to follow another connection. This is a database lookup, not model inference.

The snapshot ID starts with `42d9551ed6c9`. See [graph provenance](docs/study.md#graph-provenance) for the full ID and source mapping.

## Run Graph-ERA

**Ask the example question.** Follow the [GPU setup and checkpoint instructions](docs/study.md#gpu-environment) first. The managed runner starts vLLM locally on Linux with multi-token prediction (MTP) and needs a free port.

**Tested M3D setup:** Nemotron-3-Embed-8B (BF16) for retrieval and Qwen4-35B-A3B (NVFP4) for reasoning shared one GPU with a 262,144-token context limit for Qwen. CUDA reported 94.97 GiB of total GPU memory, not a measured minimum.

```bash
# Point to local checkpoint directories.
export GRAPH_ERA_ENCODER="$PWD/weights/nemotron"
export GRAPH_ERA_GENERATOR="$PWD/weights/qwen"

# Build the index once for the database from Quick start.
graph-era index m3d.sqlite m3d-index

graph-era ask --db m3d.sqlite --index m3d-index --weights "$GRAPH_ERA_GENERATOR" \
  --question "For the two transistors in 10.1016/j.mssp.2024.108871, map each numbered tier to its channel material and polarity. Do the two tiers use the same semiconductor?" \
  --output outputs/devices
```

Reuse the database and index, but choose a **new output directory** for each run.

- **Batch:** replace `--question "..."` with `--questions path/to/questions.json`. Use a [nonempty JSON array of strings](examples/questions.json). Set `--workers` from 1 to 6 to run independent questions concurrently. Each question's steps remain sequential.
- **Existing vLLM server:** replace `--weights "$GRAPH_ERA_GENERATOR"` with `--served-model YOUR_ALIAS --port 8000`. This skips the managed startup checks and still requires a local CUDA encoder. See [server requirements](docs/study.md#serving-and-troubleshooting).

### Read the result

| File in `outputs/devices/` | Contents |
| --- | --- |
| `0001.json` | Answer, status, coverage and source records for the first question |
| `0001.jsonl` | Ordered observations, evidence decisions and final answer |
| `manifest.json` | Snapshot, index, model, run settings and code digests |
| `summary.json` | Statuses in input order after the batch finishes |

An `answered` result can be partial. Check `resolution`, `coverage` and `sources`. An `unresolved` result contains no answer. For `interrupted`, inspect `reason`. Journals can contain sensitive questions and evidence.

Replay the investigation with the same database, index and GPU encoder, without generating another answer:

```bash
graph-era replay m3d.sqlite m3d-index outputs/devices/0001.jsonl
```

Replay checks consistency, not scientific correctness. Verify claims and proposed experiments against the original publications.

## Custom graphs

The [coatings example](examples/coatings.json) shows how to distinguish deposition at 90 °C from annealing at 210 °C for the same film. Build and inspect it without a GPU:

```bash
graph-era build examples/coatings.json coatings.sqlite
python examples/inspect_node.py coatings.sqlite n:film
```

Give nodes stable string IDs, types, labels and structured properties. Edges connect node IDs through `from` and `to` and specify a `relation`. Include units and, where available, `sources` for nodes and edges. For JSONL, put nodes before edges and set `kind` to `node` or `edge`. See the [JSON, JSONL and CSV importers](graph_era/importers.py). Omit the [M3D profile](graph_era/profiles/m3d.py) for unrelated data.

With the [GPU setup](#run-graph-era), build a separate index and ask both sample questions:

```bash
graph-era index coatings.sqlite coatings-index
graph-era ask --db coatings.sqlite --index coatings-index --weights "$GRAPH_ERA_GENERATOR" \
  --questions examples/questions.json --workers 2 --output outputs/coatings
```

## Paper data

The graph examples above do not require the supplementary workbooks. To inspect the paper's results, place the workbooks in `inputs/`:

| Workbook | Contents |
| --- | --- |
| `Supplementary_Data_1.xlsx` | Fig. 6: benchmark responses and scores, 200 M3D questions and 20 open-ended research questions |
| `Supplementary_Data_2.xlsx` | Fig. 3: reference records and paper IDs for the [two extraction prediction sets](predictions/extraction_50/) |

```bash
python -m pip install -e ".[study]"
python -m examples.prepare_study --data2 inputs/Supplementary_Data_2.xlsx
```

This prints the archived scores, checks the paper IDs and writes question-only files to `outputs/study/`. Omit `--data2` for Fig. 6 alone.

| Task | Guide |
| --- | --- |
| Connect worksheets to experiments | [Paper data and commands](docs/study.md#paper-data) |
| Run GRBench or compare the five methods on M3D | [Benchmarks](docs/benchmarks.md) |
| Extract records from new papers | [Multi-agent PDF extraction](docs/study.md#pdf-extraction) |
| Build a graph from extracted tables | [Graph construction](docs/construction.md) |

PDF extraction is separate from question answering. The repository does not include model weights, publisher PDFs, supplementary workbooks or private investigation logs.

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

## License

The original Graph-ERA source code, including the research runners and KG builder, is licensed under [Apache License 2.0](LICENSE). You may use, modify and redistribute it under those terms. This grant does not cover data, publication content, model weights, or third-party software. The comparison runners load [Graph-CoT](https://github.com/PeterGriffinJin/Graph-CoT) and [Graph Counselor](https://github.com/gjq100/Graph-Counselor) from separate checkouts. No upstream controller source is bundled. Check the applicable terms before using or distributing those materials.
