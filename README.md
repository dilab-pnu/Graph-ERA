# Multi-Agent GraphRAG

We built a knowledge graph from 393 publications on monolithic three-dimensional (M3D) semiconductor integration. The multi-agent extractor links fabrication steps to individual layers and measurements to the devices or circuits tested. Agentic GraphRAG uses the evidence retrieved at each step to guide the next search.

## Code and data

| Component | Files | Paper figure |
| --- | --- | --- |
| Multi-agent extraction | [Corpus workflow](extraction/corpus/m3d_extractor/pipeline/batch_runner.py), [agents and prompts](extraction/corpus/m3d_extractor/agents/), [backbone comparison](extraction/benchmark/m3d_extractor/pipeline/batch_runner.py) | Fig. 3 |
| Extraction results for 50 papers | [Multi-agent predictions](predictions/extraction_50/final_multi_agent/) and [text-only single-pass predictions](predictions/extraction_50/text_only_single_pass/) | Fig. 3 |
| M3D knowledge graph | [Nodes](graph/benchmark/nodes.csv), [relationships](graph/benchmark/relationships.csv), [source papers by node](graph/benchmark/provenance/node_origins.csv) and [schema](graph/benchmark/schema_model_core.json) | Fig. 4 |
| Agentic GraphRAG | [Controller](graphrag/benchmark/run_m3d_agentic_graphrag.py), [graph search and traversal](graphrag/benchmark/m3d_agentic_graph.py) and [40 benchmark questions](questions/benchmark.jsonl) | Figs. 5 and 6a |
| Stacked-inverter case study | [Planning question](questions/planning.jsonl), [controller and settings](graphrag/planning/) and [graph](graph/planning/) | Fig. 6b |

**Supplementary Data 1** contains the answers and scores for the 40 questions and the separate planning case. **Supplementary Data 2** contains the expert reference records and field-level extraction scores for the 50 papers.

<details>
<summary>Comparing extraction predictions with the reference records</summary>

Filter each CSV and its corresponding worksheet by `paper_id`, then match the device, layer or circuit within that paper. For example, compare `paper_001` in each method's `transistor_process.csv` with the same paper in the `transistor_process` worksheet. Row numbers and model-generated labels need not match.

The worksheet names match the CSV filenames except that `metadata.csv` and `paper_stack.csv` share the `paper_stack` worksheet. The CSVs retain duplicate rows and omit papers for which a method returned no records in that table. The `Extraction scores` worksheet reports manual field-level counts, not exact row matches.

</details>

## Running the code

You can [query the graph](ask.py) directly without processing any PDFs. The graph contains 14,956 nodes and 24,556 relationships. [Extracting records from new papers](extract.py) does not modify it.

### Setup

Use Python 3.10 or later and install the [client dependencies](requirements.txt) with a compatible PyTorch and torchvision build:

```bash
python -m pip install -r requirements.txt
```

Set `GENERATION_CHECKPOINT` to the local model directory. We used Gemma 4 31B IT (4-bit) for corpus extraction and question answering. For graph queries, also set `EMBEDDING_CHECKPOINT` to a local copy of `nvidia/Nemotron-3-Embed-8B`.

Start vLLM in a separate environment. The example below uses the graph context length. For PDF extraction, set `--max-model-len` to `65536`.

```bash
python -m vllm.entrypoints.openai.api_server \
  --model "$GENERATION_CHECKPOINT" --served-model-name m3d-gemma \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 262144
```

### Query the graph

Run one question at a time, using a new output directory for each run:

```bash
python ask.py --id L1-10 --served-model m3d-gemma \
  --model "$GENERATION_CHECKPOINT" --embedding-model "$EMBEDDING_CHECKPOINT" \
  --output outputs/L1-10
```

For the inverter case, replace `--id L1-10` with `--profile planning --id FIG6B-REQUIREMENT-DECISION` and use `--output outputs/inverter`. For a new question, replace `--id L1-10` with `--question "Your question here"`.

The answer and supporting evidence are in `responses.jsonl`. The first run builds an embedding cache under `.cache/m3d/`.

### Extract records from PDFs

PDF processing requires Java 11 or later and the `juliozhao/DocLayout-YOLO-DocStructBench` checkpoint, cached locally or downloaded on first use. Place files named `paper_001.pdf`, `paper_002.pdf`, etc. in `inputs/`.

```bash
python extract.py --pdf-dir inputs --output outputs/extraction --served-model m3d-gemma
```

The default `corpus` workflow writes per-paper tables to `outputs/extraction/csv/`. Use `--profile benchmark` for the extraction workflow used to compare backbone models.

<details>
<summary>Study settings and differences between runs</summary>

- **Extraction.** The corpus workflow checks the transistor inventory and circuit-to-transistor links in separate passes (12,288 output tokens per call). The backbone comparison omitted those passes (16,384 tokens) and reused parsed papers across models. The command above parses the supplied PDFs. For Mistral Small 3.2, add `--omit-thinking-option`.
- **Graph queries.** The [benchmark](graphrag/benchmark/settings.json) and [planning](graphrag/planning/settings.json) profiles allow up to 40 and 100 controller actions, respectively. Their graphs share node IDs, relationships and source papers but differ in 234 display labels. The planning controller can revisit nodes and request corrections to invalid path reviews.
- **Inference.** The extraction environment used vLLM 0.23.0, PyTorch 2.11.0 and transformers 5.8.0.dev0. Graph queries use the server's `/tokenize` endpoint and the same generation checkpoint for local tokenization. Changes to checkpoints, serving software or embeddings can affect rankings and answers. Local logs contain prompts and responses.

</details>

## Offline checks

```bash
python -m unittest discover -s tests -v
```

The [tests](tests/test_release.py) check file hashes, both graphs, retrieval, extraction logic and token limits without running model inference. The repository does not include source PDFs, model weights, baseline implementations or scripts for constructing the graph or plotting the figures.
