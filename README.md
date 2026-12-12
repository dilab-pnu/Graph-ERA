# Multi-Agent GraphRAG

This repository contains the multi-agent extractor and Agentic GraphRAG used in our study of the monolithic three-dimensional (M3D) integration literature. The extractor writes structured records for each paper. Agentic GraphRAG answers questions using the supplied knowledge graph of 393 publications.

## Code and data by figure

| Paper | What to inspect |
| --- | --- |
| Fig. 3: Multi-agent extraction | The [corpus workflow](extraction/corpus/m3d_extractor/pipeline/batch_runner.py) calls the [extraction agents](extraction/corpus/m3d_extractor/agents/) used to process the 393 papers. The [backbone comparison workflow](extraction/benchmark/m3d_extractor/pipeline/batch_runner.py) is the implementation archived for the 50-paper model comparison in Fig. 3d. |
| Fig. 4: M3D knowledge graph | The [graph tables](graph/benchmark/) contain 14,956 nodes, 24,556 relationships and the source paper identifiers for each node. These are the records queried by the system, not scripts for building the graph or plotting Fig. 4. |
| Figs. 5 and 6a: Agentic retrieval and question answering | The [controller](graphrag/benchmark/run_m3d_agentic_graphrag.py) selects actions; the [graph tools](graphrag/benchmark/m3d_agentic_graph.py) execute searches and traverse relationships. The [40 questions](questions/benchmark.jsonl) are the inputs for Fig. 6a (up to 40 controller actions per question). |
| Fig. 6b: Stacked-inverter case study | The [planning controller and settings](graphrag/planning/), [case-study graph](graph/planning/) and [inverter question](questions/planning.jsonl) correspond to this run (up to 100 controller actions). |

The two folders named `benchmark` refer to different evaluations: `extraction/benchmark/` compares extraction backbones on **50 papers**, whereas `graphrag/benchmark/` answers **40 questions**. The repository contains the proposed methods rather than the baseline implementations.

## Extraction predictions for Fig. 3

The [multi-agent predictions](predictions/extraction_50/final_multi_agent/) and [text-only single-pass predictions](predictions/extraction_50/text_only_single_pass/) are the outputs used for the comparison on the same 50 papers. Each directory contains one CSV per scored table. The per-paper outputs are concatenated by `paper_id`; field values, duplicate rows and row order within each paper are retained. A paper has no row in a table if that method returned no records for it.

To compare predictions with the expert reference in **Supplementary Data 2**, filter a CSV and the corresponding worksheet by the same `paper_id`. For example, compare the `paper_001` rows in each method's `transistor_process.csv` with the `paper_001` rows in the `transistor_process` worksheet. The table and sheet names match except for `metadata.csv` and `paper_stack.csv`, whose reference fields share the `paper_stack` worksheet. Match the device, layer or circuit within each paper rather than assuming row numbers or model-generated labels match. The workbook's `Extraction scores` sheet gives the manual field-level counts; they are not a count of identical CSV rows.

## Setup

Use Python 3.10 or later. For PDF extraction, put Java 11 or later on the system path and install a matching PyTorch and torchvision build for the machine. Install the Python client dependencies with `python -m pip install -r requirements.txt`. The first figure extraction needs the DocLayout-YOLO DocStructBench checkpoint (`juliozhao/DocLayout-YOLO-DocStructBench`), either in the Hugging Face cache or available to download.

Run vLLM in a separate inference environment. Both clients use its OpenAI-compatible API; the graph client also uses the server's `/tokenize` endpoint for budget accounting. The study used a local 4-bit Gemma 4 31B IT checkpoint for corpus extraction and answering questions. Graph retrieval additionally needs a local copy of `nvidia/Nemotron-3-Embed-8B`. Weights are not redistributed here. Supply the same generation checkpoint to the tokenizer and to the inference server.

A server command for corpus extraction is shown below (shell examples use Bash). For the graph runs, use a server context of 262,144 tokens instead of 65,536. The checkpoint, vLLM version and available memory must support that context.

```bash
python -m vllm.entrypoints.openai.api_server \
  --model "$GENERATION_CHECKPOINT" --served-model-name m3d-gemma \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 65536
```

The archived extraction environment recorded vLLM 0.23.0, torch 2.11.0 and a development build of transformers (5.8.0.dev0). The requirements file lists the client dependencies; it is not an exact lockfile for that server.

## Extract records

Place PDFs you are entitled to process in `inputs/`, named `paper_001.pdf`, `paper_002.pdf`, etc. Use a new output directory for each run.

```bash
python extract.py --pdf-dir inputs --output outputs/extraction --served-model m3d-gemma
```

The extractor prepares the paper text, tables and figures, identifies candidate circuits and transistors, and uses the transistor layer inventory to assign fabrication records. Stack-level dielectric validation is separate from transistor-layer extraction. The agents and their prompts are in `extraction/<profile>/m3d_extractor/agents/`. Per-paper tables are written to `outputs/extraction/csv/`; intermediate records and model calls stay in the run directory.

The default `corpus` profile includes separate passes to check the transistor inventory and circuit-to-transistor links (12,288 output tokens per call). The `benchmark` profile omits those separate passes (16,384 output tokens per call). The backbone comparison reused the same parsed papers for every model; this entry point parses the PDFs supplied by the user. When serving Mistral Small 3.2, pass `--omit-thinking-option` to the client. It does not accept the Gemma chat-template option.

## Query the graph

Run one question per process. For example, to run benchmark item L1-10:

```bash
python ask.py --id L1-10 --served-model m3d-gemma \
  --model "$GENERATION_CHECKPOINT" --embedding-model "$EMBEDDING_CHECKPOINT" \
  --output outputs/L1-10
```

Use `--question "Your question here"` instead of `--id` to supply new text. For the inverter case study use `--profile planning --id FIG6B-REQUIREMENT-DECISION` and a new output directory. If a trusted local generation tokenizer requires custom code, add `--trust-remote-code`.

The controller scores node content and paper metadata separately, combines their normalized scores, and inspects the resulting candidates before choosing a graph action. Its answer, evidence and termination status are in `responses.jsonl`; token accounting is in `budget_events.jsonl`. The local call log includes request and response text. Keep logs private when processing unpublished inputs.

The planning controller can return to previously visited nodes and request a correction to invalid path reviews. Its graph uses the same nodes, relationships and paper identifiers as the benchmark graph, with 234 different display labels. The two snapshots are kept separate so an input or controller from one run is not silently substituted for the other. Both profiles show 30 candidates per page, allow up to 20 seeds per selection, and use ceilings of 258,048 input and 4,096 output tokens per call. Other limits are in `graphrag/<profile>/settings.json`.

Node and paper embeddings are generated locally on first use and cached separately for each profile under `.cache/m3d/`. The original embedding matrices are not included. Rebuilding them or changing the checkpoint or serving stack can change rankings and answers.

## Verification and scope

```bash
python -m unittest discover -s tests -v
```

The offline tests check the archived source and input hashes, both graph snapshots, graph search and traversal, extraction label handling, question selection and the token budget. They do not run the GPU benchmark. Extracting a new PDF does not modify the distributed graph. The source PDFs and model weights are not included.
