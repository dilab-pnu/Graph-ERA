# Graph-ERA study guide

The [quick start](../README.md#quick-start) builds a usable M3D database without a GPU. The following instructions cover the study's local inference setup and the optional data utilities. The extraction pipeline is independent of the graph QA pipeline.

## GPU environment

Use a Linux x86-64 environment with CUDA, a compatible NVIDIA driver and hardware supporting BF16 and the NVFP4 generator. The reference run used one GPU with both models resident. The encoder runs in the Graph-ERA process; vLLM serves the generator in a separate process. A GPU that fits the model weights alone may not fit both models and the context cache.

The following are **reference environment versions**, not minimum requirements for all GPUs:

| Component | Study configuration |
| --- | --- |
| Python | 3.11.15 |
| PyTorch / Transformers | 2.14.0 / 5.27.1 |
| vLLM | `0.36.0rc1.dev388+g32a658c4e` |
| FlashInfer Python | 0.7.7 |
| NumPy / jsonschema | 2.3.5 / 4.26.0 |
| Generator | `nvidia/Qwen4-35B-A3B-NVFP4`, revision `00b1f612ea8c24739c2fc38d010d92ce54349e22` |
| Encoder | [`nvidia/Nemotron-3-Embed-8B-BF16`](https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16/tree/d1f2f25730bbd775b99b29185134bc86653bf2d1), revision `d1f2f25730bbd775b99b29185134bc86653bf2d1` |

From the repository root, activate a GPU environment with compatible PyTorch and vLLM. On a matching Linux system, this is the wheel recorded in the study environment; skip the first command if your site already provides the build.

```bash
python -m pip install 'https://wheels.vllm.ai/32a658c4edc16052baf21a3df22c5d34be56ce64/vllm-0.36.0rc1.dev388%2Bg32a658c4e-cp311-abi3-manylinux_2_28_x86_64.whl'
python -m pip install -e ".[encoder]"
python -m pip check
vllm --version
graph-era --help
```

Download the checkpoints under their respective model terms, or use equivalent local paths provided by your institution. The following uses the Hugging Face CLI. The model directories are not part of the Git repository.

```bash
hf download nvidia/Nemotron-3-Embed-8B-BF16 \
  --revision d1f2f25730bbd775b99b29185134bc86653bf2d1 --local-dir weights/nemotron
hf download nvidia/Qwen4-35B-A3B-NVFP4 \
  --revision 00b1f612ea8c24739c2fc38d010d92ce54349e22 --local-dir weights/qwen
```

The [encoder](../graph_era/nemotron_embedding.py) checks its configuration, tokenizer, shard index and all four BF16 shards by SHA-256. It uses separate query and passage prefixes, a 512-token limit, mean pooling and L2 normalization. The [index](../graph_era/search.py) checks the encoder preprocessing hash, graph version, database and vector files. It never substitutes another encoder.

Continue with [Run Graph-ERA](../README.md#run-graph-era). The `graph-era ask` command starts the managed MTP profile when given `--weights`. Set `GRAPH_ERA_PROGRESS=1` for per-call progress.

## Serving and troubleshooting

[Managed serving](../graph_era/ask.py) binds to `127.0.0.1`. Its [vLLM profile](../graph_era/runtime.py) uses high reasoning, temperature 0, initial seed 17, a 262,144-token context, GPU memory utilization 0.73 and six sequences. [MTP](../graph_era/mtp.py) proposes one token. The full-decode CUDA graph capture sizes cover the draft and verification batches.

- **Before a question starts:** the launcher sends six independent probes and checks retrieval, concurrent CUDA graph decoding and accepted MTP tokens. Check `vllm.log`, `parallel_probe.json` and `mtp_probe.json` in the run directory if available. A failed check is not a completed investigation.
- **Port in use:** choose an unused port with `--port`. To use an existing server instead, pass `--served-model` and its port. It must support the OpenAI-style streaming chat endpoint, strict JSON schema output, usage reporting and high reasoning. External serving does not verify that the study configuration is active.
- **Index mismatch or incomplete build:** retain the old files. Rebuild from the intended graph and checkpoint in new paths. Do not edit `ready.json` or disable the checks.
- **Comparing runs:** retain the manifest and journal with the answer. Hardware, model revisions, scheduling and serving software can change generation even at temperature zero.

## Graph provenance

The supplied [nodes](../graph/nodes.csv), [directed edges](../graph/relationships.csv) and [node origins](../graph/provenance/node_origins.csv) describe 393 publications. The [CSV importer](../graph_era/importers.py) strips whitespace around semicolon-separated paper IDs, drops empty IDs and deduplicates them. For each edge, the importer takes the intersection of its endpoints' source sets. These are graph provenance links, not independent verification against the PDFs.

With `graph-era build graph m3d.sqlite --profile m3d`, the expected logical snapshot version is:

```text
42d9551ed6c9a6cea1ba6e628f84389e561554bc40d05cebdee979cf9d5d294b
```

Give each graph and its index separate paths. The [tests](../tests/test_transfer.py) check padded paper IDs, overlapping source sets, graph counts and edge provenance. [Source checksums](../tests/source-hashes.json) pin the study implementation.

## Paper data

Use the workbooks supplied with the paper, not a PDF of the supplementary tables. Run from the repository root. Both workbooks are read locally and left unchanged. The paths below can point to files anywhere on disk.

```bash
python -m pip install -e ".[study]"
python -m examples.prepare_study --data1 inputs/Supplementary_Data_1.xlsx \
  --data2 inputs/Supplementary_Data_2.xlsx --output outputs/study
```

If you already ran the [README command](../README.md#paper-data), reuse its outputs. Choose a new `--output` for another export. Omit `--data2` if only using Supplementary Data 1.

| Paper | Workbook and sheet | Code or output |
| --- | --- | --- |
| Fig. 6a | Data 1, `GR responses` | [Archived scores](../examples/summarize.py); new runs use the [official GRBench questions and graph](benchmarks.md#grbench), not the responses. |
| Fig. 6b | Data 1, `M3D questions` | `m3d.json` maps IDs to prompts for the [five methods](benchmarks.md#m3d); `m3d-questions.json` contains the same 200 prompts for `graph-era ask`. |
| Fig. 6b | Data 1, `M3D responses` | [Aggregate existing results](../examples/summarize.py) by method and question type. |
| Fig. 6c and Extended Data Fig. 4 | Data 1, `Research questions` | `research-questions.json`: 20 prompts in workbook order, including 03 and 12, respectively. Only rows labelled `Question` are exported. |
| Fig. 3b | Data 2, `Paper crosswalk` | [Match](../examples/prepare_study.py) `Evaluation ID` to `paper_id` in [multi-agent](../predictions/extraction_50/final_multi_agent/) and [text-only](../predictions/extraction_50/text_only_single_pass/) predictions. Use the same ID in the reference sheets. |
| Fig. 3b-d | Data 2, `Extraction scores`, `Ablation study`, `Model comparison` | Archived results, not inputs to Graph-ERA. |

The [exporter](../examples/export_questions.py) excludes reference answers, evidence, recorded model outputs and traces. To run either list after [building the M3D index](../README.md#run-graph-era):

```bash
graph-era ask --db m3d.sqlite --index m3d-index --weights "$GRAPH_ERA_GENERATOR" \
  --questions outputs/study/m3d-questions.json --output outputs/m3d-run
graph-era ask --db m3d.sqlite --index m3d-index --weights "$GRAPH_ERA_GENERATOR" \
  --questions outputs/study/research-questions.json --output outputs/research-run
```

The [summary script](../examples/summarize.py) aggregates **existing scores**, including missing responses in the denominator. It reports M3D accuracy by type and overall, and exact match and bootstrap ROUGE-L F1 for the 140 materials science questions in GRBench. The 20 research questions are separate from these accuracy totals. See [benchmark execution and scoring](benchmarks.md) for new predictions, the external GRBench corpus and comparison controllers.

## PDF extraction

The [multi-agent extractor](../extraction/m3d_extractor/pipeline/batch_runner.py) and [50-paper predictions](../predictions/extraction_50/) are separate from Graph-ERA inference. To process new papers, use a separate environment with Java 11+, compatible PyTorch and torchvision, and access to the DocLayout-YOLO-DocStructBench checkpoint used by the [PDF parser](../extraction/m3d_extractor/parsing/pdf_parser.py). Start a local multimodal vLLM server serving Gemma 4 31B IT (4-bit) with context length 65536 and alias `m3d-gemma` on port 8000.

```bash
python -m pip install -r requirements.txt
python extract.py --pdf-dir inputs --output outputs/extraction --served-model m3d-gemma
```

Put PDFs named `paper_001.pdf`, `paper_002.pdf`, etc. in `inputs/` before running the extractor. It writes records to a new directory and does not modify the supplied graph. Continue with [KG construction](construction.md) after reviewing the extracted CSVs.
