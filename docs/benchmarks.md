# Running the study comparisons

These are research scripts for a **source checkout**. Use one fresh process and output directory per method. Start in the repository root, not inside `benchmarks/`.

| Method | GRBench Academic (MAG) | M3D |
| --- | --- | --- |
| `era` | Typed labels, paper records, graph traversal | Graph-ERA on the M3D snapshot |
| `cot`, `counselor` | Upstream controller with MAG graph | Same controller with the M3D schema |
| `static` | Not evaluated | One ranked seed set, fixed two-hop expansion |
| `vector` | Not evaluated | Passages from full-text PDFs, no KG traversal |

## Preparation and CPU checks

Use a fresh virtual environment. For inference use the [study GPU environment](study.md#gpu-environment) first, then add the extras below. The two controller checkouts are optional for Graph-ERA. Review their terms and code before executing them.

```bash
python -m pip install -e ".[benchmarks,study]"
mkdir -p external inputs outputs
git clone --no-checkout https://github.com/PeterGriffinJin/Graph-CoT.git external/cot
git clone --no-checkout https://github.com/gjq100/Graph-Counselor.git external/counselor
graph-era build graph m3d.sqlite --profile m3d
python -X utf8 -m benchmarks.check cot external/cot m3d.sqlite
python -X utf8 -m benchmarks.check counselor external/counselor m3d.sqlite
```

Skip the build if the [expected snapshot](study.md#graph-provenance) already exists. The checks use real upstream control loops, the M3D projection and a tiny synthetic MAG graph. Scripted generation and synthetic vectors test the interfaces only, **not accuracy**. For the full offline tests also install `.[builder,test]` and run `python -m unittest discover -s tests`.

The [loader](../benchmarks/upstream.py) reads Git objects at [Graph-CoT faea29f](https://github.com/PeterGriffinJin/Graph-CoT/tree/faea29f7a42e32522d0262757729ac66169273fb) or [Graph Counselor 114b24e](https://github.com/gjq100/Graph-Counselor/tree/114b24ef2f5add4b32428c5c755d86bce7456497), not the current working tree. It stages selected modules in a temporary directory and checks changes to function bodies. Do not point it at an untrusted repository.

### Study adaptations

These are controlled comparisons, not the original papers' leaderboard settings. The upstream graph tools, examples, action loops and Counselor reflection logic run locally. The adapters substitute local Qwen, the Qwen tokenizer, and top-one inner-product search over Nemotron vectors. They remove unused imports, switch prompt imports to LangChain Core and restrict literal parsing. The study disables the original `is_halted` step and prompt-length cutoffs; `Finish`, Counselor judgments and its two-reflection setting remain. Monitor unattended runs: the removed cutoffs no longer prevent a stuck controller.

For M3D, the [projection](../benchmarks/projection.py) exports typed nodes, forward and reverse links and source IDs. The [M3D transport](../benchmarks/wire.py) checks the requested completion field, repairs a missing closing bracket only on a complete Finish line and allows one structured retry. GRBench uses the [completion transport](../benchmarks/qwen.py), the upstream sampling arguments, and a seed starting at 17 and incremented per call. No gold answer is passed to either controller. Graph-ERA applies the GRBench output instruction only at final synthesis.

## GPU setup

```bash
export GRAPH_ERA_ENCODER="$PWD/weights/nemotron"
export GRAPH_ERA_GENERATOR="$PWD/weights/qwen"
```

All GPU runs use the [managed vLLM profile](study.md#serving-and-troubleshooting) with Qwen 4, MTP and a separate pinned BF16 Nemotron encoder. For controls use the matching Qwen `tokenizer.json`, selected from `tokenizer-compat/` if present or the checkpoint root, or supply `--tokenizer PATH`. Leave port 8000 free or pass `--port`. Allow enough host RAM for the graph, embeddings and prompt construction as well as GPU memory.

## GRBench

Use the authors' [graph release](https://drive.google.com/drive/folders/1DJIgRZ3G-TOf7h0-Xub5_sE4slBUEqy9) and [question release](https://huggingface.co/datasets/PeterJinGo/GRBench). The study uses **Materials Science**, not the full Academic suite. Save `maple/Materials_Science/graph.json` as `inputs/graph.json` and the JSON Lines test file as `inputs/materials_science.json`. The graph and questions are separate inputs.

| Study file | SHA-256 |
| --- | --- |
| `graph.json` | `d2bf18c5fda071b92d91b2149c6b6dd9b4cf7bcc7dc5818f17400781cc646031` |
| `materials_science.json` | `4e643fc55d417b8af89a0390e7e7766a254e5cb599af6f9b46049b169e0a6725` |

```bash
python -m benchmarks.grbench inputs/materials_science.json outputs/gr.json
python -m benchmarks.catalogue inputs/graph.json outputs/mag-index \
  --encoder "$GRAPH_ERA_ENCODER" --domain "Materials Science"
python -m benchmarks.run grbench era outputs/gr.json outputs/gr-era \
  --graph inputs/graph.json --index outputs/mag-index
for method in cot counselor; do
  python -m benchmarks.run grbench "$method" outputs/gr.json "outputs/gr-$method" \
    --graph inputs/graph.json --index outputs/mag-index --checkout "external/$method"
done
```

The index builder streams the graph, resolves IDs by type and embeds both node and paper views. Allow roughly 75 GB just for the Materials Science vector files, plus the database and temporary space. Re-run the catalogue command with identical inputs to resume verified embedding chunks. Do not run two writers on one index. For another Academic domain, use a separate graph, name, prompt bank and index directory.

### Score new GRBench runs

```bash
for method in era cot counselor; do
  python -m benchmarks.grbench inputs/materials_science.json "outputs/$method-scores.json" \
    --score "outputs/gr-$method" --study-order
done
```

Exact match is case- and punctuation-sensitive. ROUGE-L is F1 without stemming. Scores are fractions; multiply by 100 for percentages. The report includes the arithmetic mean and the median of 1,000 resampled means (seed 17). `--study-order` reproduces the study's resampling order (IDs 120 and 126 last), **not** the order of inference; it does not modify individual scores. Omit it for the release order. Missing files fail scoring unless `--missing-as-zero` is explicitly chosen for an interrupted run. Unanswered items remain in the denominator. Never score a different split against a run.

## M3D

Use the separately supplied Supplementary Data 1 workbook only to export prompts or inspect archived scores. Run the following after building `m3d.sqlite`. Skip indexing if the matching M3D index already exists.

```bash
export SD1="inputs/Supplementary_Data_1.xlsx"
python examples/export_questions.py "$SD1" outputs/m3d.json --with-ids
graph-era index m3d.sqlite m3d-index
python -m benchmarks.run m3d era outputs/m3d.json outputs/m3d-era \
  --graph m3d.sqlite --index m3d-index
for method in cot counselor; do
  python -m benchmarks.run m3d "$method" outputs/m3d.json "outputs/m3d-$method" \
    --graph m3d.sqlite --index m3d-index --checkout "external/$method"
done
python -m benchmarks.run m3d static outputs/m3d.json outputs/m3d-static --graph graph
```

Static 2-hop indexes node and paper views independently, combines normalized scores, expands the top 20 seeds from 30 candidates, and ranks incident paths with lexical edge scores. The vector control requires **authorized full texts**. Export a source inventory first, then place one matching PDF per ID (for example `M3D_0001.pdf`) under `inputs/pdfs/`.

```bash
python -m benchmarks.pages m3d.sqlite outputs/papers.json
python -m benchmarks.pages m3d.sqlite outputs/pages.jsonl --pdf-dir inputs/pdfs
python -m benchmarks.run m3d vector outputs/m3d.json outputs/m3d-vector --graph outputs/pages.jsonl
```

Vector RAG uses 384-token page windows, 64-token overlap and 256 candidates. Different PDF versions or text extraction can change rankings. Both single-call methods pack complete records within the study's 258,048-token content budget. They do not use the Graph-ERA controller.

**Evaluation boundary.** New M3D answers require record-level assessment against the graph, including units, conditions and attribution. Do not apply GRBench string matching. `python examples/summarize.py "$SD1"` aggregates existing assessments only. The release uses trimmed paper IDs throughout. The archived M3D Graph-ERA evaluation was rerun after provenance cleanup; the two upstream controls predate that cleanup. Rerunning these commands is a new comparison, not a guarantee of identical historical traces.

## Outputs

The input is an ID-to-question JSON object, not an answer sheet. Each invocation writes a manifest, probe results, per-question evidence or journals, `*.result.json` files keyed by `qid` and a summary. Filenames use zero-based run order, not question IDs. Graph-ERA also checks journal replay. A synthetic probe checks concurrent decoding and accepted MTP tokens before any study question. The first six questions run before the rest; execution failures or interruptions in that batch stop the run. Use `--limit 6` and a separate output directory for a pilot. Keep logs, indices, original PDFs and text extracts private.
