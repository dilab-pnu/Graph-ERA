# Building the M3D knowledge graph

Run the following from a source checkout. The wheel contains the inference library; the extractor, vocabulary, builder and study snapshot live in the repository.

## From paper tables (CPU)

Use Python 3.12 and install the builder in its own environment. This example needs neither PDFs nor a GPU.

```bash
python -m pip install -e ".[builder]"
python -m kg_builder predictions/extraction_50/final_multi_agent outputs/example --expect-papers 50
graph-era build outputs/example outputs/example.sqlite --profile m3d
```

For the included 50-paper prediction set the expected counts are **2,680 nodes and 4,314 relationships**. This is an assembly test, not the full study graph or a gold standard.

For new papers, first [extract the PDFs](study.md#pdf-extraction) and review the results, checking identifiers, layer assignments, units, process targets and any missing figure values against the papers. Pass only retained paper folders. Give each paper a stable unique ID. The builder accepts one folder per paper under the input directory or a single set of tables keyed by `paper_id`. Each folder needs all nine files, with headers even for empty tables. See [example inputs](../predictions/extraction_50/final_multi_agent/).

| Files | Meaning |
| --- | --- |
| `metadata.csv`, `paper_stack.csv` | Bibliographic identity and reported stack |
| `transistor.csv`, `circuit.csv`, `interlayer_dielectric.csv` | Devices, constituent layers, circuits and dielectrics |
| `transistor_process.csv`, `interlayer_dielectric_process.csv` | Operations and their layer or dielectric targets |
| `transistor_performance.csv`, `circuit_performance.csv` | Measured properties and conditions |

```bash
python -m kg_builder outputs/extraction/csv outputs/new-graph
graph-era build outputs/new-graph outputs/new.sqlite --profile m3d
```

The builder groups records by paper. [Entity construction](../kg_builder/records.py) scopes device identifiers to the paper, normalizes names with the [vocabulary](../kg_builder/vocabulary/) and represents ordered material components. [Process grouping](../kg_builder/events.py) separates repeated operations and links a single event to multiple targets only when the input explicitly marks a shared action. Unresolved `FIGURE_NEEDED` values are treated as missing, not measured values. Materials, elements and process methods can be shared across papers. Identical edges are deduplicated; conflicting relationships fail the build.

The [exporter](../kg_builder/__main__.py) filters properties to the [model schema](../graph/schema_model_core.json), checks direction and common source IDs, and writes the two graph CSVs, schema and paper provenance. Use a fresh destination. Inspect and correct extraction errors in the input tables, not in a generated database.

## The 393-paper study

For inference and comparison use **the reviewed snapshot**, not the 50-paper example. To re-export its model-facing fields, validate its directed relationships and build an independent SQLite database:

```bash
python -m kg_builder graph outputs/reviewed --curated --expect-papers 393
graph-era build outputs/reviewed outputs/reviewed.sqlite --profile m3d
```

`--curated` takes reviewed `nodes.csv`, `relationships.csv` and `provenance/node_origins.csv` in the [graph](../graph/) layout. It also accepts full records with additional audit properties, which are excluded from model input. The expected result is 393 papers, 14,956 nodes, 24,556 edges and [this logical hash](study.md#graph-provenance).

This last command checks a **projection**, not a new extraction. The publication corpus was curated over several batches. The source PDFs, historical intermediate tables and human review decisions for all 393 papers are not distributed. The supplied evaluation extractor and fresh predictions on new PDFs cannot by themselves recover those decisions or guarantee identical graph IDs.
