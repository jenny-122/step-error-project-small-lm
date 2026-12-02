# Step-Error Project: Small Language Models for Misconception Discovery

This repository is a paper-inspired implementation and extension of *The Error Is the Signal: Misconception Discovery via Step-Error Annotation Clustering*.

The project reimplements selected parts of the experimental design from the published paper and adapts them for smaller annotation models and metric k-center experiments. The paper-listed experiment repository is currently unavailable at its linked GitHub URL, so this repository should not be treated as a reproduction of the authors' implementation.

## Sources

- Experimental design: [*The Error Is the Signal: Misconception Discovery via Step-Error Annotation Clustering*](https://aclanthology.org/2026.aacl-long.221/)
- Paper-listed code URL: [sonkar-lab/llm_misconception_discovery](https://github.com/sonkar-lab/llm_misconception_discovery)
- Dataset: [MalRuleLib](https://github.com/sonkar-lab/malrulelib) — 101 executable mathematical misconception families

## Current stage

The current development branch focuses on the embedding stage:

1. set up a reproducible Python environment with `uv`
2. download a pinned version of the MalRuleLib data
3. detect CUDA, Apple MPS, or CPU
4. verify the local setup
5. generate BGE-M3 embeddings

The downstream k-center and evaluation stages will be added after the embedding path is working.

## Setup

Install `uv` if it is not already available, then from the repository root run:

```bash
uv sync
uv run python get_data.py
uv run python verify_setup.py
```

`uv sync` creates the project environment and installs the dependencies declared in `pyproject.toml`.

The repository follows the device-selection pattern used in the `reproduce` branch of `bert-spike`:

```text
CUDA available?  -> cuda
otherwise MPS?   -> mps
otherwise        -> cpu
```

This matters for embedding generation and later local model inference. On the Linux CUDA setup, `uv` uses the PyTorch CUDA 12.8 index. On Apple Silicon, the regular PyTorch build can use MPS.

## Dataset

Run:

```bash
uv run python get_data.py
```

The script downloads these files from MalRuleLib:

```text
data/malrulelib/raw_data.csv
data/malrulelib/experiment_pairs.csv
```

The download is pinned to MalRuleLib commit:

```text
8ddedfb637405ae1dc7483b068e3df39b9b7b575
```

The dataset directory is intentionally excluded by `.gitignore`. The source and exact upstream commit are tracked instead of committing a separate copy of the data.

If the files are already present, `get_data.py` leaves them in place.

## Verify the setup

Run:

```bash
uv run python verify_setup.py
```

The verification script reports:

- Python and PyTorch versions
- selected device
- CUDA GPU and VRAM when applicable
- MPS availability on Apple Silicon
- MalRuleLib row count and available columns

If the dataset is missing, it points back to `get_data.py`.

## Generate embeddings

From the repository root, run:

```bash
uv run python embed_records.py
```

This embeds the incorrect responses in `data/malrulelib/raw_data.csv`. The
full-record input uses the problem, reference answer, student answer, and concise
student trace, with explicit MalRuleLib diagnostic markers removed. The encoder
downloads BGE-M3 on first use and produces L2-normalized dense vectors. For a
small trial, pass `--limit 8 --output data/embeddings/smoke.npz`.

To embed both representations, supply a CSV with `problem_hash` and
`step_error_annotation` columns. The script embeds both representations for
the records represented in that CSV, in the same order.

```bash
uv run python embed_records.py --annotations data/annotations.csv --output data/embeddings/paired.npz
```

The default output is `data/embeddings/bge-m3.npz`. Each archive contains
`full_record`, `problem_hash`, `template_id`, `malrule_id`, and `model`.
Paired archives also contain `step_error_annotation`. Load the archive with
`numpy.load` and use the matching row positions to associate vectors with
record metadata. Existing archives at the selected output path are replaced
after encoding completes.

## Run the fraction k-center pilot

The pilot uses the five fraction misconception families with the most named
templates. It holds out 30% of the distinct template names, rounded up, and
sets `k` to five. With the pinned data, this yields 210 training responses
and 150 test responses. Both representations share the split and the starting
record for each of five farthest-first runs.

With a local Ollama service running, use:

```bash
ollama pull hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M
uv run python run_kcenter_pilot.py prepare
uv run python run_kcenter_pilot.py annotate
uv run python embed_records.py --annotations outputs/kcenter-pilot/annotations.csv --output outputs/kcenter-pilot/paired.npz
uv run python run_kcenter_pilot.py cluster
```

The annotation stage resumes from rows already saved in `annotations.csv`.
It uses a local Qwen3-4B Q4_K_M checkpoint and a prompt adapted from Appendix
L.1 of the source paper. The cluster stage fits on training embeddings and
fits the cluster-to-family mapping using training labels. It writes per-seed
scores to `metrics.csv`, mean scores to `metrics_mean.csv`, and per-response
predictions and center distances to `assignments.csv` in `outputs/kcenter-pilot/`.

### Fraction pilot results

The pilot used 360 responses from five MalRuleLib fraction misconception
families, with `k = 5`. The split held out 9 of 28 template names (210
training responses and 150 test responses). Both representations used
L2-normalized BGE-M3 embeddings and Euclidean distance. The annotation-only
condition used Qwen3-4B Q4_K_M annotations.

| Representation | Held-out ACC | NMI | ARI | Held-out radius ↓ |
| --- | ---: | ---: | ---: | ---: |
| Full student record | 30.9% | 0.168 | 0.062 | 1.004 |
| Step-error annotation only | 33.2% | 0.343 | 0.204 | 0.790 |

These are means over five matched starts on one template split. The
[per-seed metrics](results/fraction-kcenter-pilot.csv) also include the
training radius. Centers and the cluster-to-family mapping were fitted on
training responses. The [split manifest](results/fraction-kcenter-selection.csv)
records the response IDs, gold families, template names, and train/test
assignments for this run.

Annotation embeddings had higher NMI and ARI and lower held-out radius on
all five starts. Mapped accuracy improved on two starts, tied on two, and
fell on one. On seed `1337`, one annotation cluster grouped 38 of 40
denominator-only comparison errors and all 30 numerator-only comparison
errors. In a separate division example (`7bb4f02c`), Qwen blamed the valid
simplification of `36/8` to `9/2`. The first wrong step was multiplying by
`9/8` instead of its reciprocal. The pilot covers one split and five
families, and annotation fidelity was spot-checked.

## Project direction

The course-project comparison currently holds the downstream pipeline fixed while comparing two representations of the same MalRuleLib records:

```text
full student record
        vs.
step-error annotation
```

Both representations use the same embedding model and metric k-center procedure so that the representation change is the main experimental difference.
