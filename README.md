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
5. add BGE-M3 embedding generation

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

## Project direction

The course-project comparison currently holds the downstream pipeline fixed while comparing two representations of the same MalRuleLib records:

```text
full student record
        vs.
step-error annotation
```

Both representations will use the same embedding model and metric k-center procedure so that the representation change is the main experimental difference.
