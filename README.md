# Step-Error Project: Small Language Models for Misconception Discovery

This repository is a paper-inspired implementation and extension of *The Error Is the Signal: Misconception Discovery via Step-Error Annotation Clustering*.

The project reimplements selected parts of the experimental design from the published paper and adapts them for smaller annotation models and metric k-center experiments. The paper-listed experiment repository is currently unavailable at its linked GitHub URL, so this repository should not be treated as a reproduction of the authors' implementation.

## Sources

- Experimental design: [*The Error Is the Signal: Misconception Discovery via Step-Error Annotation Clustering*](https://aclanthology.org/2026.aacl-long.221/)
- Paper-listed code URL: [sonkar-lab/llm_misconception_discovery](https://github.com/sonkar-lab/llm_misconception_discovery)
- Dataset: [MalRuleLib](https://github.com/sonkar-lab/malrulelib) — 101 executable mathematical misconception families

## Current stage

The current development branch builds embeddings and runs a fraction clustering pilot:

1. set up a reproducible Python environment with `uv`
2. download a pinned version of the MalRuleLib data
3. detect CUDA, Apple MPS, or CPU
4. verify the local setup
5. generate BGE-M3 embeddings and compare k-center cluster counts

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

## Run the fraction k-center pilot

The pilot uses 360 incorrect responses from the five MalRuleLib fraction families with the most named templates. It holds out 9 of 28 template names for testing, leaving 210 responses for training and 150 for testing.

With a local Ollama service running, prepare the split, generate Qwen3-4B annotations, and embed both the full records and annotations with BGE-M3.

```bash
ollama pull hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M
uv run python cluster_pilot.py prepare
uv run python cluster_pilot.py annotate
uv run python embed_records.py --annotations outputs/kcenter-pilot/annotations.csv --output outputs/kcenter-pilot/paired.npz
```

Once `paired.npz` exists, run the sweep directly. By default it evaluates `k = 5, 10, 20, 50, 100`. Pass `--k 5 10` to run a subset.

```bash
uv run python cluster_pilot.py cluster
```

Both representations share the split and the five starting records. Farthest-first selects centers from the training responses. For each `k`, held-out accuracy uses each cluster's majority training label, so multiple clusters can predict the same family. The runner also reports the original one-to-one accuracy when `k` equals the number of families. That score permits a direct comparison with the original `k = 5` pilot.

The sweep writes per-seed metrics to `metrics_by_k.csv`, averages to `metrics_by_k_mean.csv`, and per-response cluster assignments to `assignments_by_k.csv` inside `outputs/kcenter-pilot/`.

## Compare clustering methods on the fraction pilot

Use the saved pilot split and paired BGE-M3 embeddings for both methods. Each fit uses the same 210 training responses, and the scores use the same 150 held-out responses. At each of the five matched starts, k-means starts from the five representatives selected by farthest-first and then updates them as centroids.

```bash
uv run python cluster_pilot.py cluster --k 5 --method k-center \
  --results-dir outputs/fraction-clustering-comparison/k-center
uv run python cluster_pilot.py cluster --k 5 --method k-means \
  --results-dir outputs/fraction-clustering-comparison/k-means
```

Held-out means across the five starts:

| Method | Representation | Radius | Mapped accuracy | NMI | ARI |
| --- | --- | ---: | ---: | ---: | ---: |
| k-center | Full record | 1.0036 | 30.93% | 0.1677 | 0.0617 |
| k-center | Step-error annotation | 0.7897 | 33.20% | 0.3434 | 0.2038 |
| k-means | Full record | 0.8213 | 35.07% | 0.3083 | 0.1719 |
| k-means | Step-error annotation | 0.6452 | 44.00% | 0.5732 | 0.4116 |

Mapped accuracy uses the same one-to-one mapping procedure, fitted on training assignments. The held-out radius measures the maximum Euclidean distance to the assigned representative or centroid. K-center selects actual responses, while k-means can place centroids anywhere in the embedding space. The k-means assignment CSV therefore leaves `center_hash` empty.

### PCA + k-means

Fit a separate 64-component PCA projection for each representation using only the 210 training responses. Project the held-out responses with that same transform. K-means starts from the same response IDs as the full-dimensional comparison, projected into PCA space.

```bash
uv run python cluster_pilot.py cluster --k 5 --method pca-k-means \
  --results-dir outputs/fraction-clustering-comparison/pca-k-means
```

Held-out means across the same five starts:

| Representation | Radius in PCA space | Mapped accuracy | NMI | ARI |
| --- | ---: | ---: | ---: | ---: |
| Full record | 0.6441 | 35.07% | 0.3144 | 0.1738 |
| Step-error annotation | 0.5257 | 47.20% | 0.6166 | 0.4511 |

Use ARI, NMI, and mapped accuracy to compare against the full-dimensional runs. The radius above is measured in the 64-dimensional projection.

### Exploratory Leiden clustering

Build a cosine 20-nearest-neighbor graph over all 360 saved embeddings for each representation. Keep an undirected edge if either response is among the other's nearest neighbors and their cosine similarity is positive. Run Leiden with weighted modularity at resolution 1.0. The method determines the cluster count, and the misconception labels are used only to score the resulting partition.

```bash
uv run --extra leiden python cluster_leiden.py
```

Means across the five seeds, scored on the same 360 responses used to build the graphs:

| Representation | Clusters | NMI | ARI |
| --- | ---: | ---: | ---: |
| Full record | 9 | 0.4799 | 0.3216 |
| Step-error annotation | 6 | 0.7549 | 0.6760 |

These scores describe the partitions on the full fraction subset. The tables above use held-out responses. The graph run saves per-seed metrics and assignments under `outputs/fraction-clustering-comparison/leiden/`.

## Project direction

The course-project comparison currently holds the downstream pipeline fixed while comparing two representations of the same MalRuleLib records:

```text
full student record
        vs.
step-error annotation
```

Both representations will use the same embedding model and metric k-center procedure so that the representation change is the main experimental difference.
