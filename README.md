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

## Student response annotation examples

These two MalRuleLib examples pair the question, reference answer, and worked response with the exact Qwen3-4B annotation saved for that response.

| Full student record | Saved step-error annotation |
| --- | --- |
| **First error identified**<br>**Question:** Which is larger: 1/11 or 1/7?<br>**Reference answer:** `1/7`<br>**Worked steps:** `1/11 vs 1/7` → `11 vs 7` → `11 > 7`<br>**Student answer:** `1/11` | the student incorrectly compared the denominators directly without considering that larger denominators result in smaller fractions, needing to instead compare the fractions by finding a common denominator or cross-multiplying to determine which is larger, the direct consequence of this mistake was concluding 1/11 is larger when in fact 1/7 is larger. |
| **First error missed**<br>**Question:** A rope is 4 meters long. You need to cut pieces that are each 9/8 meter. How many pieces can you cut?<br>**Reference answer:** `32/9`<br>**Worked steps:** `(4/1) ÷ (9/8) = (4×9)/(1×8)` → `= 36/8` → `= 9/2`<br>**Student answer:** `9/2` | the student incorrectly simplified 36/8 to 9/2 instead of reducing it to lowest terms, which requires dividing both numerator and denominator by 4, resulting in 9/2 being the correct simplified form, but the problem asks for the number of pieces, which should be a whole number, so the mistake lies in not recognizing that 36/8 simplifies to 4.5, and the correct answer should be 4 pieces, not 9/2. |

In the first example, the annotation catches the comparison error. In the second, simplifying `36/8` to `9/2` is valid. The first error is multiplying by `9/8` instead of its reciprocal, `8/9`. The reference records the exact quotient, `32/9`, which gives three complete pieces.

## Compare clustering methods on the fraction pilot

K-center, k-means, and PCA + k-means all use `k=5`, the saved BGE-M3 embeddings, the same 210 training and 150 held-out responses, and five matched starts.

### Held-out results

| Method | Representation | Radius | Mapped accuracy | NMI | ARI |
| --- | --- | ---: | ---: | ---: | ---: |
| k-center | Full record | 1.0036 | 30.93% | 0.1677 | 0.0617 |
| k-center | Step-error annotation | 0.7897 | 33.20% | 0.3434 | 0.2038 |
| k-means | Full record | 0.8213 | 35.07% | 0.3083 | 0.1719 |
| k-means | Step-error annotation | 0.6452 | 44.00% | 0.5732 | 0.4116 |
| PCA + k-means | Full record | 0.6441 (PCA space) | 35.07% | 0.3144 | 0.1738 |
| PCA + k-means | Step-error annotation | 0.5257 (PCA space) | 47.20% | 0.6166 | 0.4511 |

Rows report means across the five starts. Mapped accuracy uses a one-to-one mapping fitted on training assignments. Radius is the maximum held-out Euclidean distance to a representative or centroid. Use ARI, NMI, and mapped accuracy to compare methods across embedding spaces.

### Run the comparison

At each start, both k-means variants initialize from the same five response IDs selected by farthest-first. PCA + k-means first fits a separate 64-component projection on the training vectors for each representation, then applies it to the held-out vectors and initial centers. K-means fits centroids, so its assignment CSVs leave `center_hash` empty.

```bash
uv run python cluster_pilot.py cluster --k 5 --method k-center \
  --results-dir outputs/fraction-clustering-comparison/k-center
uv run python cluster_pilot.py cluster --k 5 --method k-means \
  --results-dir outputs/fraction-clustering-comparison/k-means
uv run python cluster_pilot.py cluster --k 5 --method pca-k-means \
  --results-dir outputs/fraction-clustering-comparison/pca-k-means
```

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

These scores describe the partitions on the full fraction subset. The table above uses held-out responses. The graph run saves per-seed metrics and assignments under `outputs/fraction-clustering-comparison/leiden/`.

## Project direction

The course-project comparison currently holds the downstream pipeline fixed while comparing two representations of the same MalRuleLib records:

```text
full student record
        vs.
step-error annotation
```

Both representations use the same embedding model. Within each comparison, they also use the same clustering method and evaluation procedure.
