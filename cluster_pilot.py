import argparse
import csv
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit

from embed_records import ANNOTATION, DATASET, ID, RECORD_FIELDS, clean_student_steps, read_indexed_csv
from evaluate_clusters import score_partition


MODEL = "hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OUTPUT_DIR = Path("outputs/kcenter-pilot")
SEEDS = (42, 123, 456, 789, 1337)
DEFAULT_K = (5, 10, 20, 50, 100)
PCA_COMPONENTS = 64
FAMILY = "malrule_id"
TEMPLATE = "template"
FILE_COLUMNS = [ID, FAMILY, TEMPLATE, "split"]

# adapted from Appendix L.1 of https://aclanthology.org/2026.aacl-long.221/.
SYSTEM_PROMPT = (
    "Find the first mathematical operation that goes wrong in this worked student solution. "
    "In two or three sentences, explain the operation the student performed, the operation "
    "they needed instead, and the direct consequence of the mistake. Refer to the mathematics "
    "itself, without step numbers, speculation about intent, or error-category names. Leave out "
    "the setup and correct work. Use consistent wording for the same mistake across examples. "
    "Return only a plain-text paragraph."
)


def prepare(output):
    records = read_indexed_csv(
        DATASET, [ID, FAMILY, TEMPLATE, "category", "answers_differ"]
    )
    fractions = records.loc[
        records["category"].eq("fractions") & records["answers_differ"].str.lower().eq("true")
    ]
    coverage = fractions.groupby(FAMILY)[TEMPLATE].nunique().reset_index(name="template_count")
    coverage = coverage.sort_values(["template_count", FAMILY], ascending=[False, True])
    families = coverage.head(5)[FAMILY]
    pilot = fractions.loc[fractions[FAMILY].isin(families)].copy().reset_index(drop=True)
    if len(families) != 5 or pilot[TEMPLATE].eq("").any():
        raise ValueError("expected five fraction families with named problem templates")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train, test = next(splitter.split(pilot, groups=pilot[TEMPLATE]))
    if any(set(pilot.iloc[part][FAMILY]) != set(families) for part in (train, test)):
        raise ValueError("each pilot family must be represented in both splits")
    pilot["split"] = "train"
    pilot.loc[test, "split"] = "test"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "selection.csv"
    if path.exists():
        existing = read_indexed_csv(path, FILE_COLUMNS)
        if not existing[FILE_COLUMNS].equals(pilot[FILE_COLUMNS]):
            raise ValueError(f"{path} already has a different selection")
    else:
        pilot[FILE_COLUMNS].to_csv(path, index=False)
    print(f"Selected {len(pilot)} responses across five families ({len(train)} train, {len(test)} test).")


def generate_annotation(fields):
    problem, correct, answer, trace = fields
    steps = "\n".join(clean_student_steps(trace))
    prompt = (
        f"Problem: {problem}\nReference answer: {correct}\n"
        f"Student answer: {answer}\nStudent work:\n{steps}"
    )
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "keep_alive": "5m",
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 256},
    }
    request = Request(
        OLLAMA_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    text = result["message"]["content"].strip()
    if result.get("done_reason") != "stop" or not text or "<think>" in text:
        raise ValueError("Ollama returned an empty, truncated, or malformed annotation")
    return text


def annotate(output, workers):
    selection = read_indexed_csv(output / "selection.csv", FILE_COLUMNS)
    source = read_indexed_csv(DATASET, [ID, *RECORD_FIELDS]).set_index(ID)
    path = output / "annotations.csv"
    columns = [ID, ANNOTATION]
    with path.open("a+", encoding="utf-8", newline="") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if file.tell():
            saved = read_indexed_csv(path, columns)
            if saved[ANNOTATION].str.strip().eq("").any() or not saved[ID].isin(selection[ID]).all():
                raise ValueError(f"{path} contains incomplete or unexpected records")
            completed = set(saved[ID])
        else:
            completed = set()
        writer = csv.DictWriter(file, fieldnames=columns)
        if not file.tell():
            writer.writeheader()
            file.flush()
        remaining = selection.loc[~selection[ID].isin(completed), ID]
        print(f"{len(completed)} annotations cached, {len(remaining)} to generate.", flush=True)
        rows = source.loc[remaining, RECORD_FIELDS].itertuples(name=None)
        failures = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(generate_annotation, fields): record_id for record_id, *fields in rows}
            for future in as_completed(pending):
                record_id = pending[future]
                try:
                    annotation = future.result()
                except (OSError, ValueError, KeyError) as error:
                    failures.append((record_id, str(error)))
                    continue
                writer.writerow({ID: record_id, ANNOTATION: annotation})
                file.flush()
                completed.add(record_id)
                if len(completed) % 25 == 0 or len(completed) == len(selection):
                    print(f"Saved {len(completed)}/{len(selection)} annotations.", flush=True)
        if failures:
            record_id, error = failures[0]
            raise ValueError(f"{len(failures)} annotations failed, starting with {record_id}: {error}")


def farthest_first(vectors, k, first):
    centers = [first]
    nearest = cdist(vectors, vectors[[first]], metric="euclidean").ravel()
    while len(centers) < k:
        nearest[centers] = -np.inf
        index = int(nearest.argmax())
        centers.append(index)
        distances = cdist(vectors, vectors[[index]], metric="euclidean").ravel()
        nearest = np.minimum(nearest, distances)
    return np.asarray(centers)


def load_pilot_embeddings(output):
    selection = read_indexed_csv(output / "selection.csv", FILE_COLUMNS).set_index(ID)
    with np.load(output / "paired.npz", allow_pickle=False) as archive:
        record_ids = archive[ID]
        if len(record_ids) != len(selection) or set(record_ids) != set(selection.index):
            raise ValueError("the paired embeddings must cover the frozen pilot selection exactly")
        selection = selection.loc[record_ids].reset_index()
        if not np.array_equal(archive[FAMILY], selection[FAMILY]):
            raise ValueError("embedding metadata and the pilot selection disagree")
        models = {key: archive[key] for key in ("full_record", ANNOTATION)}
    for representation, vectors in models.items():
        if vectors.ndim != 2 or len(vectors) != len(selection) or not np.isfinite(vectors).all():
            raise ValueError(f"invalid vectors for {representation}")
    return selection, models


def cluster(output, k_values, method="k-center", results_dir=None):
    selection, models = load_pilot_embeddings(output)
    record_ids = selection[ID].to_numpy()
    train = selection["split"].eq("train").to_numpy()
    test = selection["split"].eq("test").to_numpy()
    if not np.all(train | test) or set(selection.loc[train, TEMPLATE]) & set(selection.loc[test, TEMPLATE]):
        raise ValueError("invalid split or a problem template is shared across train and test")
    family_names, labels = np.unique(selection[FAMILY], return_inverse=True)
    family_count = len(family_names)
    if not train.any() or not test.any() or set(labels[train]) != set(labels[test]):
        raise ValueError("train and test must each cover every pilot family")
    if max(k_values) > train.sum():
        raise ValueError(f"k cannot exceed the {train.sum()} training responses")

    clustering_vectors = models
    if method == "pca-k-means":
        clustering_vectors = {}
        for representation, vectors in models.items():
            pca = PCA(n_components=PCA_COMPONENTS, svd_solver="full")
            pca.fit(vectors[train])
            clustering_vectors[representation] = pca.transform(vectors)

    metrics = []
    assignments = []
    for seed in SEEDS:
        first = np.random.default_rng(seed).integers(train.sum())
        for representation, vectors in models.items():
            training_vectors = vectors[train]
            centers = farthest_first(training_vectors, max(k_values), first)
            center_hashes = record_ids[train][centers]
            if method == "k-center":
                distances = cdist(vectors, training_vectors[centers], metric="euclidean")
            for k in k_values:
                if method in ("k-means", "pca-k-means"):
                    # reuse the original representative rows after any projection
                    fit_vectors = clustering_vectors[representation]
                    fit_training = fit_vectors[train]
                    initial_centers = fit_training[centers[:k]]
                    model = KMeans(n_clusters=k, init=initial_centers, n_init=1, random_state=seed)
                    model.fit(fit_training)
                    distances_at_k = cdist(fit_vectors, model.cluster_centers_, metric="euclidean")
                else:
                    distances_at_k = distances[:, :k]
                assigned = distances_at_k.argmin(axis=1)
                nearest = distances_at_k[np.arange(len(selection)), assigned]
                scores, predictions = score_partition(
                    assigned, nearest, labels, train, test, k, family_count
                )
                metrics.append({
                    "seed": seed,
                    "representation": representation,
                    "k": k,
                    "start_hash": center_hashes[0],
                    **scores,
                })
                assignments.append(selection.assign(
                    seed=seed,
                    representation=representation,
                    k=k,
                    cluster=assigned,
                    center_hash=center_hashes[assigned] if method == "k-center" else "",
                    distance=nearest,
                    mapped_family=family_names[predictions],
                ))
    if results_dir is None:
        results_dir = output if method == "k-center" else output / method
    results_dir.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(metrics)
    scores.to_csv(results_dir / "metrics_by_k.csv", index=False)
    pd.concat(assignments, ignore_index=True).to_csv(results_dir / "assignments_by_k.csv", index=False)
    columns = [
        "train_radius", "test_radius", "test_majority_acc", "test_one_to_one_acc",
        "test_nmi", "test_ari",
    ]
    summary = scores.groupby(["k", "representation"])[columns].mean()
    summary.to_csv(results_dir / "metrics_by_k_mean.csv")
    print(summary.round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description="Run the MalRuleLib fraction pilot.")
    parser.add_argument("stage", choices=("prepare", "annotate", "cluster"))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=4, help="parallel Ollama requests")
    parser.add_argument("--k", type=int, nargs="+", help="cluster counts (default: 5 10 20 50 100)")
    parser.add_argument(
        "--method", choices=("k-center", "k-means", "pca-k-means"),
        help="clustering method (default: k-center)",
    )
    parser.add_argument("--results-dir", type=Path, help="destination for clustering CSVs")
    args = parser.parse_args()
    if args.stage != "cluster" and (args.method is not None or args.results_dir is not None):
        parser.error("--method and --results-dir apply only to the cluster stage")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.k is not None:
        if args.stage != "cluster":
            parser.error("--k applies only to the cluster stage")
        if min(args.k) < 1:
            parser.error("--k values must be positive")
    if args.stage == "prepare":
        prepare(args.output_dir)
    elif args.stage == "annotate":
        annotate(args.output_dir, args.workers)
    else:
        method = args.method or "k-center"
        cluster(args.output_dir, sorted(set(args.k or DEFAULT_K)), method, args.results_dir)


if __name__ == "__main__":
    main()
