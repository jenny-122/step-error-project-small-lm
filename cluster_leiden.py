import argparse
from pathlib import Path
from random import Random

import igraph as ig
import numpy as np
import pandas as pd
from scipy.sparse import triu
from sklearn.neighbors import NearestNeighbors

from cluster_pilot import FAMILY, ID, OUTPUT_DIR, SEEDS, load_pilot_embeddings
from evaluate_clusters import partition_agreement


def cosine_neighbor_graph(vectors, neighbors):
    model = NearestNeighbors(n_neighbors=neighbors, metric="cosine").fit(vectors)
    similarities = model.kneighbors_graph(mode="distance")
    similarities.data = np.clip(1 - similarities.data, 0, 1)
    similarities.eliminate_zeros()
    edges = triu(similarities.maximum(similarities.T), k=1, format="coo")
    graph = ig.Graph(n=len(vectors), edges=list(zip(edges.row.tolist(), edges.col.tolist())))
    graph.es["similarity"] = edges.data.tolist()
    return graph


def main():
    parser = argparse.ArgumentParser(description="cluster the saved pilot embeddings with Leiden")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="directory with selection.csv and paired.npz")
    parser.add_argument("--results-dir", type=Path, default=Path("outputs/fraction-clustering-comparison/leiden"))
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--resolution", type=float, default=1.0)
    args = parser.parse_args()

    selection, models = load_pilot_embeddings(args.output_dir)
    if not 1 <= args.neighbors < len(selection):
        parser.error("--neighbors must be between 1 and the number of responses minus 1")
    if not np.isfinite(args.resolution) or args.resolution <= 0:
        parser.error("--resolution must be positive and finite")

    scores = []
    assignments = []
    for representation, vectors in models.items():
        graph = cosine_neighbor_graph(vectors, args.neighbors)
        for seed in SEEDS:
            ig.set_random_number_generator(Random(seed))
            partition = graph.community_leiden(
                objective_function="modularity", weights="similarity", resolution=args.resolution
            )
            scores.append({
                "representation": representation,
                "seed": seed,
                "neighbors": args.neighbors,
                "resolution": args.resolution,
                "clusters": len(partition),
                **partition_agreement(selection[FAMILY], partition.membership),
            })
            assignments.append(selection[[ID]].assign(
                representation=representation, seed=seed, cluster=partition.membership,
            ))

    args.results_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(scores)
    metrics.to_csv(args.results_dir / "metrics.csv", index=False)
    pd.concat(assignments, ignore_index=True).to_csv(args.results_dir / "assignments.csv", index=False)
    summary = metrics.groupby("representation")[["clusters", "nmi", "ari"]].mean()
    summary.to_csv(args.results_dir / "metrics_mean.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
