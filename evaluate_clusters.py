import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def partition_agreement(labels, assigned):
    return {
        "nmi": normalized_mutual_info_score(labels, assigned),
        "ari": adjusted_rand_score(labels, assigned),
    }


def score_partition(assigned, nearest, labels, train, test, k, family_count):
    counts = np.zeros((k, family_count), dtype=int)
    np.add.at(counts, (assigned[train], labels[train]), 1)
    predictions = counts.argmax(axis=1)[assigned]

    one_to_one_acc = np.nan
    if k == family_count:
        clusters, mapped = linear_sum_assignment(counts, maximize=True)
        mapping = np.empty(k, dtype=int)
        mapping[clusters] = mapped
        one_to_one_acc = np.mean(mapping[assigned[test]] == labels[test])

    agreement = partition_agreement(labels[test], assigned[test])
    scores = {
        "train_radius": nearest[train].max(),
        "test_radius": nearest[test].max(),
        "test_majority_acc": np.mean(predictions[test] == labels[test]),
        "test_one_to_one_acc": one_to_one_acc,
        "test_nmi": agreement["nmi"],
        "test_ari": agreement["ari"],
    }
    return scores, predictions
