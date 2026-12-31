"""Ranking metrics. `ranking` is a list of doc ids, best first; `rel` maps doc id -> grade (1 or 2)."""
import math


def precision_at(ranking, rel, k=10):
    return sum(d in rel for d in ranking[:k]) / k


def recall_at(ranking, rel, k):
    return sum(d in rel for d in ranking[:k]) / len(rel)


def average_precision(ranking, rel):
    hits, total = 0, 0.0
    for r, d in enumerate(ranking, 1):
        if d in rel:
            hits += 1
            total += hits / r
    return total / len(rel)


def ndcg_at(ranking, rel, k=10):
    dcg = lambda grades: sum((2 ** g - 1) / math.log2(r + 1) for r, g in enumerate(grades, 1))
    ideal = dcg(sorted(rel.values(), reverse=True)[:k])
    return dcg([rel.get(d, 0) for d in ranking[:k]]) / ideal


METRICS = {
    "P@10": lambda r, q: precision_at(r, q, 10),
    "Recall@10": lambda r, q: recall_at(r, q, 10),
    "Recall@50": lambda r, q: recall_at(r, q, 50),
    "MAP": average_precision,
    "nDCG@10": lambda r, q: ndcg_at(r, q, 10),
}


def evaluate(ranking, rel):
    return {name: f(ranking, rel) for name, f in METRICS.items()}
