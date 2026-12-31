"""Loads the ground truth and builds (or reuses) the feature table for the 20 evaluation queries."""
import csv
import json
import os

import numpy as np

from ltr.features import NAMES, FeatureExtractor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "eval_data")
MODEL_PATH = os.path.join(ROOT, "ltr", "model.json")


def load_queries():
    with open(os.path.join(EVAL, "queries.json"), encoding="utf-8") as f:
        return json.load(f)


def load_qrels(engine):
    """query id -> {row number: grade}"""
    row = {a: i for i, a in enumerate(engine.df["arxiv_id"])}
    qrels = {}
    with open(os.path.join(EVAL, "qrels.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            qrels.setdefault(r["query_id"], {})[row[r["arxiv_id"]]] = int(r["grade"])
    return qrels


def build(engine):
    """X, y, groups (query index per row) plus the analysed queries, for all 20 x 494 pairs."""
    fx = FeatureExtractor(engine)
    queries, qrels = load_queries(), load_qrels(engine)
    states = [engine.analyse(q["query"]) for q in queries]
    n = len(engine.documents)
    X = np.vstack([fx.matrix(s) for s in states])
    y = np.array([qrels[q["id"]].get(i, 0) for q in queries for i in range(n)], dtype=float)
    return X, y, np.repeat(np.arange(len(queries)), n), queries, qrels, states


def write_feature_table(path, X, y, queries, engine):
    """The exact training matrix as a CSV, for inspection."""
    n = len(engine.documents)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["query_id", "arxiv_id", "grade"] + NAMES)
        for k in range(len(y)):
            w.writerow([queries[k // n]["id"], engine.df["arxiv_id"][k % n], int(y[k])] + [f"{v:.5g}" for v in X[k]])
