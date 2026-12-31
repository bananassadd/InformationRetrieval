"""Precision@5 of picture search: caption only, look only, both.   Usage: python -m bonus.evaluate_images"""
import json
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from bonus.images import METHODS, FigureSearch
from engine import CORPUS, MODEL_NAME, ROOT

K, DATA = 5, os.path.join(ROOT, "eval_data")

if __name__ == "__main__":
    with open(os.path.join(DATA, "queries_figures.json"), encoding="utf-8") as f:
        queries = json.load(f)
    qrels = {(r.query_id, r.file): r.relevant for r in pd.read_csv(os.path.join(DATA, "qrels_figures.csv")).itertuples()}
    search = FigureSearch(SentenceTransformer(MODEL_NAME), pd.read_csv(CORPUS)["arxiv_id"].tolist())
    rows = []
    for q in queries:
        row = {"id": q["id"], "query": q["query"]}
        for m in METHODS:       # a missing judgment raises KeyError instead of silently counting as wrong
            row[m] = sum(qrels[q["id"], r["file"]] for r in search.search(q["query"], K, m)) / K
        rows.append(row)
    table = pd.DataFrame(rows)
    rng, tests = np.random.default_rng(0), {}
    for m in ("caption", "look"):   # paired sign-flip test against "both"
        d = (table["both"] - table[m]).to_numpy()
        flips = (rng.choice([-1, 1], (20000, len(d))) * d).mean(1)
        tests[f"both_vs_{m}"] = {"difference": round(d.mean(), 4), "p": round(float((abs(flips) >= abs(d.mean()) - 1e-12).mean()), 4)}
    result = {"figures": len(search.table), "k": K, "mean_precision": table[METHODS].mean().round(4).to_dict(),
              "tests": tests, "queries": rows}
    with open(os.path.join(DATA, "bonus_figures.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(table.to_string(index=False), "\n", result["mean_precision"], tests)
