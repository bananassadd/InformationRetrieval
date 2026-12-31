"""Run with: python test_ltr.py"""
import json
import math

import numpy as np

import search_utils as su
from engine import SearchEngine
from ltr import data, metrics
from ltr.ranker import LearnedRanker


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond


# metrics against hand-computed values
rel = {1: 2, 2: 1, 9: 1}
rank = [1, 5, 2, 6, 7]
check("P@5", metrics.precision_at(rank, rel, 5) == 2 / 5)
check("Recall@5", metrics.recall_at(rank, rel, 5) == 2 / 3)
check("AP", math.isclose(metrics.average_precision(rank, rel), (1 + 2 / 3) / 3))
check("nDCG", math.isclose(metrics.ndcg_at(rank, rel, 5), (3 + 1 / 2) / (3 + 1 / math.log2(3) + 1 / 2)))
check("perfect nDCG is 1", math.isclose(metrics.ndcg_at([1, 2, 9], rel), 1))

e = SearchEngine()
r = LearnedRanker(e)

# the engine must still rank like the Phase 1 app.py (its scoring code, repeated here)
for q in ["machine translation evaluation", "sentimant anaylsis", "NER", '"beam search" decoding']:
    s = e.analyse(q)
    b = list(e.bm25.get_scores(s.tokens))
    old = su.rrf(b, s.dense.tolist(), k=60)
    whole = su.normalize(s.shown)
    if not s.phrases and len(whole.split()) > 1:
        old = [m + (1 / 60 if su.contains_phrase(e.docs_norm[i], whole) else 0) for i, m in enumerate(old)]
    old_top = sorted(range(len(old)), key=lambda i: old[i], reverse=True)[:10]
    check(f"Phase 1 ranking unchanged: {q}", e.order(e.phase1_scores(s))[:10] == old_top)

# judgments
queries, qrels = data.load_queries(), data.load_qrels(e)
types = [q["type"] for q in queries]
check("20 queries, 5 per type", len(queries) == 20 and all(types.count(t) == 5 for t in set(types)))
check("at least 20 relevant papers each", min(len(v) for v in qrels.values()) >= 20)

# features and explanations, including odd input
for q in ["a", "the of and", "zzzzqqq", "x" * 300, "Müller 2024 !!!", queries[0]["query"]]:
    score, contrib, X = r.score(e.analyse(q))
    check(f"finite features: {q[:20]!r}", np.isfinite(X).all() and np.isfinite(score).all())
    base = score - contrib.sum(1)
    check("contributions add up to the score", np.allclose(base, base[0], atol=1e-6))

# the GUI ranker reproduces the reported held-out rankings
results = json.load(open("eval_data/results.json", encoding="utf-8"))
for i, q in enumerate(queries):
    score, _, _ = r.score(e.analyse(q["query"]))
    got = metrics.evaluate(e.order(score), qrels[q["id"]])
    want = results["per_query"][results["chosen"]][i]
    assert all(math.isclose(got[m], want[m], abs_tol=1e-9) for m in want), q["id"]
check("GUI ranking equals the reported ranking for all 20 queries", True)
print("\nALL TESTS PASSED")
