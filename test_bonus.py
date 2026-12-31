"""Run with: python test_bonus.py   Checks the bonus track: Arabic queries, diversity and session re-ranking."""
import json
import math
import os

import numpy as np

from bonus import arabic, rerank
from bonus.evaluate import alpha_ndcg
from engine import SearchEngine
from ltr import data, metrics
from ltr.ranker import LearnedRanker


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond


# diversity and session, on a tiny example: papers 0 and 1 are identical, 2 is different
emb = np.array([[1, 0], [1, 0], [0, 1], [.6, .8]], dtype=float)
score = np.array([1.0, .95, .8, 0.0])
check("diversity skips the duplicate", rerank.diversify([0, 1, 2, 3], score, emb, .5)[0][:2] == [0, 2])
check("lambda 1 keeps the order", rerank.diversify([0, 1, 2, 3], score, emb, 1.0)[0] == [0, 1, 2, 3])
check("the session pulls its topic up", rerank.personalize([0, 1, 2, 3], score, emb, np.array([0, 1.]), .5)[0][0] == 2)
check("an empty session changes nothing", rerank.personalize([0, 1, 2, 3], score, emb, rerank.profile([]))[0] == [0, 1, 2, 3])
check("papers outside the pool never enter", rerank.personalize([0, 1, 2, 3], score, emb, np.array([0, 1.]), .9, pool=2)[0][2:] == [2, 3])
check("no result at all is fine", rerank.diversify([], score, emb)[0] == [] )
latest = rerank.profile([emb[0], emb[2]])
check("the latest query counts most", latest[1] > latest[0])
check("alpha-nDCG of a perfect order is 1", math.isclose(alpha_ndcg([0, 2, 1], {0: 1, 1: 1, 2: 1}, ["a", "a", "b"]), 1))

# Arabic
check("script detection", arabic.is_arabic("ما هو BERT") and not arabic.is_arabic("what is BERT"))
check("letter variants compare equal", arabic.clean("الإجابَة") == arabic.clean("الاجابه"))
e, tr = SearchEngine(), arabic.Translator()
r = LearnedRanker(e)
queries, qrels = {q["id"]: q["query"] for q in data.load_queries()}, data.load_qrels(e)
saved = json.load(open("eval_data/bonus_arabic.json", encoding="utf-8"))
for i, k in enumerate(saved["ids"]):
    text = saved["texts"][k]["arabic"]
    s, _, _ = r.score(e.analyse(tr.translate(text)), held_out_for=queries[k])
    assert math.isclose(metrics.evaluate(e.order(s), qrels[k])["nDCG@10"], saved["rows"]["translate"][i]["nDCG@10"], abs_tol=1e-9), k
check("the GUI route reproduces the reported Arabic results", True)

# re-rankers only reorder
s = r.score(e.analyse("speech"))[0]
order = e.order(s)
out = rerank.diversify(*[rerank.personalize(order, s, e.doc_emb, e.doc_emb[3])[0], s], e.doc_emb)[0]
check("re-ranking loses and adds no paper", sorted(out) == sorted(order) and set(out[:10]) <= set(order[:rerank.POOL]))

# picture search
from bonus import images
from bonus.figures import CAPTION
check("captions are recognised", CAPTION.match("Figure 3: Model") and CAPTION.match("Fig. 2. Results") and not CAPTION.match("Figure 3 shows the model"))
if images.available():
    saved = json.load(open("eval_data/bonus_figures.json", encoding="utf-8"))
    judged = {tuple(l.split(",")[:2]): int(l.split(",")[2]) for l in open("eval_data/qrels_figures.csv", encoding="utf-8").read().splitlines()[1:]}
    f = images.FigureSearch(e.encoder, e.links)
    check("every figure belongs to a paper and has a file", (f.table["doc"] >= 0).all() and all(os.path.exists(images.path(x)) for x in f.table["file"]))
    for q in saved["queries"]:
        assert math.isclose(sum(judged[q["id"], x["file"]] for x in f.search(q["query"], 5)) / 5, q["both"]), q
    check("picture search reproduces the reported results", True)
print("\nALL TESTS PASSED")
