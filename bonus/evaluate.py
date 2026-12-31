"""Evaluates the bonus track on the Phase 2 judgments.   Usage: python -m bonus.evaluate [arabic] [diversity] [session]
Parts are independent (default: all). Writes eval_data/bonus_<part>.json. The multilingual comparison model is only needed here, not by the GUI."""
import json
import os
import sys
from itertools import combinations

import numpy as np

from bonus import arabic, rerank
from engine import SearchEngine
from ltr import data
from ltr.metrics import METRICS, evaluate, ndcg_at
from ltr.ranker import LearnedRanker
from ltr.train import paired_stats

MULTI = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# What a user of each sub-topic might have searched before. Topic-level queries, written without looking at rankings.
SESSIONS = {
    "Machine Translation": ["neural machine translation", "parallel corpus", "translation quality BLEU"],
    "Question Answering": ["question answering", "reading comprehension", "answering questions over documents"],
    "Summarization": ["text summarization", "generating summaries of articles", "ROUGE score"],
    "Sentiment Analysis": ["sentiment analysis", "opinion mining of reviews", "positive or negative polarity"],
    "Named Entity Recognition": ["named entity recognition", "sequence labeling of entities", "extracting person and location names"],
}
LAMBDAS, BETAS = [1.0, .9, .8, .7, .6, .5], [0.0, .1, .2, .3, .4, .5]
mean = lambda rows, m: float(np.mean([r[m] for r in rows]))

# TRIED AND REJECTED: a general translation model misses field terms ("named entities" becomes "entities designated"),
# so we added the English term to the translation. It did not improve the ranking, so the GUI does not use it.
GLOSSARY = {
    "الترجمة الآلية": "machine translation", "تحليل المشاعر": "sentiment analysis", "تحليل الآراء": "opinion mining",
    "الكيانات المسماة": "named entity recognition", "التلخيص": "summarization", "تلخيص": "summarization",
    "التلخيص التجريدي": "abstractive summarization", "التلخيص الاستخراجي": "extractive summarization",
    "متعدد الوثائق": "multi-document", "الإجابة على الأسئلة": "question answering", "الإجابة عن الأسئلة": "question answering",
    "نقل التعلم": "transfer learning", "التعلم العميق": "deep learning", "تعلم الآلة": "machine learning",
    "التعلم الآلي": "machine learning", "النماذج اللغوية الكبيرة": "large language models", "نموذج لغوي": "language model",
    "قليلة الموارد": "low-resource", "معالجة اللغات الطبيعية": "natural language processing",
    "معالجة اللغة الطبيعية": "natural language processing", "استرجاع المعلومات": "information retrieval",
    "الشبكات العصبية": "neural networks", "آلية الانتباه": "attention mechanism", "التعرف على الكلام": "speech recognition",
    "قاعدة المعرفة": "knowledge base", "أنظمة الحوار": "dialogue systems", "مجموعات البيانات": "datasets",
    "اللهجات العربية": "arabic dialects", "العربية الفصحى": "modern standard arabic", "تويتر": "twitter",
}
CLEAN_GLOSSARY = {arabic.clean(a): e for a, e in GLOSSARY.items()}


def glossary_terms(text):
    """English field terms whose Arabic name occurs in the query; a longer match hides the shorter ones inside it."""
    t, found = arabic.clean(text), []
    for a in sorted(CLEAN_GLOSSARY, key=len, reverse=True):
        if a in t:
            found.append(CLEAN_GLOSSARY[a])
            t = t.replace(a, " | ")
    return found


def alpha_ndcg(ranking, rel, topics, k=10, alpha=.5):
    """nDCG where each further relevant paper from an already covered sub-topic is worth half as much."""
    def dcg(docs):
        seen, total = {}, 0
        for r, d in enumerate(docs, 1):
            if d in rel:
                total += (1 - alpha) ** seen.get(topics[d], 0) / np.log2(r + 1)
                seen[topics[d]] = seen.get(topics[d], 0) + 1
        return total
    left, seen, ideal = list(rel), {}, []
    while left and len(ideal) < k:                      # greedy ideal: least covered sub-topic next
        d = min(left, key=lambda x: seen.get(topics[x], 0))
        seen[topics[d]] = seen.get(topics[d], 0) + 1
        ideal.append(d)
        left.remove(d)
    return dcg(ranking[:k]) / dcg(ideal)


def setup():
    e = SearchEngine()
    r = LearnedRanker(e)
    queries, qrels, topics = data.load_queries(), data.load_qrels(e), e.sub_topics
    states = {q["id"]: e.analyse(q["query"]) for q in queries}
    learned = {k: r.score(s)[0] for k, s in states.items()}           # held-out models
    base = {k: e.order(s) for k, s in learned.items()}

    cross = [k for k in base if len({topics[d] for d in qrels[k]}) >= 3]
    return e, r, queries, qrels, topics, states, learned, base, cross


def eval_arabic(e, r, queries, qrels, topics, states, learned, base, cross):
    ar = arabic.load_queries()
    tr = arabic.Translator()
    from sentence_transformers import SentenceTransformer
    multi = SentenceTransformer(MULTI)
    demb = multi.encode([e.dense_text(i) for i in range(len(e.documents))], normalize_embeddings=True, show_progress_bar=False)
    rows, texts = {n: [] for n in ("english_fusion", "english", "arabic_raw", "multilingual", "translate_fusion", "translate", "translate_glossary")}, {}
    english = {q["id"]: q["query"] for q in queries}
    for k, text in ar.items():
        add = lambda name, ranking: rows[name].append(evaluate(ranking, qrels[k]))
        plain = tr.translate(text)
        added = [t for t in glossary_terms(text) if t not in plain.lower()]
        full = " ".join([plain] + added)
        texts[k] = dict(arabic=text, translation=plain, added=added)
        add("english", base[k])
        add("english_fusion", e.order(e.phase1_scores(states[k])))
        add("arabic_raw", e.order(e.doc_emb @ e.encoder.encode(text, normalize_embeddings=True)))
        add("multilingual", e.order(demb @ multi.encode(text, normalize_embeddings=True)))
        s = e.analyse(plain)
        add("translate_fusion", e.order(e.phase1_scores(s)))
        add("translate", e.order(r.score(s, held_out_for=english[k])[0]))
        add("translate_glossary", e.order(r.score(e.analyse(full), held_out_for=english[k])[0]))
    out = dict(rows=rows, texts=texts, ids=list(ar), stats={
        f"{b} > {n}": paired_stats([x["nDCG@10"] for x in rows[b]], [x["nDCG@10"] for x in rows[n]])
        for b, n in (("english", "translate"), ("multilingual", "translate"), ("translate_fusion", "translate"), ("translate", "translate_glossary"))})
    for k, t in texts.items():
        print(k, "|", t["translation"], "| +", t["added"])
    for n, rs in rows.items():
        print(f"{n:20}" + " ".join(f"{m} {mean(rs, m):.3f} " for m in METRICS))
    return out


def eval_diversity(e, r, queries, qrels, topics, states, learned, base, cross):
    out = dict(cross=cross, sweep=[])
    for lam in LAMBDAS:
        rec = {}
        for k in base:
            rank = rerank.diversify(base[k], learned[k], e.doc_emb, lam)[0]
            top = rank[:10]
            sim = e.doc_emb[top] @ e.doc_emb[top].T
            rec[k] = {**evaluate(rank, qrels[k]), "alpha-nDCG": float(alpha_ndcg(rank, qrels[k], topics)),
                      "topics": len({topics[d] for d in top if d in qrels[k]}),
                      "similarity": float(sim[np.triu_indices(10, 1)].mean())}
        out["sweep"].append(dict(lam=lam, rows=rec))
    at = {s["lam"]: s["rows"] for s in out["sweep"]}
    out["stats"] = {
        m: paired_stats([at[1.0][k][m] for k in ks], [at[rerank.LAMBDA][k][m] for k in ks])
        for m, ks in (("alpha-nDCG", cross), ("nDCG@10", list(base)), ("P@10", list(base)), ("similarity", list(base)))}
    for s in out["sweep"]:
        v = s["rows"]
        g = lambda m, ks: np.mean([v[k][m] for k in ks])
        print(f"lambda {s['lam']}: cross-topic alpha-nDCG {g('alpha-nDCG', cross):.3f} topics {g('topics', cross):.2f} | "
              f"all similarity {g('similarity', v):.3f} nDCG {g('nDCG@10', v):.3f} P@10 {g('P@10', v):.3f}")
    return out


def eval_session(e, r, queries, qrels, topics, states, learned, base, cross):
    # A simulated user cares about ONE sub-topic of a cross-topic query. Relevant for them: relevant papers of that sub-topic.
    vec = {t: [e.analyse(q).vec for q in qs] for t, qs in SESSIONS.items()}
    users = [(k, t) for k in cross for t in SESSIONS if sum(topics[d] == t for d in qrels[k]) >= 5]
    sweep = []
    for beta in BETAS:
        match, wrong, whole = [], [], []
        for k, t in users:
            want = {d: g for d, g in qrels[k].items() if topics[d] == t}
            go = lambda tt: [rerank.personalize(base[k], learned[k], e.doc_emb, rerank.profile(p), beta)[0]
                             for p in combinations(vec[tt], 2)]
            mine = go(t)
            match.append(float(np.mean([ndcg_at(x, want) for x in mine])))
            whole.append(float(np.mean([ndcg_at(x, qrels[k]) for x in mine])))
            wrong.append(float(np.mean([ndcg_at(x, want) for tt in SESSIONS if tt != t for x in go(tt)])))
        sweep.append(dict(beta=beta, match=match, wrong=wrong, whole=whole))
    by = {s["beta"]: s for s in sweep}
    # users of the same query are not independent, so the test is over queries
    qmean = lambda xs: [float(np.mean([x for x, (k, _) in zip(xs, users) if k == q])) for q in dict.fromkeys(k for k, _ in users)]
    out = dict(users=users, sweep=sweep, stats={
        n: paired_stats(qmean(by[0.0][n]), qmean(by[rerank.BETA][n])) for n in ("match", "wrong", "whole")})
    for s in sweep:
        print(f"beta {s['beta']}: match {np.mean(s['match']):.3f} wrong {np.mean(s['wrong']):.3f} whole {np.mean(s['whole']):.3f}")
    print(len(users), "simulated users")
    return out


PARTS = {"arabic": eval_arabic, "diversity": eval_diversity, "session": eval_session}

if __name__ == "__main__":
    shared = setup()
    for part in sys.argv[1:] or PARTS:
        result = PARTS[part](*shared)
        for name, s in result["stats"].items():
            print(f"  {name:40} {s['diff']:+.3f} [{s['low']:+.3f}, {s['high']:+.3f}] p={s['p']:.3f} better {s['better']} worse {s['worse']}")
        with open(os.path.join(data.EVAL, f"bonus_{part}.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)
