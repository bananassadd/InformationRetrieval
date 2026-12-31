"""Trains and evaluates the learned rankers.   Usage: python -m ltr.train

Protocol: leave-one-query-out. For each of the 20 queries a model is trained on the other 19 and ranks all papers
for the query it has never seen. Every "learned" number in the report comes from these held-out rankings.
Writes: ltr/model.json   final model, trained on all 20 queries (used by the GUI for new queries)
        ltr/folds.json   the 20 held-out models (used by the GUI when an evaluation query is typed)
        eval_data/features.csv, eval_data/results.json
"""
import json
import os
import random

import numpy as np

from engine import PHASE1_MODES, SearchEngine
from ltr import data, models
from ltr.features import FEATURES, NAMES
from ltr.metrics import METRICS, evaluate

BASELINE = "Hybrid (RRF)"          # the Phase 1 default in the GUI
SELECT_ON = "nDCG@10"


def held_out(cls, X, y, groups, cols=None):
    """Held-out scores for every query, and the 20 fold models."""
    X = X if cols is None else X[:, cols]
    scores, folds = [], []
    for q in np.unique(groups):
        test = groups == q
        m = cls().fit(X[~test], y[~test], groups[~test])
        folds.append(m)
        scores.append(m.predict(X[test]))
    return scores, folds


def mean(rows, metric):
    return float(np.mean([r[metric] for r in rows]))


def paired_stats(base, new, rounds=20000):
    """Mean difference, bootstrap 95% interval and paired randomisation-test p-value over queries."""
    d = np.array(new) - np.array(base)
    rng = np.random.default_rng(models.SEED)
    boot = rng.choice(d, (rounds, len(d))).mean(1)
    flips = (rng.choice([-1, 1], (rounds, len(d))) * d).mean(1)
    return dict(diff=float(d.mean()), low=float(np.quantile(boot, .025)), high=float(np.quantile(boot, .975)),
                p=float((np.sum(np.abs(flips) >= abs(d.mean()) - 1e-12) + 1) / (rounds + 1)),
                better=int((d > 1e-9).sum()), worse=int((d < -1e-9).sum()), same=int((abs(d) <= 1e-9).sum()))


def main():
    random.seed(models.SEED)
    engine = SearchEngine()
    X, y, groups, queries, qrels, states = data.build(engine)
    data.write_feature_table(os.path.join(data.EVAL, "features.csv"), X, y, queries, engine)
    rels = [qrels[q["id"]] for q in queries]
    n = len(engine.documents)

    rankings = {m: [engine.order(engine.phase1_scores(s, m)) for s in states] for m in PHASE1_MODES}
    folds = {}
    for name, cls in models.MODELS.items():
        scores, folds[name] = held_out(cls, X, y, groups)
        rankings[name] = [engine.order(s) for s in scores]
    per_query = {m: [evaluate(r, rel) for r, rel in zip(rs, rels)] for m, rs in rankings.items()}

    # Model selection. `nested` checks that picking the winner on these 20 queries is not what makes it win:
    # for each query the model is chosen using only the other 19 queries' results.
    chosen = max(models.MODELS, key=lambda m: mean(per_query[m], SELECT_ON))
    nested = []
    for q in range(len(queries)):
        pick = max(models.MODELS, key=lambda m: np.mean([r[SELECT_ON] for i, r in enumerate(per_query[m]) if i != q]))
        nested.append(per_query[pick][q])

    # Ablation: retrain without one feature group
    ablation = {}
    for group in dict.fromkeys(g for g, _ in FEATURES.values()):
        cols = [i for i, f in enumerate(NAMES) if FEATURES[f][0] != group]
        scores, _ = held_out(models.MODELS[chosen], X, y, groups, cols)
        ablation[group] = [evaluate(engine.order(s), rel) for s, rel in zip(scores, rels)]

    # In-sample score of the final model: the gap to the held-out score is the overfitting
    final = models.MODELS[chosen]().fit(X, y, groups)
    in_sample = [evaluate(engine.order(final.predict(X[groups == q])), rels[q]) for q in range(len(queries))]
    importance = np.abs(final.contributions(X)).mean(0)

    def top(ranking, q, contrib=None):
        out = []
        for i in ranking[:10]:
            row = dict(title=engine.titles[i], arxiv=engine.links[i], grade=rels[q].get(i, 0),
                       rrf_rank=rankings[BASELINE][q].index(i) + 1, learned_rank=rankings[chosen][q].index(i) + 1)
            if contrib is not None:
                best = np.argsort(-np.abs(contrib[i]))[:4]
                row["why"] = [[NAMES[j], float(contrib[i][j]), float(X[groups == q][i][j])] for j in best]
            out.append(row)
        return out

    topics = np.array(engine.sub_topics)
    for q, info in enumerate(queries):
        names, counts = np.unique(topics[list(rels[q])], return_counts=True)
        info["sub_topic"] = str(names[counts.argmax()]) if counts.max() >= 0.8 * counts.sum() else "Cross-topic"
        contrib = folds[chosen][q].contributions(X[groups == q])
        info["top_phase1"] = top(rankings[BASELINE][q], q)
        info["top_learned"] = top(rankings[chosen][q], q, contrib)
        info["corrections"], info["expansions"] = states[q].corrections, states[q].expansions

    results = dict(
        baseline=BASELINE, chosen=chosen, labels={m: c.label for m, c in models.MODELS.items()},
        metrics=list(METRICS), n_docs=n, n_pairs=len(y), n_relevant=int((y > 0).sum()), queries=queries,
        per_query=per_query, nested=nested, ablation=ablation, in_sample=in_sample,
        importance=dict(zip(NAMES, importance.tolist())),
        stats={b: {m: paired_stats([r[m] for r in per_query[b]], [r[m] for r in per_query[chosen]]) for m in METRICS}
               for b in PHASE1_MODES[:2]})
    with open(os.path.join(data.EVAL, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)

    info = dict(trained_on=[q["id"] for q in queries], held_out={m: mean(per_query[chosen], m) for m in METRICS})
    models.save(data.MODEL_PATH, chosen, final, NAMES, info)
    with open(os.path.join(data.ROOT, "ltr", "folds.json"), "w", encoding="utf-8") as f:
        json.dump({q["query"]: m.dump() for q, m in zip(queries, folds[chosen])}, f)

    print(f"{'':30}" + "".join(f"{m:>11}" for m in METRICS))
    show = lambda name, rows: print(f"{name:30}" + "".join(f"{mean(rows, m):11.3f}" for m in METRICS))
    for m, rows in per_query.items():
        show(m, rows)
    show("model picked without query", nested)
    show(f"{chosen}, in-sample", in_sample)
    for g, rows in ablation.items():
        show(f"{chosen} without {g}", rows)
    for b, s in results["stats"].items():
        for m in METRICS:
            print(f"{chosen} vs {b:18} {m:10} {s[m]['diff']:+.3f} [{s[m]['low']:+.3f}, {s[m]['high']:+.3f}] "
                  f"p={s[m]['p']:.3f}  better {s[m]['better']} worse {s[m]['worse']}")
    print("selected:", chosen)


if __name__ == "__main__":
    main()
