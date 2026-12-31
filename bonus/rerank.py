"""Two optional re-rankers that run after either ranking. Both only reorder the best POOL results, so a paper the
ranker considers irrelevant can never be pulled into the top 10 by diversity or by the session."""
import numpy as np

POOL = 50
LAMBDA = 0.7         # diversity: 1 = relevance only, 0 = novelty only
BETA = 0.3           # personalization: weight of the session profile
DECAY = 0.7          # an earlier query counts 0.7 times as much as the one after it
LIKED = 1.0          # weight of a paper marked "More like this" (same as the latest query)


def scaled(x):
    if not len(x):
        return x
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def profile(query_vecs, liked_vecs=()):
    """One unit vector for the session: decayed earlier queries (oldest first) plus liked papers. None when empty."""
    vecs = [DECAY ** k * v for k, v in enumerate(reversed(list(query_vecs)))] + [LIKED * v for v in liked_vecs]
    if not vecs:
        return None
    p = np.sum(vecs, axis=0)
    return p / (np.linalg.norm(p) or 1)


def personalize(ranking, scores, emb, prof, beta=BETA, pool=POOL):
    """score = (1-beta) * relevance + beta * similarity to the session. Returns (ranking, {doc: score})."""
    top = list(ranking[:pool])
    s = scaled(np.asarray(scores)[top])
    if prof is not None and len(top) > 1:
        s = (1 - beta) * s + beta * scaled(emb[top] @ prof)
    order = np.argsort(-s, kind="stable")
    return [top[i] for i in order] + list(ranking[pool:]), {d: float(v) for d, v in zip(top, s)}


def diversify(ranking, scores, emb, lam=LAMBDA, pool=POOL, k=10):
    """Maximal Marginal Relevance: pick k papers one at a time, each relevant but unlike those already picked.
    `scores` is anything indexable by doc id. Returns (ranking, {doc: similarity to its closest earlier pick})."""
    top = list(ranking[:pool])
    rel = scaled(np.array([scores[d] for d in top], dtype=float))
    sim = emb[top] @ emb[top].T
    left, picked, closest = list(range(len(top))), [], {}
    while left and len(picked) < k:
        near = {i: float(sim[i, picked].max()) if picked else 0.0 for i in left}
        best = max(left, key=lambda i: lam * rel[i] - (1 - lam) * near[i])
        closest[top[best]] = near[best]
        picked.append(best)
        left.remove(best)
    return [top[i] for i in picked + left] + list(ranking[pool:]), closest
