"""Feature pipeline: one row of ranking features per (query, document) pair.

Used unchanged by training, evaluation and the GUI. Two kinds of information are deliberately NOT features:
- the sub-topic label: it comes from the arXiv query that collected the paper, so it is not a property of the text;
- anything that is constant within a query (query length, number of typos): with 20 training queries a tree could
  use it to recognise a query and memorise its answers. Query length only appears inside ratios.
"""
import math
import re

import numpy as np
from rank_bm25 import BM25Okapi

import search_utils as su

STOPWORDS = set("""a an and are as at be been but by can could did do does for from had has have how if in into is it its
like many may might more most no none not of on one only or other own should so some such than that the their them
then there these they this those to very was we well were what when where which who why will with would you your
instead""".split())

# name -> (group, plain-language description shown in the GUI and the report)
FEATURES = {
    "bm25_norm":        ("Sparse",  "BM25 score divided by the best BM25 score of this query"),
    "bm25_rr":          ("Sparse",  "reciprocal-rank vote of BM25, 1/(60+rank); 0 when no term matches"),
    "bm25_title":       ("Sparse",  "BM25 computed on titles only, divided by the query's best"),
    "bm25_abstract":    ("Sparse",  "BM25 computed on abstracts only, divided by the query's best"),
    "dense_sim":        ("Dense",   "cosine similarity between query and title + abstract"),
    "dense_norm":       ("Dense",   "dense similarity min-max scaled within the query"),
    "dense_rr":         ("Dense",   "reciprocal-rank vote of the dense retriever"),
    "dense_title":      ("Dense",   "cosine similarity between query and title alone"),
    "overlap_title":    ("Overlap", "share of query content words found in the title"),
    "overlap_abstract": ("Overlap", "share of query content words found in the abstract"),
    "overlap_body":     ("Overlap", "share of query content words found anywhere in the paper"),
    "idf_title":        ("Overlap", "like title overlap, but rare words count more"),
    "idf_abstract":     ("Overlap", "like abstract overlap, but rare words count more"),
    "bigram_title":     ("Phrase",  "share of adjacent query word pairs that are adjacent in the title"),
    "bigram_abstract":  ("Phrase",  "share of adjacent query word pairs that are adjacent in the abstract"),
    "phrase_body":      ("Phrase",  "1 if the whole query occurs as an exact phrase in the paper"),
    "fields_matched":   ("Fields",  "how many of title / abstract / body contain at least one content word"),
    "term_density":     ("Fields",  "query word occurrences per 1,000 words of the paper (log scale)"),
    "doc_len":          ("Length",  "paper length in words (log scale)"),
    "qd_len_ratio":     ("Length",  "query length / paper length (log scale)"),
    "qt_len_ratio":     ("Length",  "query length / title length"),
}
NAMES = list(FEATURES)


def stem(w):
    """Plural stripping only, so that 'tweets' = 'tweet' and 'surveys' = 'survey'."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def field_tokens(text):
    """Tokens with PDF line-break hyphens repaired ('transla- tion' -> 'translation') and hyphenated words split."""
    text = re.sub(r"(\w)- (\w)", r"\1\2", text)
    return [stem(p) for t in su.tokenize(text) for p in t.split("-")]


def _scaled(x):
    hi = x.max()
    return x / hi if hi > 0 else np.zeros_like(x)


class FeatureExtractor:
    def __init__(self, engine):
        self.e = engine
        n = self.n = len(engine.documents)
        self.title = [field_tokens(t) for t in engine.titles]
        self.abstract = [field_tokens(engine.abstract(i)) for i in range(n)]
        self.title_set = [set(t) for t in self.title]
        self.abstract_set = [set(t) for t in self.abstract]
        self.title_pairs = [set(zip(t, t[1:])) for t in self.title]
        self.abstract_pairs = [set(zip(t, t[1:])) for t in self.abstract]
        self.body = []
        for d in engine.docs_norm:
            counts = {}
            for w in d.split():
                w = stem(w)
                counts[w] = counts.get(w, 0) + 1
            self.body.append(counts)
        df = {}
        for c in self.body:
            for w in c:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.max_idf = math.log(1 + (n + 0.5) / 0.5)
        self.bm25_title = BM25Okapi(self.title)
        self.bm25_abstract = BM25Okapi(self.abstract)

    def matrix(self, qs):
        """(n_docs x n_features) array for one analysed query (engine.QueryState)."""
        e, n = self.e, self.n
        words = [w for t in qs.tokens for w in field_tokens(t)]
        content = list(dict.fromkeys(w for w in words if w not in STOPWORDS)) or list(dict.fromkeys(words)) or [""]
        pairs = [p for p in zip(words, words[1:]) if not (set(p) & STOPWORDS)]
        idf = np.array([self.idf.get(w, self.max_idf) for w in content])
        phrase = su.normalize(qs.shown)
        b_rank, d_rank = su.rank_positions(qs.bm25.tolist()), su.rank_positions(qs.dense.tolist())
        lo, hi = qs.dense.min(), qs.dense.max()

        in_t = np.array([[w in s for w in content] for s in self.title_set], dtype=float)
        in_a = np.array([[w in s for w in content] for s in self.abstract_set], dtype=float)
        tf = np.array([[c.get(w, 0) for w in content] for c in self.body], dtype=float)
        length = e.doc_len.astype(float)
        share = lambda have: np.array([sum(p in s for p in pairs) / len(pairs) if pairs else 0.0 for s in have])

        cols = {
            "bm25_norm": _scaled(qs.bm25),
            "bm25_rr": np.array([1 / (61 + r) if s > 0 else 0.0 for r, s in zip(b_rank, qs.bm25)]),
            "bm25_title": _scaled(np.asarray(self.bm25_title.get_scores(content)).clip(0)),
            "bm25_abstract": _scaled(np.asarray(self.bm25_abstract.get_scores(content)).clip(0)),
            "dense_sim": qs.dense,
            "dense_norm": (qs.dense - lo) / (hi - lo) if hi > lo else np.zeros(n),
            "dense_rr": np.array([1 / (61 + r) for r in d_rank]),
            "dense_title": qs.title_dense,
            "overlap_title": in_t.mean(1),
            "overlap_abstract": in_a.mean(1),
            "overlap_body": (tf > 0).mean(1),
            "idf_title": in_t @ idf / idf.sum(),
            "idf_abstract": in_a @ idf / idf.sum(),
            "bigram_title": share(self.title_pairs),
            "bigram_abstract": share(self.abstract_pairs),
            "phrase_body": np.array([float(su.contains_phrase(d, phrase)) for d in e.docs_norm]),
            "fields_matched": in_t.any(1) + in_a.any(1) + (tf > 0).any(1).astype(float),
            "term_density": np.log1p(1000 * tf.sum(1) / length),
            "doc_len": np.log(length),
            "qd_len_ratio": np.log(len(words) / length),
            "qt_len_ratio": len(words) / np.array([max(len(t), 1) for t in self.title]),
        }
        return np.column_stack([np.asarray(cols[name], dtype=float) for name in NAMES])
