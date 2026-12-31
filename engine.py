"""The Phase 1 retrieval engine as an importable class (no Streamlit).

app.py, ltr/train.py and ltr/evaluate.py all use this one class, so the ranking that is evaluated is
exactly the ranking the GUI shows. The Phase 1 scoring rules are unchanged from the Phase 1 app.py.
"""
import os
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from spellchecker import SpellChecker

import search_utils as su

ROOT = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(ROOT, "cleaned_arxiv_corpus.csv")
MODEL_NAME = "all-MiniLM-L6-v2"
PHASE1_MODES = ["Hybrid (RRF)", "Hybrid (Weighted)", "BM25 (Keywords)", "Dense (Semantic)"]


@dataclass
class QueryState:
    """Everything the engine derives from one raw query; the feature pipeline reads this."""
    raw: str
    tokens: list            # cleaned + expanded tokens, what BM25 and the dense model see
    shown: str              # cleaned query without expansions
    corrections: dict
    expansions: dict
    phrases: list           # text the user put in double quotes
    bm25: np.ndarray
    dense: np.ndarray
    rrf: np.ndarray
    weighted: np.ndarray
    title_dense: np.ndarray = field(default=None)
    vec: np.ndarray = field(default=None)      # query embedding, used by the session profile


class SearchEngine:
    def __init__(self, corpus_path=CORPUS):
        self.df = pd.read_csv(corpus_path).dropna(subset=["content"]).reset_index(drop=True)
        self.documents = self.df["content"].tolist()
        self.titles = self.df["title"].tolist()
        self.links = (self.df["url"] if "url" in self.df.columns else self.df["arxiv_id"]).tolist()
        self.sub_topics = self.df["sub_topic"].tolist()

        tokenized = [su.tokenize(d) for d in self.documents]
        self.doc_len = np.array([len(t) for t in tokenized])
        self.bm25 = BM25Okapi(tokenized)
        self.docs_norm = [" ".join(t) for t in tokenized]
        self.vocab = Counter(w for t in tokenized for w in t)      # same as su.build_vocab, tokenised once
        self.spell = SpellChecker()
        # teach it the corpus vocabulary so technical terms (LSTM, BLEU...) are never "corrected"
        self.spell.word_frequency.load_words([w for w, c in self.vocab.items() if c >= su.MIN_COUNT])

        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer(MODEL_NAME)
        n = len(self.documents)
        self.doc_emb = self._embeddings(f"embeddings_cache_{n}.npy", [self.dense_text(i) for i in range(n)])
        self.title_emb = self._embeddings(f"embeddings_cache_titles_{n}.npy", self.titles)

    def _embeddings(self, name, texts):
        path = os.path.join(ROOT, name)
        if os.path.exists(path):
            return np.load(path)
        emb = self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        np.save(path, emb)
        return emb

    def abstract(self, i, width=1500):
        """The start of the abstract (or of the paper when no 'Abstract' heading was extracted)."""
        t = self.documents[i]
        a = t.lower().find("abstract", 0, 4000)
        return t[a:a + width] if a != -1 else t[:width]

    def dense_text(self, i):
        """Text the dense model reads: title + start of the abstract (MiniLM only sees ~256 tokens)."""
        return self.titles[i] + ". " + " ".join(self.abstract(i).split())

    def analyse(self, raw_query):
        """Query handling + both retrievers + both Phase 1 fusions."""
        tokens, shown, corrections, expansions = su.clean_query(raw_query, self.spell, self.vocab)
        bm25 = np.asarray(self.bm25.get_scores(tokens), dtype=float)
        q = self.encoder.encode(" ".join(tokens), normalize_embeddings=True, show_progress_bar=False)
        dense = (self.doc_emb @ q).astype(float)
        b, d = bm25.tolist(), dense.tolist()
        return QueryState(raw_query, tokens, shown, corrections, expansions, su.extract_phrases(raw_query),
                          bm25, dense, np.array(su.rrf(b, d, k=60)), np.array(su.weighted(b, d, alpha=0.5)),
                          (self.title_emb @ q).astype(float), q)

    def phase1_scores(self, qs, mode="Hybrid (RRF)"):
        """Final Phase 1 score per document, including the unquoted exact-phrase bonus."""
        main = {"Hybrid (RRF)": qs.rrf, "Hybrid (Weighted)": qs.weighted,
                "BM25 (Keywords)": qs.bm25, "Dense (Semantic)": qs.dense}[mode].copy()
        whole = su.normalize(qs.shown)
        if not qs.phrases and len(whole.split()) > 1 and mode != "Dense (Semantic)":
            bonus = {"Hybrid (RRF)": 1 / 60, "Hybrid (Weighted)": 0.15}.get(mode, 0.25 * max(main.max(), 0))
            main += bonus * np.array([su.contains_phrase(d, whole) for d in self.docs_norm])
        return main

    def phrase_candidates(self, qs):
        """(doc ids, note): quoted phrases are a hard filter for every ranking mode."""
        everything = list(range(len(self.documents)))
        if not qs.phrases:
            return everything, ""
        kept = [i for i in everything if all(su.contains_phrase(self.docs_norm[i], p) for p in qs.phrases)]
        if kept:
            return kept, f" - exact phrase filter: {len(kept)} matching papers"
        return everything, " - no paper contains that exact phrase, showing normal results"

    @staticmethod
    def order(scores, candidates=None):
        """Doc ids, best first. Stable sort, so ties break by corpus order exactly like Phase 1."""
        candidates = range(len(scores)) if candidates is None else candidates
        return sorted(candidates, key=lambda i: scores[i], reverse=True)
