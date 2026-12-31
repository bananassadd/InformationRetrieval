"""The learned ranker as the GUI uses it: scores plus a per-result explanation."""
import json
import os

import numpy as np

import search_utils as su
from ltr import data, models
from ltr.features import FEATURES, NAMES, FeatureExtractor


class LearnedRanker:
    def __init__(self, engine):
        self.fx = FeatureExtractor(engine)
        self.model, self.info = models.load(data.MODEL_PATH)
        if self.info["features"] != NAMES:
            raise RuntimeError("ltr/model.json was trained on other features - run: python -m ltr.train")
        with open(os.path.join(data.ROOT, "ltr", "folds.json"), encoding="utf-8") as f:
            self.folds = {su.normalize(q): d for q, d in json.load(f).items()}
        qrels = data.load_qrels(engine)
        self.truth = {su.normalize(q["query"]): (q, qrels[q["id"]]) for q in data.load_queries()}

    def ground_truth(self, raw_query):
        """(query info, {doc: grade}) when this is one of the 20 evaluation queries, else None."""
        return self.truth.get(su.normalize(raw_query))

    def score(self, qs, held_out_for=None):
        """(scores, contributions, feature values). An evaluation query is ranked by the model that was
        trained WITHOUT it, so the GUI shows the same honest ranking as the report.
        `held_out_for` names the evaluation query when qs is a translation of it."""
        held_out = self.folds.get(su.normalize(held_out_for or qs.raw))
        model = models.MODELS[self.info["name"]]().load(held_out) if held_out else self.model
        X = self.fx.matrix(qs)
        return model.predict(X), model.contributions(X), X

    @staticmethod
    def explain(contrib_row, value_row, k=5):
        """The k features that moved this result most: (name, group, description, contribution, value)."""
        best = np.argsort(-np.abs(contrib_row))[:k]
        return [(NAMES[j], *FEATURES[NAMES[j]], float(contrib_row[j]), float(value_row[j])) for j in best]
