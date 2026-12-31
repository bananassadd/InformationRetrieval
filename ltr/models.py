"""The candidate rankers. Each has fit / predict / contributions and is saved as plain JSON or text (no pickle)."""
import json

import numpy as np

SEED = 7
TREE = dict(learning_rate=0.05, num_leaves=7, min_data_in_leaf=40, feature_fraction=0.6, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=SEED, deterministic=True, force_row_wise=True,
            num_threads=2)
ROUNDS = 120


class Logistic:
    """Pointwise: probability that a pair is relevant (grade >= 1), linear in standardised features."""
    label = "Logistic regression (pointwise)"

    def fit(self, X, y, groups):
        from sklearn.linear_model import LogisticRegression
        self.mean, self.std = X.mean(0), X.std(0)
        self.std[self.std == 0] = 1
        # every query gets the same total weight, otherwise queries with 55 relevant papers dominate
        lr = LogisticRegression(C=0.05, max_iter=2000).fit((X - self.mean) / self.std, y > 0,
                                                          sample_weight=_query_weights(y, groups))
        self.coef, self.bias = lr.coef_[0], float(lr.intercept_[0])
        return self

    def contributions(self, X):
        """Per-feature share of the score, measured from the average training pair. Exact for a linear model."""
        return (X - self.mean) / self.std * self.coef

    def predict(self, X):
        return self.contributions(X).sum(1) + self.bias

    def dump(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist(), coef=self.coef.tolist(), bias=self.bias)

    def load(self, d):
        self.mean, self.std, self.coef = (np.array(d[k]) for k in ("mean", "std", "coef"))
        self.bias = d["bias"]
        return self


class _Trees:
    def contributions(self, X):
        """TreeSHAP values from LightGBM; they sum to the score (the last column, the baseline, is dropped)."""
        return self.booster.predict(X, pred_contrib=True)[:, :-1]

    def predict(self, X):
        return self.booster.predict(X, raw_score=True)

    def dump(self):
        return self.booster.model_to_string()

    def load(self, d):
        import lightgbm as lgb
        self.booster = lgb.Booster(model_str=d)
        return self


class GBRT(_Trees):
    """Pointwise: boosted regression trees on the grade."""
    label = "Gradient-boosted regression (pointwise)"

    def fit(self, X, y, groups):
        import lightgbm as lgb
        self.booster = lgb.train(dict(TREE, objective="regression"),
                                 lgb.Dataset(X, y, weight=_query_weights(y, groups)), ROUNDS)
        return self


class LambdaMART(_Trees):
    """Listwise: boosted trees that optimise nDCG over each query's list."""
    label = "LambdaMART (listwise)"

    def fit(self, X, y, groups):
        import lightgbm as lgb
        sizes = np.unique(groups, return_counts=True)[1]      # rows are stored query by query
        self.booster = lgb.train(dict(TREE, objective="lambdarank", lambdarank_truncation_level=30),
                                 lgb.Dataset(X, y.astype(int), group=sizes), ROUNDS)
        return self


MODELS = {"logistic": Logistic, "gbrt": GBRT, "lambdamart": LambdaMART}


def _query_weights(y, groups):
    """Relevant and non-relevant pairs each get half of a query's weight; all queries weigh the same."""
    w = np.empty(len(y))
    for g in np.unique(groups):
        m = groups == g
        pos = m & (y > 0)
        w[pos] = 0.5 / pos.sum()
        w[m & (y == 0)] = 0.5 / (m & (y == 0)).sum()
    return w * len(y) / w.sum()


def save(path, name, model, features, info):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(name=name, features=features, info=info, model=model.dump()), f, indent=1)


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return MODELS[d["name"]]().load(d["model"]), d
