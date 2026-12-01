"""SECONDARY (text) extension, Step 9: TF-IDF of the question and the direct response text.

Two uses, both with strong L2 and every statistic (vocabulary, idf, scaling) fitted in fit():
* ``target="help"``: logistic regression of 1[Delta > 0] on [no-market design of Step 6, text];
  compare with methods/p1_dt_logit.py (the same model without text).
* ``target="ystar"``: P1-exact whose y* also uses the text (does the response text improve calibration?).
The data card asks for text models to be reported as secondary, compared with the no-text model, and audited
for leakage (``top_terms``).
"""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from methods._p1_direct import DirectDesign
from methods._p1_parts import P1Exact, YStar
from router_harness import RouterMethod, target_help


def _text(f, fields):
    return (f[fields[0]].fillna("").astype(str) + " " + (f[fields[1]].fillna("").astype(str) if len(fields) > 1 else "")).to_numpy()


class _TextBlock:
    def __init__(self, fields, max_features=2000, min_df=3):
        self.fields, self.max_features, self.min_df = fields, max_features, min_df

    def fit(self, f):
        self.vec_ = TfidfVectorizer(ngram_range=(1, 2), min_df=self.min_df, max_features=self.max_features,
                                    sublinear_tf=True, stop_words="english").fit(_text(f, self.fields))
        return self

    def transform(self, f):
        return self.vec_.transform(_text(f, self.fields))


class P1TextHelp(RouterMethod):
    name = "p1_text_help"

    def __init__(self, C=0.1, text_weight=1.0, fields=("question", "direct_response_text")):
        self.C, self.text_weight, self.fields = C, text_weight, tuple(fields)

    def fit(self, frame):
        self.d_ = DirectDesign(extra=True).fit(frame)
        self.t_ = _TextBlock(self.fields).fit(frame)
        X = sparse.hstack([sparse.csr_matrix(self.d_.transform(frame)), self.text_weight * self.t_.transform(frame)]).tocsr()
        self.m_ = LogisticRegression(C=self.C, max_iter=5000).fit(X, target_help(frame))
        return self

    def score(self, frame):
        X = sparse.hstack([sparse.csr_matrix(self.d_.transform(frame)), self.text_weight * self.t_.transform(frame)]).tocsr()
        return self.m_.predict_proba(X)[:, 1]

    def top_terms(self, k=15):
        names = self.t_.vec_.get_feature_names_out()
        coef = self.m_.coef_[0][-len(names):]
        order = np.argsort(coef)
        return [names[i] for i in order[::-1][:k]], [names[i] for i in order[:k]]


class _TextYStar(YStar):
    """Platt y* on [logit(p_direct), model dummies] + TF-IDF text (L2)."""

    def __init__(self, C=0.3, fields=("question", "direct_response_text")):
        super().__init__(kind="platt", C=C)
        self.fields = tuple(fields)

    def fit(self, frame):
        self.t_ = _TextBlock(self.fields).fit(frame)
        X = sparse.hstack([sparse.csr_matrix(self._X(frame, fit=True)), self.t_.transform(frame)]).tocsr()
        self.clf_ = LogisticRegression(C=self.C, max_iter=5000).fit(X, frame["y"].astype(int).to_numpy())
        return self

    def predict(self, frame):
        X = sparse.hstack([sparse.csr_matrix(self._X(frame)), self.t_.transform(frame)]).tocsr()
        return self.clf_.predict_proba(X)[:, 1]


class P1TextExact(P1Exact):
    name = "p1_text_exact"

    def __init__(self, C=0.3, beta=0.0):
        super().__init__(ystar=dict(kind="platt", C=1.0), routed=dict(kind="shift"), beta=beta)
        self.C_text = C

    def fit(self, frame):
        super().fit(frame)
        self.ys_ = _TextYStar(C=self.C_text).fit(frame)
        return self
