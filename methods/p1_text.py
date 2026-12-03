"""Round 0, frozen for reproduction: used by Steps 1-12 of experiments/p1_reproduce.py; superseded for new work by the round-2 modules (see README).

SECONDARY (text) extension, Step 9: TF-IDF of the question and the direct response text.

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
        """Fit the TF-IDF vocabulary on the text fields of the training frame.

        Args:
            f: training frame.

        Returns:
            self, fitted (attribute vec_).
        """
        self.vec_ = TfidfVectorizer(ngram_range=(1, 2), min_df=self.min_df, max_features=self.max_features,
                                    sublinear_tf=True, stop_words="english").fit(_text(f, self.fields))
        return self

    def transform(self, f):
        """Return the TF-IDF matrix of the text fields.

        Args:
            f: frame with the text columns.

        Returns:
            Sparse matrix.
        """
        return self.vec_.transform(_text(f, self.fields))


class P1TextHelp(RouterMethod):
    """Logistic regression of 1[Delta > 0] on the no-market design plus TF-IDF text.

    Args:
        C: inverse regularisation strength.
        text_weight: multiplier on the TF-IDF block.
        fields: names of the text columns (question, direct response text).
    """

    name = "p1_text_help"

    def __init__(self, C=0.1, text_weight=1.0, fields=("question", "direct_response_text")):
        self.C, self.text_weight, self.fields = C, text_weight, tuple(fields)

    def fit(self, frame):
        """Fit the design, the TF-IDF block and the logistic regression on the training frame.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes d_, t_, m_).
        """
        self.d_ = DirectDesign(extra=True).fit(frame)
        self.t_ = _TextBlock(self.fields).fit(frame)
        X = sparse.hstack([sparse.csr_matrix(self.d_.transform(frame)), self.text_weight * self.t_.transform(frame)]).tocsr()
        self.m_ = LogisticRegression(C=self.C, max_iter=5000).fit(X, target_help(frame))
        return self

    def score(self, frame):
        """Routing score: predicted P(Delta > 0) (higher = route first).

        Args:
            frame: frame with the pre-routing columns and the text fields.

        Returns:
            ndarray of scores.
        """
        X = sparse.hstack([sparse.csr_matrix(self.d_.transform(frame)), self.text_weight * self.t_.transform(frame)]).tocsr()
        return self.m_.predict_proba(X)[:, 1]

    def top_terms(self, k=15):
        """List the terms with the largest and the smallest logistic coefficients (for the leakage audit).

        Args:
            k: number of terms per list.

        Returns:
            (highest, lowest): two lists of k terms, ordered from the extreme inwards.
        """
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
        """Fit the logistic regression of y on [Platt design, TF-IDF text].

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes t_, clf_).
        """
        self.t_ = _TextBlock(self.fields).fit(frame)
        X = sparse.hstack([sparse.csr_matrix(self._X(frame, fit=True)), self.t_.transform(frame)]).tocsr()
        self.clf_ = LogisticRegression(C=self.C, max_iter=5000).fit(X, frame["y"].astype(int).to_numpy())
        return self

    def predict(self, frame):
        """Predict y* = P(Y = 1 | x) from the design and the text.

        Args:
            frame: frame with the pre-routing columns and the text fields.

        Returns:
            ndarray of probabilities.
        """
        X = sparse.hstack([sparse.csr_matrix(self._X(frame)), self.t_.transform(frame)]).tocsr()
        return self.clf_.predict_proba(X)[:, 1]


class P1TextExact(P1Exact):
    """P1-exact whose y* model also uses TF-IDF text.

    Args:
        C: inverse L2 strength of the text y* model.
        beta: weight of the centred direct uncertainty added to the score.
    """

    name = "p1_text_exact"

    def __init__(self, C=0.3, beta=0.0):
        super().__init__(ystar=dict(kind="platt", C=1.0), routed=dict(kind="shift"), beta=beta)
        self.C_text = C

    def fit(self, frame):
        """Fit P1-exact, then replace its y* model by the text y* model.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes of P1Exact, with ys_ replaced by the text y*).
        """
        super().fit(frame)
        self.ys_ = _TextYStar(C=self.C_text).fit(frame)
        return self
