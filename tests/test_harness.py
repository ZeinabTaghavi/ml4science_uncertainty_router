"""Tests for router_harness. Run: python tests/test_harness.py   or   pytest tests/"""
import io
import sys
import tempfile
import time
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_code"))
sys.dont_write_bytecode = True

import router_harness as H                                    # noqa: E402
from evaluate_development import baseline_table, top_fraction_decision  # noqa: E402
from methods import RandomScore, RidgeDelta, UncertaintyGate, discover_methods  # noqa: E402

train, validation, test = H.load_data(ROOT / "data")
TEST_COLS = set(test.columns)


def raises(exc, fn, text=None):
    try:
        fn()
    except exc as err:
        if text is not None:
            assert text in str(err), f"message {str(err)!r} lacks {text!r}"
        return
    raise AssertionError(f"{exc.__name__} not raised")


# ---------------------------------------------------------------- spy / helper methods
class Spy(H.RouterMethod):
    """Records what the harness hands to fit() and score(). Scores = direct_uncertainty."""
    name = "spy"
    fit_sizes, fit_rowids, score_cols = [], [], []

    @classmethod
    def reset(cls):
        cls.fit_sizes, cls.fit_rowids, cls.score_cols = [], [], []

    def fit(self, frame):
        type(self).fit_sizes.append(len(frame))
        type(self).fit_rowids.append(set(frame["row_id"]))
        frame["p_direct"] = 0.0                     # must not leak back into the harness' frame
        return self

    def score(self, frame):
        type(self).score_cols.append(set(frame.columns))
        return frame["direct_uncertainty"].to_numpy()


class Memoriser(H.RouterMethod):
    """Memorises the training outcomes by row_id and by question; unseen rows get score 0."""
    name = "memoriser"

    def fit(self, frame):
        self.by_row = dict(zip(frame["row_id"], frame["brier_improvement"]))
        self.by_q = frame.groupby("question_id")["brier_improvement"].mean().to_dict()
        return self

    def score(self, frame):
        return np.array([self.by_row.get(r, self.by_q.get(q, 0.0)) for r, q in zip(frame["row_id"], frame["question_id"])])


class NegRidge(RidgeDelta):
    name = "neg_ridge"

    def fit(self, frame):
        frame = frame.copy()
        frame["brier_improvement"] = -frame["brier_improvement"]
        return super().fit(frame)


class Const(H.RouterMethod):
    """Returns whatever ``out(frame)`` says; for testing the output validation."""
    name = "const"

    def __init__(self, out=None, fit_returns_self=True):
        self.out, self.fit_returns_self = out, fit_returns_self

    def fit(self, frame):
        return self if self.fit_returns_self else None

    def score(self, frame):
        return self.out(frame)


# ---------------------------------------------------------------- folds, routing, baselines
def test_folds_group_disjoint_and_cover():
    folds = H.make_folds(train)
    assert len(folds) == 5
    seen = np.zeros(len(train), dtype=int)
    for tr, va in folds:
        assert not (set(train.iloc[tr]["split_group_id"]) & set(train.iloc[va]["split_group_id"]))
        assert not (set(tr) & set(va))
        seen[va] += 1
    assert (seen == 1).all()
    for tr, va in folds:
        assert train.iloc[va]["date_partition"].nunique() == train["date_partition"].nunique()
    again = H.make_folds(train)
    assert all((a[1] == b[1]).all() for a, b in zip(folds, again))


def test_bad_folds_are_rejected():
    folds = H.make_folds(train)
    half = folds[0][1][::2]                                              # half of each question's rows held out ...
    leaky = [(np.setdiff1d(np.arange(len(train)), half), half)] + folds[1:]   # ... other half in the fit part
    raises(ValueError, lambda: H.cross_validate(UncertaintyGate, train, folds=leaky, n_boot=10), "grouped by split_group_id")
    raises(ValueError, lambda: H.cross_validate(UncertaintyGate, train, folds=folds[:3], n_boot=10), "do not cover")


def test_route_matches_official():
    for frame in (train, validation, test):
        rng = np.random.default_rng(1)
        for score in (frame["direct_uncertainty"].to_numpy(), rng.random(len(frame))):
            for f in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
                assert (H.route_top_fraction(frame, score, f) == top_fraction_decision(frame, score, f)).all()


def test_gate_reproduces_official_baseline():
    r = H.cross_validate(UncertaintyGate, train, n_boot=200)
    assert abs(r["metrics"]["method"]["brier"] - r["metrics"]["uncertainty_gate"]["brier"]) < 1e-12
    official = baseline_table(validation, validation["direct_uncertainty"].to_numpy())
    ours = H.baselines_table(validation)
    for a, b in [("uncertainty_top20", "fixed_top20_uncertainty"), ("always_direct", "always_direct"),
                 ("always_route", "always_route")]:
        assert abs(ours.loc[a, "brier"] - official.loc[b, "brier"]) < 1e-12
    assert abs(ours.loc["uncertainty_top20", "agent_cost"] - official.loc["fixed_top20_uncertainty", "agent_cost"]) < 1e-12
    assert round(ours.loc["uncertainty_top20", "brier"], 4) == 0.2079
    with tempfile.TemporaryDirectory() as d:
        r = H.final_run(UncertaintyGate, train, validation, final=True, n_boot=200, name="gate", owner="t",
                        log_path=Path(d) / "log.csv")
        assert round(r["metrics"]["method"]["brier"], 4) == 0.2079
        assert round(r["metrics"]["always_direct"]["brier"], 4) == 0.2007


def test_market_disagreement_reference_policy():
    assert np.allclose((train["p_direct"] - train["external_market_probability"]).abs(), train["direct_market_disagreement"])
    official_route = top_fraction_decision(train, train["direct_market_disagreement"].to_numpy(), 0.2)
    tab = H.baselines_table(train)
    assert abs(tab.loc["market_disagreement_top20", "brier"] - H.evaluate_route(train, official_route)["brier"]) < 1e-12
    r = H.cross_validate(UncertaintyGate, train, n_boot=100)
    assert "market_gate" in r["metrics"] and "vs_market_gate" in r["diffs"]
    assert abs(r["metrics"]["market_gate"]["brier"] - tab.loc["market_disagreement_top20", "brier"]) < 1e-12


# ---------------------------------------------------------------- leakage / information flow
def test_leakage_guard():
    for bad in ("p_routed", "brier_improvement", "y", "delta", "routed_agent_cost", "rescue", "row_id", "bogus"):
        for call in (lambda: H.FeatureBuilder(["p_direct", bad]), lambda: H.check_feature_columns([bad])):
            raises(H.LeakageError, call)
    hide = set(H.MARKET_COLUMNS) | {"is_augmented"}
    assert H.get_feature_columns(train, test) == [c for c in H.FEATURE_COLUMNS if c not in hide]
    assert H.get_feature_columns(train, test, use_market=True) == [c for c in H.FEATURE_COLUMNS if c != "is_augmented"]
    assert not ({"y", "p_routed", "brier_improvement", "delta"} & set(H.strip_outcomes(train).columns))


def test_score_sees_only_test_columns_and_fit_gets_copies():
    before = train["p_direct"].copy()
    folds = H.make_folds(train)
    Spy.reset()
    H.cross_validate(Spy, train, folds=folds, n_boot=10)
    # score() is called twice per fit: the full fold plus the small stateless-check subset
    visible = TEST_COLS - set(H.hidden_columns(False))
    assert all(cols == visible for cols in Spy.score_cols) and len(Spy.score_cols) == 10
    assert (train["p_direct"] == before).all(), "fit() modified the harness' frame"
    Spy.reset()
    with tempfile.TemporaryDirectory() as d:
        H.final_run(Spy, train, validation, final=True, n_boot=10, owner="spy", log_path=Path(d) / "l.csv")
    assert Spy.score_cols == [visible, visible] and Spy.fit_sizes == [len(train)]
    assert (train["p_direct"] == before).all(), "final_run: fit() modified the harness' train frame"


def test_cross_validate_fits_on_fold_train_only():
    folds = H.make_folds(train)
    Spy.reset()
    H.cross_validate(Spy, train, folds=folds, n_boot=10)
    assert Spy.fit_sizes == [len(tr) for tr, _ in folds]
    for ids, (tr, va) in zip(Spy.fit_rowids, folds):
        assert not (ids & set(train.iloc[va]["row_id"])), "held-out rows were used for fitting"


def test_question_memoriser_is_no_better_than_random():
    r = H.cross_validate(Memoriser, train, n_boot=100)
    assert r["metrics"]["method"]["brier"] > r["metrics"]["random_matched"]["brier"] - 0.01, r["metrics"]["method"]


def test_feature_builder_uses_train_statistics_only():
    fb = H.FeatureBuilder().fit(train)
    X = fb.transform(validation)
    for i in (0, 7, 40):
        assert np.allclose(fb.transform(validation.iloc[[i]]), X[i])
        assert np.allclose(fb.transform(validation.iloc[[i, i, i]])[0], X[i])
    # imputation uses the TRAIN median, standardisation the TRAIN mean/std
    row = validation.iloc[[0]].copy()
    row["question_word_count"] = np.nan
    j = fb.feature_names_.index("question_word_count")
    expected = (train["question_word_count"].median() - train["question_word_count"].mean()) / train["question_word_count"].std(ddof=0)
    assert abs(fb.transform(row)[0, j] - expected) < 1e-9
    # the value of a row must not change when other (extreme) rows are added to the scoring frame
    big = pd.concat([validation.iloc[[0]], validation.iloc[1:20].assign(direct_total_cost=1e6)])
    assert np.allclose(fb.transform(big)[0], X[0])


def test_feature_builder_clip():
    fb = H.FeatureBuilder(["direct_total_cost"]).fit(train)
    extreme = train.iloc[[0]].assign(direct_total_cost=1e9)
    assert abs(fb.transform(extreme)[0, 0]) == 5.0
    assert fb.transform(extreme)[0, 0] > 0
    free = H.FeatureBuilder(["direct_total_cost"], clip=None).fit(train)
    assert free.transform(extreme)[0, 0] > 100


# ---------------------------------------------------------------- statistics
def test_bootstrap_cluster_wider_than_row_and_sign_right():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 10)
    d = -1.0 + rng.normal(0, 1, 30)[g] + rng.normal(0, 0.1, 300)         # strong cluster effect, true mean -1
    a, b = d, np.zeros(300)
    m, lo, hi = H.paired_diff_ci(a, b, g, n_boot=2000)
    assert m < 0 and hi < 0 and lo < m < hi                                # method (a) lower loss -> negative diff
    _, rlo, rhi = H.paired_diff_ci(a, b, np.arange(300), n_boot=2000)
    assert (hi - lo) > 2 * (rhi - rlo), (hi - lo, rhi - rlo)


def test_bootstrap_percentile_endpoints():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(40), 5)
    values = rng.normal(0, 1, 200)
    m, lo, hi, reps = H.cluster_bootstrap_mean(values, g, n_boot=3000)
    assert abs(lo - np.percentile(reps, 2.5)) < 1e-12 and abs(hi - np.percentile(reps, 97.5)) < 1e-12
    assert 0.94 < np.mean((reps >= lo) & (reps <= hi)) < 0.96
    assert abs(m - values.mean()) < 1e-12


def test_paired_diff_sign_is_method_minus_reference():
    oracle = H.route_top_fraction(train, train["brier_improvement"], 0.2)
    comp = H._compare(train, oracle, 0.2, 100, H.SEED)
    direct = H.evaluate_route(train, np.zeros(len(train)))["brier"]
    mine = H.evaluate_route(train, oracle)["brier"]
    assert mine < direct
    assert abs(comp["diffs"]["vs_always_direct"][0] - (mine - direct)) < 1e-12 and comp["diffs"]["vs_always_direct"][0] < 0
    assert abs(H.paired_diff_ci([3.0, 3.0], [1.0, 1.0], [0, 1])[0] - 2.0) < 1e-12


def test_ridge_beats_direct_and_negated_target_is_worse():
    # harness sanity check on the secondary (market) run, where the signal is strong
    r = H.cross_validate(RidgeDelta, train, n_boot=300, use_market=True)
    direct = r["metrics"]["always_direct"]["brier"]
    assert r["metrics"]["method"]["brier"] < direct - 0.01
    neg = H.cross_validate(NegRidge, train, n_boot=100, use_market=True)
    assert neg["metrics"]["method"]["brier"] > r["metrics"]["method"]["brier"] + 0.01


def test_random_score_is_row_hash_and_close_to_random_baseline():
    a = RandomScore().score(train)
    sub = RandomScore().score(train.iloc[10:50])
    assert np.allclose(a[10:50], sub), "score of a row must not depend on the other rows"
    briers = []
    for seed in range(20):
        route = H.route_top_fraction(train, RandomScore(seed).score(train))
        briers.append(H.evaluate_route(train, route)["brier"])
    expected = H.baselines_table(train).loc["random_matched_top20", "brier"]
    assert abs(np.mean(briers) - expected) < 0.003, (np.mean(briers), expected)


# ---------------------------------------------------------------- guards and friendly errors
def test_split_guards():
    dev = pd.concat([train, validation], ignore_index=True)
    raises(ValueError, lambda: H.cross_validate(UncertaintyGate, validation, n_boot=10), "TRAIN frame")
    raises(ValueError, lambda: H.cross_validate(UncertaintyGate, dev, n_boot=10), "train + validation concatenated")
    raises(ValueError, lambda: H.final_run(UncertaintyGate, validation, train, final=True, log_path=None), "TRAIN frame")
    raises(ValueError, lambda: H.final_run(UncertaintyGate, train, dev, final=True, log_path=None), "VALIDATION frame")
    raises(ValueError, lambda: H.cross_validate_lopo(UncertaintyGate, dev, n_boot=10))
    raises(ValueError, lambda: H.cross_validate_forward(UncertaintyGate, validation, n_boot=10))


def test_score_output_validation_and_common_mistakes():
    cv = lambda factory: H.cross_validate(factory, train, n_boot=10)           # noqa: E731
    raises(RuntimeError, lambda: cv(lambda: Const(lambda f: np.zeros((len(f), 2)))), "predict_proba(X)[:, 1]")
    raises(RuntimeError, lambda: cv(lambda: Const(lambda f: np.zeros(len(f) - 1))), "values for")
    raises(RuntimeError, lambda: cv(lambda: Const(lambda f: np.full(len(f), np.nan))), "NaN")
    raises(RuntimeError, lambda: cv(lambda: Const(lambda f: f["y"].to_numpy())), "only sees the 34 test-file columns")
    raises(RuntimeError, lambda: cv(lambda: Const(lambda f: np.zeros(len(f)), fit_returns_self=False)), "return self")
    raises(RuntimeError, lambda: cv(lambda: Const(lambda f: pd.Series(np.zeros(len(f)), index=range(10**6, 10**6 + len(f))))), "index")
    raises(TypeError, lambda: cv(UncertaintyGate()), "FACTORY")
    shared = UncertaintyGate()
    raises(RuntimeError, lambda: cv(lambda: shared), "SAME object")
    raises(RuntimeError, lambda: cv(lambda: Const(lambda f: np.zeros(len(f) - 1))), "fold 0")
    # a Series whose index is the frame's index in another order is aligned, not rejected
    ok = H.cross_validate(lambda: Const(lambda f: f["direct_uncertainty"].sample(frac=1, random_state=0)), train, n_boot=10)
    gate = H.cross_validate(UncertaintyGate, train, n_boot=10)
    assert np.allclose(ok["oof_scores"], gate["oof_scores"])


def test_final_run_guards_log_and_counter():
    raises(RuntimeError, lambda: H.final_run(UncertaintyGate, train, validation), "VALIDATION")
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "sub" / "log.csv"
        buf = io.StringIO()
        with redirect_stdout(buf):
            H.final_run(UncertaintyGate, train, validation, final=True, n_boot=50, owner="a", log_path=log)
        assert "Validation look #1" in buf.getvalue()
        raises(RuntimeError, lambda: H.final_run(UncertaintyGate, train, validation, final=True, n_boot=50, owner="a", log_path=log),
               "already logged")
        # renamed but identical code + parameters, same owner: still refused (hash)
        raises(RuntimeError, lambda: H.final_run(UncertaintyGate, train, validation, final=True, n_boot=50, owner="a",
                                                 name="renamed", log_path=log), "already logged")
        buf = io.StringIO()
        with redirect_stdout(buf):                                   # another owner: allowed, look #2
            H.final_run(RidgeDelta, train, validation, final=True, n_boot=50, owner="b", log_path=log)
        assert "Validation look #2" in buf.getvalue()
        cv = H.cross_validate(UncertaintyGate, train, n_boot=50)
        H.log_result("g", "a", cv["summary"], log)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            H.log_result("g", "a", cv["summary"], log)              # exact duplicate: skipped
        assert any("skipped" in str(x.message) for x in w)
        df = pd.read_csv(log)
        assert list(df.columns) == H.LOG_COLUMNS and list(df["stage"]) == ["final", "final", "cv"]
        assert list(df["look_no"].dropna().astype(int)) == [1, 2]
        assert df["code_hash"].notna().all() and df.loc[2, "n_boot"] == 50 and df.loc[2, "fold_seed"] == H.SEED
        assert "diff_vs_direct_method_minus_ref" in df.columns and str(df.loc[2, "verdict"]).startswith("vs always_direct")
        # a log with another layout is refused with a clear message, not overwritten
        bad = Path(d) / "bad.csv"
        bad.write_text("a,b\n1,2\n")
        raises(ValueError, lambda: H.log_result("x", "y", {}, bad), "different column layout")
        assert bad.read_text() == "a,b\n1,2\n"
        # log_path=None: loud warning, nothing written
        buf = io.StringIO()
        with warnings.catch_warnings(record=True) as w, redirect_stdout(buf):
            warnings.simplefilter("always")
            H.final_run(UncertaintyGate, train, validation, final=True, n_boot=10, owner="z", log_path=None)
        assert "WARNING" in buf.getvalue() and any("NOT logged" in str(x.message) for x in w)


def test_default_log_path_is_repo_relative():
    assert H.DEFAULT_LOG == ROOT / "results" / "experiments.csv"
    assert (ROOT / ".gitattributes").read_text().split() == ["results/*.csv", "merge=union"]


def test_method_discovery_isolates_broken_files():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "good.py").write_text(
            "from router_harness import RouterMethod\nclass Good(RouterMethod):\n    name='good'\n"
            "    def fit(self, f): return self\n    def score(self, f): return f['direct_uncertainty'].to_numpy()\n")
        (Path(d) / "broken.py").write_text("import not_a_module_xyz\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            methods, failed = discover_methods(d)
        assert list(methods) == ["good"] and "broken.py" in failed


# ---------------------------------------------------------------- robustness variants
def test_lopo_forward_and_repeated():
    t0 = time.time()
    lopo = H.cross_validate_lopo(UncertaintyGate, train, n_boot=100)
    assert abs(lopo["metrics"]["method"]["brier"] - lopo["metrics"]["uncertainty_gate"]["brier"]) < 1e-12
    assert len(lopo["folds"]) == train["date_partition"].nunique() and lopo["summary"]["fold_seed"] == "lopo"
    fwd = H.cross_validate_forward(UncertaintyGate, train, n_boot=100)
    parts = sorted(train["date_partition"].unique())
    assert fwd["evaluated_partitions"] == parts[3:] and len(fwd["rows"]) == (train["date_partition"].isin(parts[3:])).sum()
    assert abs(fwd["metrics"]["method"]["brier"] - fwd["metrics"]["uncertainty_gate"]["brier"]) < 1e-12
    memo = H.cross_validate_forward(Memoriser, train, n_boot=50)            # unseen future questions: nothing to memorise
    assert memo["metrics"]["method"]["brier"] > memo["metrics"]["random_matched"]["brier"] - 0.02
    rep = H.repeated_cv(RidgeDelta, train, seeds=range(5), use_market=True)
    assert len(rep["per_seed"]) == 5 and rep["brier_sd"] >= 0 and rep["vs_gate_mean"] < 0
    r_l = H.cross_validate_lopo(RidgeDelta, train, n_boot=100)
    r_f = H.cross_validate_forward(RidgeDelta, train, n_boot=100)
    dt = time.time() - t0
    assert dt < 30, dt
    print(f"lopo/forward/repeated total {dt:.1f}s; ridge LOPO brier {r_l['summary']['brier']:.4f} "
          f"(gate {r_l['metrics']['uncertainty_gate']['brier']:.4f}); forward {r_f['summary']['brier']:.4f} "
          f"(gate {r_f['metrics']['uncertainty_gate']['brier']:.4f}, direct {r_f['metrics']['always_direct']['brier']:.4f})")


def test_ridge_runs_fast_and_n_features_logged():
    t0 = time.time()
    r = H.cross_validate(RidgeDelta, train, n_boot=1000)
    dt = time.time() - t0
    assert dt < 30, dt
    assert r["oof_scores"].shape == (len(train),) and np.isfinite(r["oof_scores"]).all()
    assert r["summary"]["n_features"] == max(r["n_features_per_fold"]) >= 20
    lo, hi = r["diffs"]["vs_always_direct"][1:]
    assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi
    print(f"ridge CV: {dt:.1f}s, brier={r['metrics']['method']['brier']:.4f}, "
          f"gate={r['metrics']['uncertainty_gate']['brier']:.4f}, direct={r['metrics']['always_direct']['brier']:.4f}")


# ---------------------------------------------------------------- round 2 additions
def test_constant_score_warns_and_stateful_score_raises():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        H.cross_validate(lambda: Const(lambda f: np.zeros(len(f))), train, n_boot=10)
    assert any("constant" in str(w.message) for w in caught), [str(w.message) for w in caught]
    # a rank-based score depends on the other rows in the scored frame: forbidden
    raises(ValueError, lambda: H.cross_validate(
        lambda: Const(lambda f: f["direct_uncertainty"].rank().to_numpy()), train, n_boot=10), "stateless")
    raises(ValueError, lambda: H.cross_validate(
        lambda: Const(lambda f: ((f["direct_uncertainty"] - f["direct_uncertainty"].mean())
                                 / f["direct_uncertainty"].std()).to_numpy()), train, n_boot=10), "other rows")
    # the shipped methods pass the stateless check without any warning about it
    for factory in (UncertaintyGate, RidgeDelta, RandomScore):
        H.cross_validate(factory, train, n_boot=10)


def test_verdict_mentions_market_gate_and_repeated_cv_keys():
    r = H.cross_validate(RidgeDelta, train, n_boot=100)
    assert "vs market_gate:" in r["summary"]["verdict"]
    rep = H.repeated_cv(UncertaintyGate, train, seeds=range(2), n_boot=20)
    for key in ("vs_market_mean", "vs_market_sd", "n_boot"):
        assert key in rep, key
    assert rep["n_boot"] == 20


def test_template_imports_and_leakage_did_you_mean():
    import importlib
    tpl = importlib.import_module("methods.template")
    assert hasattr(tpl, "target_help") and hasattr(tpl, "target_delta")
    raises(H.LeakageError, lambda: H.check_feature_columns(["direct_uncertainity"]), "did you mean 'direct_uncertainty'")


def test_duplicate_method_name_warns():
    src = ("from router_harness import RouterMethod\nclass {c}(RouterMethod):\n    name='dup'\n"
           "    def fit(self, f): return self\n    def score(self, f): return f['direct_uncertainty'].to_numpy()\n")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a.py").write_text(src.format(c="A"))
        (Path(d) / "b.py").write_text(src.format(c="B"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            discover_methods(d)
        assert any("already used" in str(w.message) for w in caught)


def test_notebook_smoke_does_not_touch_repo_log():
    """Runs notebook 02 in a throw-away copy of the repo (skipped when nbconvert is missing)."""
    try:
        import nbformat                                         # noqa: F401
        from nbconvert.preprocessors import ExecutePreprocessor  # noqa: F401
    except ImportError:
        print("skipped: nbconvert not installed")
        return
    import hashlib, shutil
    nb_path = ROOT / "notebooks" / "02_router_harness.ipynb"
    if not nb_path.exists():
        print("skipped: notebook 02 not found")
        return
    log = ROOT / "results" / "experiments.csv"
    before = hashlib.md5(log.read_bytes()).hexdigest() if log.exists() else None
    with tempfile.TemporaryDirectory() as d:
        copy = Path(d) / "repo"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("__pycache__", ".git", ".ipynb_checkpoints", ".venv"))
        import nbformat
        from nbconvert.preprocessors import ExecutePreprocessor
        nb = nbformat.read(copy / "notebooks" / "02_router_harness.ipynb", as_version=4)
        ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(copy / "notebooks")}})
    after = hashlib.md5(log.read_bytes()).hexdigest() if log.exists() else None
    assert before == after, "the notebook smoke test modified the real results/experiments.csv"


# ---------------------------------------------------------------- no-market primary analysis, encodings
class ColSpy(H.RouterMethod):
    """Records the columns fit() and score() receive."""
    name = "col_spy"
    seen = []

    def fit(self, frame):
        type(self).seen.append(set(frame.columns))
        return self

    def score(self, frame):
        type(self).seen.append(set(frame.columns))
        return frame["direct_uncertainty"].to_numpy()


def test_market_and_is_augmented_hidden_by_default():
    ColSpy.seen = []
    H.cross_validate(ColSpy, train, n_boot=10)
    assert ColSpy.seen and all(not (cols & set(H.MARKET_COLUMNS)) for cols in ColSpy.seen)
    assert all("is_augmented" not in cols for cols in ColSpy.seen)
    ColSpy.seen = []
    H.cross_validate_lopo(ColSpy, train, n_boot=10, use_market=True)
    assert all(set(H.MARKET_COLUMNS) <= cols and "is_augmented" not in cols for cols in ColSpy.seen)
    feats = H.get_feature_columns(train, test)
    assert not (set(feats) & set(H.MARKET_COLUMNS)) and "is_augmented" not in feats
    assert set(H.MARKET_COLUMNS) <= set(H.get_feature_columns(train, test, use_market=True))


def test_feature_builder_default_follows_visibility_and_explicit_market_fails():
    r = H.cross_validate(RidgeDelta, train, n_boot=10)
    rm = H.cross_validate(RidgeDelta, train, n_boot=10, use_market=True)
    assert r["summary"]["use_market"] is False and rm["summary"]["n_features"] == r["summary"]["n_features"] + 3
    raises(KeyError, lambda: H.cross_validate(lambda: RidgeDelta(feature_cols=["direct_market_disagreement"]),
                                              train, n_boot=10), "use_market=True")
    H.cross_validate(lambda: RidgeDelta(feature_cols=["direct_market_disagreement"]), train, n_boot=10, use_market=True)


def test_paper_encoding_view():
    v = H.paper_encoding_view(train)
    assert np.allclose(v["p_direct"], train["p_direct_paper_encoding"])
    assert np.allclose(v["brier_improvement"], train["brier_improvement_paper_encoding"])
    assert np.allclose(v["delta"], v["brier_improvement"])
    assert np.allclose(v["brier_improvement"], (v["p_direct"] - v["y"]) ** 2 - (v["p_routed"] - v["y"]) ** 2, atol=1e-6)
    assert (train["p_direct"] != train["p_direct_paper_encoding"]).any(), "fixture: encodings should differ"
    tv = H.paper_encoding_view(test)
    assert set(tv.columns) == set(test.columns)
    H.cross_validate(UncertaintyGate, v, n_boot=10)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s)")
    print("all tests passed")
