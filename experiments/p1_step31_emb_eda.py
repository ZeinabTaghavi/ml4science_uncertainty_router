"""Round 7 (secondary, text), R7 Step 2: how much routing signal the frozen embeddings carry (train only).

python experiments/p1_step31_emb_eda.py   (about 2 min; run p1_step30_embed.py first)
  -> outputs/p1/step31/pca_spearman.csv   Spearman rho of the first 5 PCA components with Delta and 1[Delta > 0]
                                           (PCA fitted on train; question-clustered bootstrap; Holm over all tests)
  -> outputs/p1/step31/question_share.csv  share of the variance of Delta and of 1[Delta > 0] that lies between
                                           questions (the most any question-only feature could explain), with
                                           its value when rows are permuted (no question effect)
  -> outputs/p1/step31/adversarial.csv     train-vs-test adversarial AUC on the embeddings (covariates only)
  -> outputs/p1/figures/emb_umap.png       UMAP of the train question embeddings, coloured by mean Delta per question

Only the primary pooling of each encoder (methods/_p1_emb.py; MiniLM mean, BGE [CLS]) is used here. Validation
outcomes are never read; the adversarial check reads the test texts only.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, ROOT  # noqa: E402
from experiments.p1_stats import boot_p, boot_reps, holm, spearman  # noqa: E402
from methods._p1_emb import FIELDS, embed  # noqa: E402

STEP = "step31"
PRIMARY = {"minilm": "mean", "bge": "cls"}
N_COMP = 5


def pca_spearman(tr) -> pd.DataFrame:
    """Spearman rho of the first ``N_COMP`` train-PCA components of each embedding with Delta and 1[Delta > 0]."""
    base = tr[["split_group_id"]].reset_index(drop=True).assign(delta=tr["brier_improvement"].to_numpy(float))
    base["help"] = (base["delta"] > 0).astype(float)
    rows = []
    for enc, pool in PRIMARY.items():
        for field in FIELDS:
            X, _ = embed(tr, enc, field, pool)
            Z = PCA(N_COMP, random_state=H.SEED).fit_transform(X)
            df = base.assign(**{f"pc{i + 1}": Z[:, i] for i in range(N_COMP)})
            for i in range(N_COMP):
                for target in ("delta", "help"):
                    stat = lambda f, c=f"pc{i + 1}", t=target: spearman(f[c], f[t])
                    reps = boot_reps(df, stat, n_boot=500)
                    est = stat(df)
                    lo, hi = np.percentile(reps, [2.5, 97.5])
                    rows.append({"encoder": enc, "field": field, "component": i + 1, "target": target, "rho": est,
                                 "lo": lo, "hi": hi, "p_boot": boot_p(est, reps)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_boot"])
    return out


def question_share(tr) -> pd.DataFrame:
    """Share of the variance of each target that lies between questions (question means), with a clustered CI."""
    rows = []
    for target, v in (("delta", tr["brier_improvement"].to_numpy(float)),
                      ("help", (tr["brier_improvement"].to_numpy(float) > 0).astype(float))):
        df = pd.DataFrame({"v": v, "split_group_id": tr["split_group_id"].to_numpy()})
        stat = lambda f: float(f.groupby("split_group_id")["v"].transform("mean").var() / f["v"].var())
        reps = boot_reps(df, stat, n_boot=500)
        rng = np.random.default_rng(H.SEED)
        null = [stat(df.assign(v=rng.permutation(df["v"].to_numpy()))) for _ in range(500)]
        rows.append({"target": target, "between_question_share": stat(df), "lo": np.percentile(reps, 2.5),
                     "hi": np.percentile(reps, 97.5), "null_mean (rows permuted)": float(np.mean(null)),
                     "null_95%": float(np.percentile(null, 95)), "n_questions": df["split_group_id"].nunique()})
    return pd.DataFrame(rows)


def adversarial(tr, te) -> pd.DataFrame:
    """'Train or test?' logistic classifier (C = 0.1) on PCA(16) of each embedding, question-grouped 5-fold CV.

    PCA and scaling are fitted on each fold's training rows. AUC 0.5 = no detectable covariate shift.
    """
    both = pd.concat([tr.assign(_is=0), te.assign(_is=1)], ignore_index=True)
    y, groups = both["_is"].to_numpy(), both["split_group_id"].to_numpy()
    rows = []
    for enc, pool in PRIMARY.items():
        for field in FIELDS:
            X, _ = embed(both, enc, field, pool)
            oof = np.zeros(len(both))
            for a, b in GroupKFold(5).split(X, y, groups):
                p = PCA(16, random_state=H.SEED).fit(X[a])
                Za, Zb = p.transform(X[a]), p.transform(X[b])
                mu, sd = Za.mean(0), Za.std(0) + 1e-12
                clf = LogisticRegression(C=0.1, max_iter=5000).fit((Za - mu) / sd, y[a])
                oof[b] = clf.predict_proba((Zb - mu) / sd)[:, 1]
            rows.append({"encoder": enc, "field": field, "auc_train_vs_test": roc_auc_score(y, oof),
                         "n_train": len(tr), "n_test": len(te)})
    return pd.DataFrame(rows)


def umap_figure(tr, path) -> None:
    """UMAP (2-D, cosine) of the unique train question embeddings of both encoders, coloured by mean Delta."""
    import umap
    q = tr.groupby("split_group_id", sort=True).agg(delta=("brier_improvement", "mean"), first=("row_id", "first"))
    first = tr.set_index("row_id").loc[q["first"]].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    lim = float(np.abs(q["delta"]).quantile(0.95))
    for ax, (enc, pool) in zip(axes, PRIMARY.items()):
        X, _ = embed(first, enc, "question", pool)
        Z = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=H.SEED).fit_transform(X)
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=q["delta"].to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, s=28,
                        edgecolor="0.3", linewidth=0.3)
        ax.set_title(f"{enc} ({pool} pooling), {len(q)} train questions", fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
    cb = fig.colorbar(sc, ax=axes, shrink=0.85)
    cb.set_label("mean Delta of the question (blue: routing helps)")
    fig.suptitle("UMAP of question embeddings (train only), coloured by mean Delta per question", fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    tr, _, te = H.load_data(ROOT / "data")
    out = OUT / STEP
    out.mkdir(parents=True, exist_ok=True)
    tabs = {"pca_spearman": pca_spearman(tr), "question_share": question_share(tr), "adversarial": adversarial(tr, te)}
    for k, t in tabs.items():
        t.to_csv(out / f"{k}.csv", index=False)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    umap_figure(tr, OUT / "figures" / "emb_umap.png")
    pd.set_option("display.width", 200)
    s = tabs["pca_spearman"]
    print(s.sort_values("p_boot").head(12).round(3).to_string())
    print("Holm-significant:", int((s["p_holm"] < 0.05).sum()), "of", len(s))
    print(tabs["question_share"].round(3).to_string())
    print(tabs["adversarial"].round(3).to_string())
