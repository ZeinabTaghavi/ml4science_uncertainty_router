"""Regenerate every P1 table and figure of the report into outputs/p1/ (git-ignored).

python experiments/p1_reproduce.py [--emb | --emb-only]
With --emb-only, only steps 30-34 run (they need nothing from the other steps). With --emb, the SECONDARY text analysis of R7 (frozen embeddings, steps 30-34) runs after everything else; the
encoding step uses GPU 0 if available (CUDA_VISIBLE_DEVICES=0) and needs torch and sentence-transformers.
Runs the step scripts in order (train only; log_result skips a row whose owner, name, config hash, fraction and
Brier are all unchanged, so a rerun appends a re-verification row only when a method's constructor/source hash
changed, e.g. after the merge of main on 2026-12-01), the figure/table scripts, and re-creates the test submission into
outputs/p1/final_check/ and checks it equals the committed results/submission_p1.csv (never overwrites it).
The figures used in the report are copied to results/p1_figures/ (committed, so they can be read without a rerun).
The single validation look (experiments/p1_final.py validation) was run once; its numbers are the committed
results/p1_final/*.csv. They are never recomputed; the log rows (stage == final) are copied to
outputs/p1/report/validation_from_log.csv as a cross-check.
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["p1_step01_baseline.py", "p1_step02_ystar.py", "p1_step03_exact.py", "p1_step04_variance.py",
         "p1_step05_tuned_blend.py", "p1_step06_direct_baselines.py", "p1_step07_budget.py",
         "p1_step08_ablations.py", "p1_step09_text.py", "p1_step12_datacard_baselines.py",
         "p1_eda.py", "p1_step13_feature_sets.py", "p1_step14_main_table.py", "p1_step15_group_ablation.py",
         "p1_step16_hparams.py", "p1_step17_fit_gap.py", "p1_step18_covariance.py", "p1_step19_rank.py",
         "p1_step20_nested.py", "p1_step21_shifted_gate.py", "p1_step23_learning_curve.py", "p1_step28_within_fold.py",
         "p1_step22_figures.py",
         "p1_step24_recency.py", "p1_step25_half.py", "p1_step26_pooled.py", "p1_step27_rank_ensemble.py", "p1_step29_within_fold_all.py",
         "p1_figures.py", "p1_report_numbers.py"]
EMB_STEPS = ["p1_step30_embed.py", "p1_step31_emb_eda.py", "p1_step32_emb_eval.py", "p1_step33_emb_detail.py",
             "p1_step34_emb_audit.py"]
REPORT_FIGURES = ["eda_target.png", "eda_univariate.png", "eda_shift.png", "delta_frontier.png", "ablation_groups.png",
                  "budget_curves_ci.png", "per_model_forest.png", "train_vs_validation.png", "learning_curve.png",
                  "eda_model_p.png"]


def copy_report_figures() -> None:
    """Copy the figures used in Final report v2 from outputs/p1/figures/ to results/p1_figures/ (committed)."""
    import shutil
    dst = ROOT / "results" / "p1_figures"
    dst.mkdir(parents=True, exist_ok=True)
    for f in REPORT_FIGURES:
        shutil.copy2(ROOT / "outputs" / "p1" / "figures" / f, dst / f)

def run_emb_steps() -> None:
    """The SECONDARY text-embedding steps 30-34 (R7); the encoding step alone may use GPU 0."""
    import os
    for s in EMB_STEPS:
        print(f"=== {s} (secondary, text embeddings)", flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0" if s == "p1_step30_embed.py" else "")
        subprocess.run([sys.executable, str(ROOT / "experiments" / s)], check=True, cwd=ROOT, env=env)


if __name__ == "__main__":
    if "--emb-only" in sys.argv[1:]:
        run_emb_steps()
        sys.exit(0)
    for s in STEPS:
        print(f"=== {s}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "experiments" / s)], check=True, cwd=ROOT)
    copy_report_figures()
    subprocess.run([sys.executable, str(ROOT / "experiments" / "p1_final.py"), "submission-check"], check=True, cwd=ROOT)
    log = pd.read_csv(ROOT / "results" / "experiments.csv", dtype=str, keep_default_na=False)
    fin = log[(log["stage"] == "final") & (log["owner"] == "zeinab")]
    out = ROOT / "outputs" / "p1" / "report"
    out.mkdir(parents=True, exist_ok=True)
    fin.to_csv(out / "validation_from_log.csv", index=False)
    print(f"validation looks by owner zeinab in the log: {len(fin)} -> {out / 'validation_from_log.csv'}")
    if "--emb" in sys.argv[1:]:
        run_emb_steps()
