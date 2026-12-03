"""Regenerate every P1 table and figure of the report into outputs/p1/ (git-ignored).

python experiments/p1_reproduce.py
Runs the step scripts in order (train only; log_result skips a row whose owner, name, config hash, fraction and
Brier are all unchanged, so a rerun appends a re-verification row only when a method's constructor/source hash
changed, e.g. after the merge of main on 2026-12-01), the figure/table scripts, and re-creates the test submission into
outputs/p1/final_check/ and checks it equals the committed results/submission_p1.csv (never overwrites it).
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
         "p1_step16_hparams.py", "p1_step17_fit_gap.py", "p1_figures.py", "p1_report_numbers.py"]

if __name__ == "__main__":
    for s in STEPS:
        print(f"=== {s}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "experiments" / s)], check=True, cwd=ROOT)
    subprocess.run([sys.executable, str(ROOT / "experiments" / "p1_final.py"), "submission-check"], check=True, cwd=ROOT)
    log = pd.read_csv(ROOT / "results" / "experiments.csv", dtype=str, keep_default_na=False)
    fin = log[(log["stage"] == "final") & (log["owner"] == "zeinab")]
    out = ROOT / "outputs" / "p1" / "report"
    out.mkdir(parents=True, exist_ok=True)
    fin.to_csv(out / "validation_from_log.csv", index=False)
    print(f"validation looks by owner zeinab in the log: {len(fin)} -> {out / 'validation_from_log.csv'}")
