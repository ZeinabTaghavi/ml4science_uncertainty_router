"""Reproduce every P3 (regime router) number of the report, train only.

python experiments/p3_reproduce.py

Runs the six P3 step scripts in order and prints a per-step and total runtime. Nothing here reads a validation
or test outcome: step 2 and step 4 use only the *covariates* of the scoring splits (market-uncertainty mix), as
described in Appendix E of the report. The single validation look of the project is not touched.

The steps append to results/experiments.csv; ``log_result`` skips a row whose owner, name, configuration hash,
fraction and Brier are all unchanged, so a rerun only adds a re-verification row when a method's source hash
changed.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["p3_step01_baselines.py",   # tutorial P3a/P3b under four schemes
         "p3_step02_premise.py",     # per-regime correlations + coefficient stability
         "p3_step03_sweep.py",       # knob screen (21 configs)
         "p3_step04_shift.py",       # test-mix simulation, importance weights, unsure subset
         "p3_step05_finalists.py",   # finalists under the full protocol (n_boot=2000)
         "p3_step06_nomarket.py"]    # no-market reduction: theta2 sign in all 33 folds


def main() -> int:
    timings = []
    for step in STEPS:
        print(f"=== {step}", flush=True)
        t0 = time.perf_counter()
        subprocess.run([sys.executable, str(ROOT / "experiments" / step)], check=True, cwd=ROOT)
        timings.append((step, time.perf_counter() - t0))
    print("\n=== P3 reproduction summary", flush=True)
    for step, dt in timings:
        print(f"  {step:26s} {dt:6.1f} s")
    print(f"  {'total':26s} {sum(dt for _, dt in timings):6.1f} s")
    print("\nNumbers: Sections 4--5 and Appendix E of the report; rows owner 'christine' in results/experiments.csv.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
