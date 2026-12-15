"""Reproduce all three router families of the report from the frozen logs (CPU only).

python experiments/reproduce_all.py                # all three families (~45 min, dominated by family (a))
python experiments/reproduce_all.py --only c       # one or more families, comma separated
python experiments/reproduce_all.py --skip-a       # same as --only b,c

Family (a), expected-gain scores and the test submission (about 42 min):
    experiments/p1_reproduce.py
Family (b), gain regressors (about 30 s):
    notebooks/02_Nolan_hurdle.ipynb and notebooks/02_Nolan_shrunkresidual.ipynb, executed to outputs/ (LOPO and
    forward, about 12 s each), then experiments/p2_family_b_within.py (per-fold ranking, about 4 s)
Family (c), regime routers, secondary market analysis (about 30 s):
    experiments/p3_reproduce.py

Every family writes its figures/tables under outputs/ (git-ignored) and appends only *new* rows to
results/experiments.csv: ``log_result`` skips a row whose owner, name, configuration hash, fraction and Brier
are unchanged, so a rerun is a no-op unless a method's source changed. No validation or test outcome is read;
the committed validation looks and the test submission are not recomputed.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "reproduce"


def run(cmd: list[str], label: str) -> float:
    print(f"=== {label}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, cwd=ROOT)
    return time.perf_counter() - t0


def family_a() -> float:
    return run([sys.executable, str(ROOT / "experiments" / "p1_reproduce.py")], "family (a): p1_reproduce.py")


def family_b() -> float:
    OUT.mkdir(parents=True, exist_ok=True)
    dt = 0.0
    for nb in ("02_Nolan_hurdle.ipynb", "02_Nolan_shrunkresidual.ipynb"):
        dt += run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                   str(ROOT / "notebooks" / nb), "--output-dir", str(OUT), "--output", nb],
                  f"family (b): notebooks/{nb}")
    dt += run([sys.executable, str(ROOT / "experiments" / "p2_family_b_within.py")],
              "family (b): p2_family_b_within.py")
    return dt


def family_c() -> float:
    return run([sys.executable, str(ROOT / "experiments" / "p3_reproduce.py")], "family (c): p3_reproduce.py")


FAMILIES = {"a": ("family (a), expected-gain scores", family_a),
            "b": ("family (b), gain regressors", family_b),
            "c": ("family (c), regime routers", family_c)}


def main() -> int:
    args = sys.argv[1:]
    only = {k.strip() for k in args[args.index("--only") + 1].split(",")} if "--only" in args else set(FAMILIES)
    if "--skip-a" in args:
        only.discard("a")
    unknown = only - set(FAMILIES)
    if unknown:
        print(f"unknown family/families: {sorted(unknown)}; choose from a, b, c")
        return 2
    timings = []
    for key in [k for k in FAMILIES if k in only]:
        label, fn = FAMILIES[key]
        dt = fn()
        timings.append((label, dt))
    print("\n=== reproduction summary", flush=True)
    for label, dt in timings:
        print(f"  {label:34s} {dt / 60:5.1f} min")
    print(f"  {'total':34s} {sum(dt for _, dt in timings) / 60:5.1f} min")
    print("\nOutputs under outputs/ (git-ignored); new log rows, if any, in results/experiments.csv.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
