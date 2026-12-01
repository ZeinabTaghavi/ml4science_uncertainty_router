"""Step 1: reproduce the Step 0 P1 numbers with the restored no-market harness, plus the reference policies.

python experiments/p1_step01_baseline.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.p1_common import evaluate_all, line, table  # noqa: E402
from methods.plugin_expected_gain import PluginExpectedGain, PluginGateBlend  # noqa: E402
from methods.ridge_delta import RidgeDelta  # noqa: E402
from methods.uncertainty_gate import UncertaintyGate  # noqa: E402

STEP = "step01"
outs = [
    evaluate_all("uncertainty_gate_policy", UncertaintyGate, step=STEP, notes="reference policy via harness"),
    evaluate_all("ridge_delta_a10_nomarket", lambda: RidgeDelta(alpha=10.0), step=STEP, notes="reference ridge"),
    evaluate_all("p1_plugin_expected_gain", PluginExpectedGain, step=STEP, notes="Step 0 P1, no market"),
    evaluate_all("p1_plugin_gate_blend_b015", PluginGateBlend, step=STEP, notes="Step 0 P1 blend beta=0.15"),
    evaluate_all("p1_plugin_expected_gain", lambda: PluginExpectedGain(use_market=True), use_market=True,
                 step=STEP, notes="SECONDARY market twin"),
    evaluate_all("p1_plugin_gate_blend_b015", lambda: PluginGateBlend(use_market=True), use_market=True,
                 step=STEP, notes="SECONDARY market twin"),
    evaluate_all("p1_plugin_expected_gain", PluginExpectedGain, encoding="paper", step=STEP, notes="paper encoding"),
    evaluate_all("p1_plugin_gate_blend_b015", PluginGateBlend, encoding="paper", step=STEP, notes="paper encoding"),
]
for o in outs:
    print(line(o))
print(table(outs).to_string())
