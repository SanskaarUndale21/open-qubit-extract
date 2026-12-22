"""Design-for-yield study of the 4-qubit chip from
https://github.com/SanskaarUndale21/four-qubit-transmon-chip

Linear chain Q1-Q2-Q3-Q4, fixed-frequency transmons, CR-style two-qubit gates.
Compares the original frequency plan against an optimised plan, with and
without post-fabrication laser trimming, over a range of junction spreads.

Run:  python examples/03_chip_yield.py      (needs matplotlib; no field solver)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from oqe.yield_model import ChipModel, TrimModel, optimize_frequencies, simulate_yield

ROOT = Path(__file__).resolve().parent.parent
edges = [(0, 1), (1, 2), (2, 3)]
# Anharmonicities extracted from the layout by examples/04_four_qubit_couplings.py
# (the chip's original table assumed E_C = 250 MHz, i.e. alpha ~ -285 MHz).
alpha = [-361.4, -346.1, -343.4, -348.9]          # MHz
original = ChipModel(edges, [4.8, 5.0, 5.2, 5.4], alpha)

SIGMA_DESIGN = 0.02                              # 2 % junction-resistance spread
starts = [original.freqs_GHz,                    # the existing ramp
          np.array([5.25, 5.05, 5.25, 5.05]),    # high-low alternation
          np.array([5.05, 5.25, 5.05, 5.25])]    # low-high alternation
optimised, trace = optimize_frequencies(original, SIGMA_DESIGN, band_GHz=(4.7, 5.6),
                                        step_MHz=10, n_samples=6000, starts=starts)

print("Original plan  :", original.freqs_GHz, "GHz")
print("Optimised plan :", np.round(optimised.freqs_GHz, 3), "GHz, CR directions", optimised.directions)
for name, chip in (("original", original), ("optimised", optimised)):
    print(f"\n{name} @ sigma_R = {SIGMA_DESIGN:.0%} (independent samples):")
    print(simulate_yield(chip, SIGMA_DESIGN, 50000, seed=12345).summary())
    print(" + laser trimming (5 MHz):",
          simulate_yield(chip, SIGMA_DESIGN, 50000, seed=12345, trim=TrimModel(5.0)).summary().splitlines()[0])

sigmas = np.linspace(0.0025, 0.05, 20)
curves = {
    "original plan": (original, None, "#888888", "-"),
    "optimised plan": (optimised, None, "#2a6fdb", "-"),
    "original + laser trim": (original, TrimModel(5.0), "#888888", "--"),
    "optimised + laser trim": (optimised, TrimModel(5.0), "#2a6fdb", "--"),
}
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
for label, (chip, trim, color, ls) in curves.items():
    ys = [simulate_yield(chip, s, 20000, seed=7, trim=trim).yield_fraction for s in sigmas]
    ax.plot(sigmas * 100, np.array(ys) * 100, ls, color=color, lw=2.2, label=label)
ax.axvline(SIGMA_DESIGN * 100, color="k", lw=0.8, ls=":")
ax.text(SIGMA_DESIGN * 100 + 0.1, 5, "typical\nfab spread", fontsize=8)
ax.set_xlabel("junction resistance spread  sigma_R (%)")
ax.set_ylabel("chip yield (%)")
ax.set_ylim(0, 101)
ax.set_title("4-qubit chip: yield vs fabrication spread")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

res_o = simulate_yield(original, SIGMA_DESIGN, 50000, seed=3)
res_b = simulate_yield(optimised, SIGMA_DESIGN, 50000, seed=3)
rules = [k for k in res_o.failures_by_rule if res_o.failures_by_rule[k] > 0.001 or res_b.failures_by_rule[k] > 0.001]
x = np.arange(len(rules))
ax2.barh(x + 0.2, [100 * res_o.failures_by_rule[r] for r in rules], 0.4, color="#888888", label="original")
ax2.barh(x - 0.2, [100 * res_b.failures_by_rule[r] for r in rules], 0.4, color="#2a6fdb", label="optimised")
ax2.set_yticks(x, [r.replace("_", " ") for r in rules])
ax2.set_xlabel("chips affected (%)")
ax2.set_title(f"What kills chips at sigma_R = {SIGMA_DESIGN:.0%}")
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(ROOT / "images" / "yield_vs_sigma.png", dpi=140)
print("\nSaved images/yield_vs_sigma.png")
