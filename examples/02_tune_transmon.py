"""Tune a transmon's pad width until E_C hits a target, then verify with a
converged (Richardson-extrapolated) extraction.

    QT_QPA_PLATFORM=offscreen python examples/02_tune_transmon.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qiskit_metal import designs
from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket

from oqe.capacitance import extract_capacitance, extract_converged
from oqe.lom import analyze_transmon
from oqe.mesh import MeshOptions
from oqe.metal import layout_from_metal
from oqe.optimize import tune

ROOT = Path(__file__).resolve().parent.parent
TARGET_EC_MHZ = 270.0
PADS = ("Q1_pad_top", "Q1_pad_bot")
TUNE_MESH = MeshOptions(min_size=6)          # coarse mesh for the search


def layout_for(pad_width_um: float):
    design = designs.DesignPlanar()
    TransmonPocket(design, "Q1", options=dict(
        pad_width=f"{pad_width_um}um", pocket_width=f"{pad_width_um + 195}um",
        connection_pads=dict(a=dict(loc_W=+1, loc_H=+1))))
    design.rebuild()
    return layout_from_metal(design, ["Q1"], margin_um=300)


def ec_MHz(pad_width_um: float, mesh=TUNE_MESH) -> float:
    cap = extract_capacitance(layout_for(pad_width_um), mesh)
    return analyze_transmon(cap, PADS).ec_GHz * 1e3


res = tune(ec_MHz, TARGET_EC_MHZ, x0=455, x1=520, rtol=2e-3, max_evals=8, bounds=(200, 800),
           callback=lambda x, v: print(f"  pad_width = {x:7.2f} um -> E_C = {v:7.2f} MHz", flush=True))
print(res.summary("pad_width", " um"))

# The coarse tuning mesh carries a systematic offset; check the answer converged
conv = extract_converged(layout_for(res.x), MeshOptions(min_size=4))
est = conv.extrapolate(lambda c: analyze_transmon(c, PADS).ec_GHz * 1e3)
print(f"\nConverged check at pad_width = {res.x:.2f} um: E_C = {est}")
print(f"Offset of the tuning mesh: {res.value - est.value:+.2f} MHz "
      f"({100 * (res.value / est.value - 1):+.2f} %)")

xs, vs = zip(*res.history)
fig, ax = plt.subplots(figsize=(7, 4.3))
ax.plot(xs, vs, "o", color="#2a6fdb", ms=8, label="field solves (tuning mesh)")
for k, (x, v) in enumerate(res.history, 1):
    ax.annotate(str(k), (x, v), xytext=(6, 4), textcoords="offset points", fontsize=9)
ax.axhline(TARGET_EC_MHZ, color="#e0413a", ls="--", label=f"target {TARGET_EC_MHZ:.0f} MHz")
ax.errorbar([res.x], [est.value], yerr=[est.error], fmt="s", color="#2e9e5b", capsize=4,
            label="converged check (Richardson)")
ax.set_xlabel("TransmonPocket pad_width (µm)")
ax.set_ylabel("E_C / h (MHz)")
ax.set_title(f"Automatic tuning: {res.n_evals} field solves")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(ROOT / "images" / "tuning.png", dpi=140)
print("saved images/tuning.png")
