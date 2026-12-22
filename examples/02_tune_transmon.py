"""Tune a transmon's pad width until its *converged* E_C hits a target.

Workflow: (1) tune on a fast mesh, (2) measure that mesh's systematic offset
with one converged (Richardson) extraction, (3) re-tune against the corrected
target, (4) verify the final geometry at converged accuracy.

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


log = lambda x, v: print(f"  pad_width = {x:7.2f} um -> E_C = {v:7.2f} MHz (tuning mesh)", flush=True)

# Pass 1: tune on the fast mesh
print("Pass 1: tune on the fast mesh")
res1 = tune(ec_MHz, TARGET_EC_MHZ, x0=455, x1=520, rtol=2e-3, max_evals=8, bounds=(200, 800), callback=log)
print(res1.summary("pad_width", " um"))


def converged(width):
    conv = extract_converged(layout_for(width), MeshOptions(min_size=4))
    return conv.extrapolate(lambda c: analyze_transmon(c, PADS).ec_GHz * 1e3)


# The fast mesh has a systematic offset. Measure it once at the pass-1 answer...
est1 = converged(res1.x)
offset = res1.value - est1.value
print(f"\nConverged E_C at {res1.x:.2f} um: {est1}  -> tuning-mesh offset {offset:+.2f} MHz")

# Pass 2: re-tune against the offset-corrected target, starting from pass 1
print(f"\nPass 2: tune to {TARGET_EC_MHZ + offset:.2f} MHz on the fast mesh (= {TARGET_EC_MHZ} MHz converged)")
res2 = tune(ec_MHz, TARGET_EC_MHZ + offset, x0=res1.x, x1=res1.x + 15, rtol=1e-3, max_evals=6,
            bounds=(200, 800), callback=log)
print(res2.summary("pad_width", " um"))

# ...and verify the final geometry at converged accuracy
est2 = converged(res2.x)
print(f"\nFINAL: pad_width = {res2.x:.2f} um -> converged E_C = {est2}  (target {TARGET_EC_MHZ} MHz)")

fig, ax = plt.subplots(figsize=(7.5, 4.5))
for k, (res, color, name) in enumerate(((res1, "#2a6fdb", "pass 1"), (res2, "#9b59b6", "pass 2"))):
    xs, vs = zip(*res.history)
    ax.plot(xs, vs, "o", color=color, ms=8, label=f"{name}: fast-mesh solves")
ax.errorbar([res1.x], [est1.value], yerr=[est1.error], fmt="s", color="#e69f00", capsize=4,
            label="converged check after pass 1")
ax.errorbar([res2.x], [est2.value], yerr=[est2.error], fmt="s", color="#2e9e5b", capsize=4, ms=8,
            label=f"final, converged: {est2.value:.1f} ± {est2.error:.1f} MHz")
ax.axhline(TARGET_EC_MHZ, color="#e0413a", ls="--", label=f"target {TARGET_EC_MHZ:.0f} MHz")
ax.set_xlabel("TransmonPocket pad_width (µm)")
ax.set_ylabel("E_C / h (MHz)")
ax.set_title(f"Automatic tuning: {res1.n_evals + res2.n_evals} fast solves + 2 converged checks")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "images" / "tuning.png", dpi=140)
print("saved images/tuning.png")
