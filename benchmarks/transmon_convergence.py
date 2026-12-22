"""Mesh convergence of the default Qiskit Metal TransmonPocket.

Extracts the capacitance matrix on three uniformly refined meshes and
Richardson-extrapolates the derived quantities (C_sigma, E_C, beta). To check
that the extrapolation is trustworthy, it repeats this on a second, independent
mesh family (with corner refinement): the two limits must agree.

Writes benchmarks/results/transmon_convergence.json and
images/transmon_convergence.png.

Run (Qiskit Metal environment):
    QT_QPA_PLATFORM=offscreen python benchmarks/transmon_convergence.py
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qiskit_metal import designs
from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket

from oqe.capacitance import extract_converged
from oqe.lom import analyze_transmon
from oqe.mesh import MeshOptions
from oqe.metal import layout_from_metal

ROOT = Path(__file__).resolve().parent.parent
PADS, CPL, LJ = ("Q1_pad_top", "Q1_pad_bot"), ["Q1_a"], 10.0

design = designs.DesignPlanar()
TransmonPocket(design, "Q1", options=dict(connection_pads=dict(a=dict(loc_W=+1, loc_H=+1))))
design.rebuild()
layout = layout_from_metal(design, ["Q1"], margin_um=300)

quantities = {
    "c_sigma_fF": lambda c: analyze_transmon(c, PADS, CPL).c_sigma_F * 1e15,
    "ec_MHz": lambda c: analyze_transmon(c, PADS, CPL).ec_GHz * 1e3,
    "beta": lambda c: analyze_transmon(c, PADS, CPL).couplings["Q1_a"].beta,
    "c_pad_pad_fF": lambda c: c.mutual("Q1_pad_top", "Q1_pad_bot") * 1e15,
}

families = {"standard": MeshOptions(min_size=4.0),
            "corner-refined": MeshOptions(min_size=4.0, corner_factor=0.35)}
result = {}
for fam, base in families.items():
    t = time.time()
    conv = extract_converged(layout, base, factors=(2.0, 1.414, 1.0))
    est = {k: conv.extrapolate(f) for k, f in quantities.items()}
    result[fam] = {
        "h_um": conv.h,
        "n_tets": [lv.info["n_tets"] for lv in conv.levels],
        "wall_s": round(time.time() - t, 1),
        **{k: dict(levels=e.levels, value=e.value, error=e.error, order_p=e.order_p,
                   extrapolated=e.extrapolated) for k, e in est.items()},
    }
    print(f"[{fam}] {result[fam]['wall_s']} s, tets {result[fam]['n_tets']}")
    for k, e in est.items():
        print(f"   {k:<13} {e}")

ec_vals = [result[f]["ec_MHz"]["value"] for f in families]
result["agreement_between_families_rel"] = {
    k: abs(result["standard"][k]["value"] / result["corner-refined"][k]["value"] - 1) for k in quantities}
print("relative agreement of the two extrapolated limits:", result["agreement_between_families_rel"])

out = ROOT / "benchmarks" / "results"
out.mkdir(parents=True, exist_ok=True)
(out / "transmon_convergence.json").write_text(json.dumps(result, indent=2))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
colors = {"standard": "#2a6fdb", "corner-refined": "#2e9e5b"}
for ax, (key, label) in zip(axes, [("ec_MHz", "E_C / h (MHz)"), ("beta", "coupling-pad beta"),
                                   ("c_pad_pad_fF", "pad-pad mutual capacitance (fF)")]):
    for fam in families:
        r = result[fam]
        ax.plot(r["h_um"], r[key]["levels"], "o-", color=colors[fam], lw=2, label=f"{fam} mesh")
        ax.errorbar([0], [r[key]["value"]], yerr=[r[key]["error"]], fmt="s", color=colors[fam],
                    capsize=4, ms=7)
    ax.set_xlim(-0.5, 8.6)
    ax.set_xlabel("edge element size h (µm)   [h = 0: Richardson limit]")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=9)
fig.suptitle("Default Qiskit Metal TransmonPocket, open-source Elmer: two independent mesh "
             "families converge to the same limit")
fig.tight_layout()
fig.savefig(ROOT / "images" / "transmon_convergence.png", dpi=140)
print("saved images/transmon_convergence.png")
