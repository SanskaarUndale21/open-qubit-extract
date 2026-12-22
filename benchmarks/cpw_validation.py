"""Analytic validation: coplanar-waveguide capacitance per unit length.

Conformal mapping gives the exact capacitance per length of a CPW on a thick
substrate, c = 2 eps0 (eps_r + 1) K(k)/K(k'). The box faces at the two ends of
the line are zero-normal-field (mirror) planes, so a short segment behaves as
an infinitely long line, and C / L can be compared with the formula directly.

The study runs three geometries (different w/s ratios, i.e. impedances), with
both volume-meshing strategies, and writes benchmarks/results/cpw_validation.json
and images/cpw_validation.png.

    python benchmarks/cpw_validation.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import box

from oqe.capacitance import extract_converged
from oqe.layout import Layout
from oqe.lom import cpw_capacitance_per_m
from oqe.mesh import MeshOptions

ROOT = Path(__file__).resolve().parent.parent
L = 40.0
cases = [(10, 6), (15, 9), (20, 4)]       # (centre width w, gap s) in µm


def layout(w, s, G=300):
    nets = {"signal": box(-w / 2, 0, w / 2, L),
            "ground": box(-w / 2 - s - G, 0, -w / 2 - s, L).union(box(w / 2 + s, 0, w / 2 + s + G, L))}
    return Layout(nets=nets, window=(-w / 2 - s - G, 0, w / 2 + s + G, L))


results = []
fig, axes = plt.subplots(1, len(cases), figsize=(15, 4.2))
for ax, (w, s) in zip(axes, cases):
    exact = cpw_capacitance_per_m(w, s) * 1e12
    for sizing, color in (("surface", "#2a6fdb"), ("field", "#2e9e5b")):
        h0 = min(w, s) / 6
        conv = extract_converged(layout(w, s), MeshOptions(min_size=h0, max_size=40 * h0, metal_size=10 * h0,
                                                           volume_sizing=sizing), n_procs=1)
        est = conv.extrapolate(lambda c: c.total("signal") / (L * 1e-6) * 1e12)
        err_f = 100 * (est.finest / exact - 1)
        err_x = 100 * (est.value / exact - 1)
        results.append(dict(w_um=w, s_um=s, sizing=sizing, analytic_pF_per_m=exact, levels=est.levels,
                            h_um=conv.h, extrapolated=est.value, order_p=est.order_p,
                            err_finest_pct=err_f, err_extrapolated_pct=err_x))
        print(f"w={w} s={s} [{sizing:7}] analytic {exact:.2f}  finest {est.finest:.2f} ({err_f:+.2f}%)  "
              f"extrapolated {est.value:.2f} ({err_x:+.2f}%)  p={est.order_p:.2f}", flush=True)
        ax.plot(conv.h, [100 * (v / exact - 1) for v in est.levels], "o-", color=color, lw=2,
                label=f"{sizing} sizing")
        ax.plot([0], [err_x], "s", color=color, ms=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"CPW w = {w} µm, s = {s} µm  (analytic {exact:.1f} pF/m)", fontsize=10)
    ax.set_xlabel("edge element size h (µm)   [h = 0: extrapolated]")
    ax.set_ylabel("error vs conformal mapping (%)")
    ax.grid(alpha=0.3)
    ax.set_xlim(left=-0.1)
axes[0].legend(fontsize=9)
fig.suptitle("Analytic validation: FEM converges from above; Richardson limit lands on the exact value")
fig.tight_layout()
fig.savefig(ROOT / "images" / "cpw_validation.png", dpi=140)
(ROOT / "benchmarks" / "results").mkdir(parents=True, exist_ok=True)
(ROOT / "benchmarks" / "results" / "cpw_validation.json").write_text(json.dumps(results, indent=2))
print("saved images/cpw_validation.png")
