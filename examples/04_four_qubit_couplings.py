"""Extract every qubit of the 4-qubit chip: E_C, the junction each qubit needs
for its target frequency, qubit-bus couplings g, and the bus-mediated
qubit-qubit exchange J.

    QT_QPA_PLATFORM=offscreen python examples/04_four_qubit_couplings.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from four_qubit_design import BUS_LENGTHS_MM, TARGET_F01_GHZ, build_design  # noqa: E402

from oqe.capacitance import extract_capacitance  # noqa: E402
from oqe.lom import (Resonator, analyze_transmon, bus_coupling_J, cpw_capacitance_per_m,  # noqa: E402
                     cpw_phase_velocity, ej_for_f01, lj_from_ej)
from oqe.mesh import MeshOptions  # noqa: E402
from oqe.metal import layout_from_metal  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
design = build_design()
c_line = cpw_capacitance_per_m(10, 6)
v = cpw_phase_velocity()
bus_of = {("Q1", "c"): "bus12", ("Q2", "a"): "bus12", ("Q2", "c"): "bus23",
          ("Q3", "a"): "bus23", ("Q3", "c"): "bus34", ("Q4", "a"): "bus34"}
bus_f = {b: v / (2 * L * 1e-3) / 1e9 for b, L in BUS_LENGTHS_MM.items()}

results = {}
for q in ["Q1", "Q2", "Q3", "Q4"]:
    layout = layout_from_metal(design, [q], margin_um=250)
    cap = extract_capacitance(layout, MeshOptions(min_size=5))
    pads = (f"{q}_pad_top", f"{q}_pad_bot")
    couplers = [n for n in cap.nets if n.startswith(f"{q}_") and n not in pads]
    resonators = {}
    for n in couplers:
        pin = n.split("_", 1)[1]
        if (q, pin) in bus_of:
            b = bus_of[(q, pin)]
            resonators[n] = Resonator(bus_f[b], c_line, BUS_LENGTHS_MM[b] * 1e-3)
    # E_C including the bus loading -> the junction that puts f01 on target
    ec = analyze_transmon(cap, pads, couplers, resonators).ec_GHz
    ej = ej_for_f01(TARGET_F01_GHZ[q], ec)
    r = analyze_transmon(cap, pads, couplers, resonators, ej_GHz=ej)
    print(f"\n=== {q} ===  ({cap.info['n_tets']} tets, {cap.info['mesh_s'] + cap.info['solve_s']:.0f} s)")
    print(r.summary())
    print(f"  junction for {TARGET_F01_GHZ[q]} GHz: L_J = {lj_from_ej(ej):.2f} nH")
    results[q] = dict(ec_MHz=r.ec_GHz * 1e3, c_sigma_fF=r.c_sigma_F * 1e15, lj_nH=lj_from_ej(ej),
                      f01_GHz=r.f01_GHz, alpha_MHz=r.anharmonicity_MHz,
                      couplings={n: dict(beta=c.beta, g_MHz=c.g_MHz,
                                         bus=bus_of.get((q, n.split("_", 1)[1])))
                                 for n, c in r.couplings.items()})

print("\n=== bus-mediated exchange J ===")
pairs = [("Q1", "Q2", "bus12"), ("Q2", "Q3", "bus23"), ("Q3", "Q4", "bus34")]
for a, b, bus in pairs:
    ga = next(c["g_MHz"] for c in results[a]["couplings"].values() if c["bus"] == bus)
    gb = next(c["g_MHz"] for c in results[b]["couplings"].values() if c["bus"] == bus)
    J = bus_coupling_J(ga, gb, results[a]["f01_GHz"], results[b]["f01_GHz"], bus_f[bus])
    results[f"J_{a}{b}_MHz"] = J
    print(f"{a}-{b} via {bus} ({bus_f[bus]:.2f} GHz): g = {ga:.1f}, {gb:.1f} MHz -> J/2pi = {J:.2f} MHz")

(ROOT / "benchmarks" / "results").mkdir(parents=True, exist_ok=True)
(ROOT / "benchmarks" / "results" / "four_qubit_couplings.json").write_text(json.dumps(results, indent=2))
