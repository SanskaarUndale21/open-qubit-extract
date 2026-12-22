"""Extract a Qiskit Metal transmon with open-source tools, start to finish.

    QT_QPA_PLATFORM=offscreen python examples/01_extract_transmon.py
"""
from qiskit_metal import designs
from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket

from oqe.capacitance import extract_capacitance
from oqe.lom import analyze_transmon, lj_from_ej, ej_for_f01
from oqe.mesh import MeshOptions
from oqe.metal import layout_from_metal

# 1. Any Qiskit Metal design
design = designs.DesignPlanar()
TransmonPocket(design, "Q1", options=dict(connection_pads=dict(a=dict(loc_W=+1, loc_H=+1))))
design.rebuild()

# 2. Convert: nets are found automatically by connectivity
layout = layout_from_metal(design, ["Q1"], margin_um=300)
print("conductors:", layout.signal_nets, "+ ground")

# 3. Field solve (gmsh + Elmer)
cap = extract_capacitance(layout, MeshOptions(min_size=4))
print("\nMaxwell capacitance matrix (fF):")
print(cap.table())
print(f"\n{cap.info['n_tets']} tetrahedra, {cap.info['mesh_s'] + cap.info['solve_s']:.0f} s")

# 4. Hamiltonian parameters
q = analyze_transmon(cap, ("Q1_pad_top", "Q1_pad_bot"), ["Q1_a"], lj_nH=10)
print("\n" + q.summary())

# 5. What junction do I need for a 5.0 GHz qubit?
ej = ej_for_f01(5.0, q.ec_GHz)
print(f"\nFor f01 = 5.000 GHz: E_J/h = {ej:.3f} GHz  ->  L_J = {lj_from_ej(ej):.2f} nH")
