"""Picture of the graded mesh at the chip surface (z = 0) for the default
TransmonPocket. Conductors are coloured by net, and the exposed substrate
(gaps) is white.

    QT_QPA_PLATFORM=offscreen python examples/plot_mesh.py
"""
import tempfile
from pathlib import Path

import gmsh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from qiskit_metal import designs
from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket

from oqe.mesh import MeshOptions, build_mesh
from oqe.metal import layout_from_metal

ROOT = Path(__file__).resolve().parent.parent
design = designs.DesignPlanar()
TransmonPocket(design, "Q1", options=dict(connection_pads=dict(a=dict(loc_W=+1, loc_H=+1))))
design.rebuild()
layout = layout_from_metal(design, ["Q1"], margin_um=300)

with tempfile.TemporaryDirectory() as tmp:
    res = build_mesh(layout, tmp, MeshOptions(min_size=4, order=1))
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(str(res.path))
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = coords.reshape(-1, 3)
    pos = {int(t): i for i, t in enumerate(node_tags)}
    colors = {"ground": "#c9b26b", "Q1_pad_top": "#2a6fdb", "Q1_pad_bot": "#e0413a", "Q1_a": "#2e9e5b"}
    tri_sets = {}
    for dim, tag in gmsh.model.getPhysicalGroups(2):
        name = gmsh.model.getPhysicalName(dim, tag)
        if name == "outer":
            continue
        for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
            _, _, enodes = gmsh.model.mesh.getElements(2, ent)
            tri_sets.setdefault(name, []).append(np.array(enodes[0], int).reshape(-1, 3))
    gmsh.finalize()

fig, ax = plt.subplots(figsize=(9, 8.2))
for name, blocks in tri_sets.items():
    tris = np.vstack(blocks)
    polys = [[xyz[pos[n], :2] for n in t] for t in tris]
    ax.add_collection(PolyCollection(polys, facecolor=colors.get(name, "#999999"), edgecolor="k",
                                     linewidth=0.15, alpha=0.85, label=f"{name} ({len(tris)} triangles)"))
x0, y0, x1, y1 = layout.window
ax.set_xlim(x0, x1)
ax.set_ylim(y0, y1)
ax.set_aspect("equal")
ax.set_xlabel("x (µm)")
ax.set_ylabel("y (µm)")
ax.set_title(f"Surface mesh at z = 0 (white = exposed substrate): refined at metal edges\n"
             f"{res.n_tets} tetrahedra in 3D (substrate + vacuum)")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "images" / "mesh.png", dpi=150)

ax.set_xlim(130, 480)
ax.set_ylim(-60, 290)
ax.set_title("Close-up: pad corner, coupling pad and its open-terminated pin\n"
             "(white = exposed substrate; elements shrink towards every metal edge)")
fig.savefig(ROOT / "images" / "mesh_closeup.png", dpi=150)
print("saved images/mesh.png and images/mesh_closeup.png")
