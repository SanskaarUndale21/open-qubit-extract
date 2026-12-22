"""3D tetrahedral meshing of a planar Layout with gmsh.

The model is two stacked boxes, substrate (z < 0) and vacuum (z > 0). The metal
nets are zero-thickness surfaces embedded at z = 0. The mesh is graded: it is
fine near metal edges, where the field is singular, and coarse far away.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import gmsh

from .layout import Layout, as_polygons

# Physical group ids written into the .msh (ElmerGrid keeps them as body/BC ids)
VACUUM_BODY = 1
SUBSTRATE_BODY = 2
OUTER_BC = 1           # outer faces of the simulation box
NET_BC_OFFSET = 10     # net i (0-based, in Layout.nets order) -> BC 10 + i


@dataclass
class MeshOptions:
    """Mesh grading parameters (µm)."""

    min_size: float = 4.0        # element size on metal edges (h)
    max_size: float = 160.0      # element size far from metal
    edge_dist_min: float = 4.0   # keep min_size up to this distance from an edge
    edge_dist_max: float = 150.0 # grow to max_size over this distance
    metal_size: float = 40.0     # cap on surface element size (metal and gaps)
    corner_factor: float = 1.0   # <1 adds refinement at metal corners (x min_size),
                                 # where the field singularity is strongest
    order: int = 2               # 2 = quadratic tetrahedra (much more accurate)
    volume_sizing: str = "surface"  # "surface": grade 3D from the 2D mesh (fast)
                                    # "field": evaluate the size field in 3D
    verbose: bool = False

    def scaled(self, factor: float) -> "MeshOptions":
        """Uniformly refine (factor < 1) or coarsen (factor > 1) every element size.

        Uniform scaling is what makes Richardson extrapolation valid: the
        discretisation error then behaves as a * h^p with h = `min_size`.
        """
        return MeshOptions(self.min_size * factor, self.max_size * factor,
                           self.edge_dist_min * factor, self.edge_dist_max,
                           self.metal_size * factor, self.corner_factor, self.order,
                           self.volume_sizing, self.verbose)


@dataclass
class MeshResult:
    path: Path
    net_bc: dict[str, int]
    n_nodes: int
    n_tets: int


def _add_polygon(occ, poly) -> list[int]:
    """Add a (possibly holed) shapely polygon at z=0 as OCC plane surface(s).

    Holes are removed with a boolean cut rather than as inner curve loops:
    OCC's treatment of inner loops depends on their orientation, and a wrongly
    oriented hole is silently *added* instead of cut.
    """
    def surface(coords):
        pts = [occ.addPoint(x, y, 0.0) for x, y in list(coords)[:-1]]
        lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        return occ.addPlaneSurface([occ.addCurveLoop(lines)])

    poly = poly.simplify(1e-3, preserve_topology=True)
    outer = surface(poly.exterior.coords)
    if not poly.interiors:
        return [outer]
    holes = [(2, surface(h.coords)) for h in poly.interiors]
    out, _ = occ.cut([(2, outer)], holes)
    return [t for d, t in out if d == 2]


def build_mesh(layout: Layout, out_dir: str | Path, opts: MeshOptions | None = None) -> MeshResult:
    """Mesh `layout` and write `out_dir/model.msh` (gmsh format 2.2 for ElmerGrid)."""
    opts = opts or MeshOptions()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = layout.window
    hs, hv = layout.substrate_thickness, layout.vacuum_height

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if opts.verbose else 0)
        gmsh.model.add("oqe")
        occ = gmsh.model.occ

        sub = occ.addBox(x0, y0, -hs, x1 - x0, y1 - y0, hs)
        vac = occ.addBox(x0, y0, 0.0, x1 - x0, y1 - y0, hv)

        net_names = list(layout.nets)
        inputs, owner = [], []
        for name in net_names:
            for poly in as_polygons(layout.nets[name]):
                for tag in _add_polygon(occ, poly):
                    inputs.append((2, tag))
                    owner.append(name)

        out, out_map = occ.fragment([(3, sub), (3, vac)], inputs)
        occ.synchronize()

        # Volumes: fragment keeps one volume per input box
        sub_vols = [t for d, t in out_map[0] if d == 3]
        vac_vols = [t for d, t in out_map[1] if d == 3]
        gmsh.model.addPhysicalGroup(3, vac_vols, VACUUM_BODY, "vacuum")
        gmsh.model.addPhysicalGroup(3, sub_vols, SUBSTRATE_BODY, "substrate")

        # Metal surfaces per net
        net_surfs: dict[str, set[int]] = {n: set() for n in net_names}
        for k, name in enumerate(owner):
            for d, t in out_map[2 + k]:
                if d == 2:
                    net_surfs[name].add(t)
        for name in net_names:
            area = sum(occ.getMass(2, t) for t in net_surfs[name])
            want = layout.nets[name].area
            if abs(area - want) > 1e-3 * max(want, 1.0):
                raise RuntimeError(f"net {name!r}: meshed area {area:.6g} µm² != layout area "
                                   f"{want:.6g} µm² (geometry was not imported correctly)")
        net_bc = {}
        for i, name in enumerate(net_names):
            if not net_surfs[name]:
                raise RuntimeError(f"net {name!r} produced no surfaces after fragmenting")
            tag = NET_BC_OFFSET + i
            gmsh.model.addPhysicalGroup(2, sorted(net_surfs[name]), tag, name)
            net_bc[name] = tag

        # Outer box faces
        metal = set().union(*net_surfs.values())
        outer = []
        for d, t in gmsh.model.getEntities(2):
            if t in metal:
                continue
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(d, t)
            on_box = (abs(xmin - xmax) < 1e-6 and (abs(xmin - x0) < 1e-6 or abs(xmin - x1) < 1e-6)) \
                or (abs(ymin - ymax) < 1e-6 and (abs(ymin - y0) < 1e-6 or abs(ymin - y1) < 1e-6)) \
                or (abs(zmin - zmax) < 1e-6 and (abs(zmin + hs) < 1e-6 or abs(zmin - hv) < 1e-6))
            if on_box:
                outer.append(t)
        gmsh.model.addPhysicalGroup(2, outer, OUTER_BC, "outer")

        # Graded size field around metal edges
        # Refine only at real metal edges: skip curves lying on the window
        # boundary (where the ground plane is merely cut off by the box).
        def on_window(c):
            bx0, by0, _, bx1, by1, _ = gmsh.model.getBoundingBox(1, c)
            tol = 1e-6
            return ((abs(bx0 - bx1) < tol and (abs(bx0 - x0) < tol or abs(bx0 - x1) < tol)) or
                    (abs(by0 - by1) < tol and (abs(by0 - y0) < tol or abs(by0 - y1) < tol)))
        edge_curves = sorted({abs(c) for s in metal
                              for _, c in gmsh.model.getBoundary([(2, s)], oriented=False)
                              if not on_window(abs(c))})
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", edge_curves)
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 100)
        f_thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", opts.min_size)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", opts.max_size)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMin", opts.edge_dist_min)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMax", opts.edge_dist_max)
        # Cap element size on the chip surface (z = 0), growing linearly with
        # height/depth so the volume coarsens smoothly towards the box faces.
        f_cap = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(f_cap, "F", f"{opts.metal_size} + 0.5*Fabs(z)")
        fields = [f_thr, f_cap]
        # Corner refinement: vertices of metal outlines, excluding the window
        corner_pts = []
        for d, t in gmsh.model.getBoundary([(2, s_) for s_ in metal], combined=False,
                                           oriented=False, recursive=True):
            if d != 0:
                continue
            px, py, _ = gmsh.model.getValue(0, t, [])
            tol = 1e-6
            if min(abs(px - x0), abs(px - x1), abs(py - y0), abs(py - y1)) > tol:
                corner_pts.append(t)
        corner_pts = sorted(set(corner_pts))
        if corner_pts and opts.corner_factor < 1:
            f_cd = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_cd, "PointsList", corner_pts)
            f_ct = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_ct, "InField", f_cd)
            gmsh.model.mesh.field.setNumber(f_ct, "SizeMin", opts.min_size * opts.corner_factor)
            gmsh.model.mesh.field.setNumber(f_ct, "SizeMax", opts.max_size)
            gmsh.model.mesh.field.setNumber(f_ct, "DistMin", opts.min_size * 0.5)
            gmsh.model.mesh.field.setNumber(f_ct, "DistMax", opts.min_size * 8)
            fields += [f_ct]
        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_min)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Algorithm3D", 10)  # HXT, parallel

        gmsh.option.setNumber("General.NumThreads", os.cpu_count() or 1)
        if opts.volume_sizing == "surface":
            # 2D with the size field, then grade the volume from the surface
            # mesh: avoids evaluating the distance field at every 3D point.
            gmsh.model.mesh.generate(2)
            for f in gmsh.model.mesh.field.list():
                gmsh.model.mesh.field.remove(f)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
            gmsh.option.setNumber("Mesh.MeshSizeMax", opts.max_size)
        gmsh.model.mesh.generate(3)
        if opts.order > 1:
            gmsh.model.mesh.setOrder(opts.order)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        path = out_dir / "model.msh"
        gmsh.write(str(path))

        n_nodes = len(gmsh.model.mesh.getNodes()[0])
        types, tags, _ = gmsh.model.mesh.getElements(3)
        n_tets = sum(len(t) for t in tags)
    finally:
        gmsh.finalize()
    return MeshResult(path=path, net_bc=net_bc, n_nodes=n_nodes, n_tets=n_tets)
