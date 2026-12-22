"""Adapter: Qiskit Metal design -> oqe Layout.

Qiskit Metal stores geometry as rows of "poly" and "path" tables. Each row has
a `subtract` flag: subtract rows are etched out of the ground plane, and the
other rows are metal placed inside those etched regions. The adapter rebuilds
the metal exactly as Metal's GDS renderer would:

    metal = (window - union(subtract shapes)) | union(metal shapes)

It then splits that metal into nets by connectivity, so a coupling pad together
with the CPW trace attached to it is a single conductor. Josephson junction
rows are skipped: the junction is an inductor, not a capacitor plate, and
drawing it as metal would short the two pads.

Qiskit Metal is only imported inside the function, so `oqe` works without it.
"""
from __future__ import annotations

from shapely import affinity
from shapely.geometry import box
from shapely.ops import unary_union

from .layout import Layout


def _row_geometry(row, table: str, scale: float):
    g = row["geometry"]
    if table == "path":
        g = g.buffer(float(row["width"]) / 2, cap_style=2, join_style=2)
    return affinity.scale(g, scale, scale, origin=(0, 0))


def _label(comp: str, name: str, comp_kind: str) -> str:
    if comp_kind == "route":
        return comp
    for suffix in ("_connector_pad", "_wire"):
        if name.endswith(suffix):
            return f"{comp}_{name[: -len(suffix)]}"
    return f"{comp}_{name}"


def _open_pin_etches(design, scale: float, open_gap_um: float | None):
    """Etch an open-circuit gap past every unconnected pin.

    A pin that no route attaches to would otherwise run straight into the
    ground plane and be shorted to it. Real designs end such a pin with an
    open termination. This adds the same gap: a rectangle `gap` long and
    `width + 2 gap` wide beyond the pin.
    """
    from shapely.geometry import Polygon
    etches = []
    for comp in design.components.values():
        for pin in comp.pins.values():
            if pin.get("net_id", 0):
                continue
            mx, my = (float(v) * scale for v in pin["middle"])
            nx, ny = (float(v) for v in pin["normal"])
            w, g = float(pin["width"]) * scale, float(pin["gap"]) * scale
            L = open_gap_um if open_gap_um is not None else g
            half = w / 2 + g
            tx, ty = -ny, nx
            etches.append(Polygon([(mx + tx * half, my + ty * half),
                                   (mx + tx * half + nx * L, my + ty * half + ny * L),
                                   (mx - tx * half + nx * L, my - ty * half + ny * L),
                                   (mx - tx * half, my - ty * half)]))
    return etches


def layout_from_metal(design, components: list[str] | None = None, margin_um: float = 250.0,
                      window_um: tuple[float, float, float, float] | None = None,
                      open_pins: bool = True, open_gap_um: float | None = None,
                      **layout_kw) -> Layout:
    """Build a Layout for (part of) a Qiskit Metal design.

    Args:
        design: a rebuilt qiskit_metal design.
        components: component names that define the simulation window (default
            all). Geometry of *every* component inside the window is included,
            so neighbouring routes are captured where they enter the window.
        margin_um: margin added around those components' bounding box.
        window_um: explicit window (xmin, ymin, xmax, ymax) in µm; overrides
            components/margin.
        open_pins: terminate unconnected pins with an open-circuit gap, so a
            coupling pad is its own conductor instead of shorted to ground.
        open_gap_um: length of that gap (default: the pin's CPW gap).
        layout_kw: forwarded to Layout (substrate_thickness, eps_r, ...).
    """
    units = design.get_units()
    scale = {"mm": 1000.0, "um": 1.0, "m": 1e6}[units]
    id2name = {c.id: name for name, c in design.components.items()}
    kind = {}
    for name, c in design.components.items():
        mod = type(c).__module__
        kind[name] = "route" if ".tlines." in mod else "other"

    rows = []  # (component, name, subtract, geometry_um)
    for table in ("poly", "path"):
        df = design.qgeometry.tables[table]
        for _, row in df.iterrows():
            if bool(row.get("helper", False)):
                continue
            comp = id2name.get(row["component"], str(row["component"]))
            rows.append((comp, row["name"], bool(row["subtract"]), _row_geometry(row, table, scale)))
    if not rows:
        raise ValueError("design has no geometry; call design.rebuild() first")

    if window_um is None:
        sel = [g for c, _, _, g in rows if components is None or c in components]
        if not sel:
            raise ValueError(f"no geometry found for components {components}")
        x0, y0, x1, y1 = unary_union(sel).bounds
        window_um = (x0 - margin_um, y0 - margin_um, x1 + margin_um, y1 + margin_um)
    chip = design.chips.main.size
    cx, cy = float(design.parse_value(chip["center_x"])) * scale, float(design.parse_value(chip["center_y"])) * scale
    sx, sy = float(design.parse_value(chip["size_x"])) * scale, float(design.parse_value(chip["size_y"])) * scale
    chip_box = box(cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2)
    win = box(*window_um).intersection(chip_box)
    window_um = win.bounds

    etch_shapes = [g for _, _, sub, g in rows if sub]
    if open_pins:
        etch_shapes += _open_pin_etches(design, scale, open_gap_um)
    etch = unary_union(etch_shapes).intersection(win)
    ground = win.difference(etch)
    metal_rows = [(c, n, g.intersection(win)) for c, n, sub, g in rows if not sub]
    metal = unary_union([ground] + [g for _, _, g in metal_rows if not g.is_empty])

    # labels: ground first, then non-route components (pads), then routes
    labels = [("ground", ground)]
    labels += [(_label(c, n, kind.get(c, "other")), g) for c, n, g in metal_rows
               if kind.get(c) != "route" and not g.is_empty]
    labels += [(_label(c, n, "route"), g) for c, n, g in metal_rows
               if kind.get(c) == "route" and not g.is_empty]
    layout = Layout.from_metal(metal, window_um, names=labels, ground_hint="ground", **layout_kw)
    layout.meta["source"] = "qiskit_metal"
    layout.meta["components"] = components
    return layout
