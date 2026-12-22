"""Planar layout description: named conductor nets on a dielectric substrate.

All lengths are in micrometres.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Tuple

from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

Geometry = Polygon | MultiPolygon


def as_polygons(geom: Geometry) -> list[Polygon]:
    """Return the polygons of a Polygon or MultiPolygon (empty parts dropped)."""
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [g for g in geom.geoms if not g.is_empty]


@dataclass
class Layout:
    """Zero-thickness metal on the top face of a substrate.

    Attributes:
        nets: conductor name -> metal geometry (µm). Each net is one conductor;
            its parts may be disconnected (e.g. a split ground plane).
        ground: name of the net held at 0 V. Every other net becomes a
            "capacitance body" in the extraction.
        window: (xmin, ymin, xmax, ymax) of the simulated region (µm).
        substrate_thickness: µm.
        vacuum_height: height of the air/vacuum box above the chip (µm).
        eps_r: relative permittivity of the substrate (silicon: 11.45 at mK).
    """

    nets: Dict[str, Geometry]
    window: Tuple[float, float, float, float]
    ground: str = "ground"
    substrate_thickness: float = 500.0
    vacuum_height: float = 1000.0
    eps_r: float = 11.45
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ground not in self.nets:
            raise ValueError(f"ground net {self.ground!r} not in nets {list(self.nets)}")
        import warnings
        with warnings.catch_warnings():
            # GEOS warns on degenerate touching intersections; harmless here
            warnings.simplefilter("ignore", RuntimeWarning)
            self._validate()

    def _validate(self) -> None:
        win = box(*self.window)
        clipped = {}
        for name, g in self.nets.items():
            g = g.buffer(0).intersection(win)
            if g.is_empty:
                raise ValueError(f"net {name!r} is empty inside the simulation window")
            clipped[name] = g
        self.nets = clipped
        names = list(self.nets)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                inter = self.nets[a].intersection(self.nets[b])
                if inter.area > 1e-6:
                    raise ValueError(f"nets {a!r} and {b!r} overlap (area {inter.area:.3g} µm²): "
                                     "they would be shorted")

    @property
    def signal_nets(self) -> list[str]:
        return [n for n in self.nets if n != self.ground]

    def metal(self) -> Geometry:
        return unary_union(list(self.nets.values()))

    @classmethod
    def from_metal(cls, metal: Geometry, window, names: Iterable[tuple[str, Polygon]] = (),
                   ground_hint: str | None = None, **kw) -> "Layout":
        """Split merged metal into nets by connectivity.

        Every connected piece of `metal` becomes a net. A piece is named after
        the first labelled polygon in `names` that it intersects; the largest
        piece, or the one matching `ground_hint`, is the ground.
        """
        import warnings
        with warnings.catch_warnings():
            # GEOS warns on degenerate touching intersections; they are harmless here
            warnings.simplefilter("ignore", RuntimeWarning)
            return cls._from_metal(metal, window, list(names), ground_hint, **kw)

    @classmethod
    def _from_metal(cls, metal, window, labels, ground_hint, **kw) -> "Layout":
        pieces = sorted(as_polygons(unary_union(metal).buffer(0)), key=lambda p: -p.area)
        nets: Dict[str, Geometry] = {}
        ground_name = None
        for k, piece in enumerate(pieces):
            name = None
            for lbl, poly in labels:
                if piece.intersects(poly) and piece.intersection(poly).area > 1e-6:
                    name = lbl
                    break
            if name is None:
                name = f"net{k}"
            if ground_name is None and (k == 0 if ground_hint is None else name == ground_hint):
                ground_name = name
            base, j = name, 2
            while name in nets:
                name = f"{base}_{j}"
                j += 1
            nets[name] = piece
        if ground_name is None:
            ground_name = next(iter(nets))
        return cls(nets=nets, window=window, ground=ground_name, **kw)
