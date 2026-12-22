"""High-level capacitance extraction: Layout -> Maxwell capacitance matrix."""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .elmer import solve_capacitance
from .layout import Layout
from .mesh import MeshOptions, build_mesh


@dataclass
class CapacitanceMatrix:
    """Maxwell capacitance matrix of the signal nets, ground held at 0 V.

    `matrix[i, i]` is the total capacitance of net i (to ground and everything
    else); `-matrix[i, j]` is the mutual capacitance between nets i and j.
    Units: farads.
    """

    nets: list[str]
    matrix: np.ndarray
    info: dict = field(default_factory=dict)

    def index(self, net: str) -> int:
        return self.nets.index(net)

    def mutual(self, a: str, b: str) -> float:
        """Mutual (coupling) capacitance between two nets, positive, in F."""
        return -float(self.matrix[self.index(a), self.index(b)])

    def to_ground(self, a: str) -> float:
        """Capacitance from net `a` straight to ground, in F."""
        i = self.index(a)
        return float(self.matrix[i].sum())

    def total(self, a: str) -> float:
        i = self.index(a)
        return float(self.matrix[i, i])

    def table(self, unit: float = 1e-15) -> str:
        """Pretty-print the matrix in fF."""
        w = max(len(n) for n in self.nets) + 2
        head = " " * w + "".join(f"{n:>{w}}" for n in self.nets)
        rows = [head]
        for i, a in enumerate(self.nets):
            rows.append(f"{a:<{w}}" + "".join(f"{self.matrix[i, j] / unit:>{w}.3f}"
                                              for j in range(len(self.nets))))
        return "\n".join(rows)

    def to_dict(self) -> dict:
        return {"nets": self.nets, "matrix_F": self.matrix.tolist(), "info": self.info}


def extract_capacitance(layout: Layout, mesh_options: MeshOptions | None = None,
                        work_dir: str | Path | None = None,
                        verbose: bool = False, n_procs: int | None = None) -> CapacitanceMatrix:
    """Mesh the layout, solve electrostatics with Elmer, return the matrix.

    If `work_dir` is None a temporary directory is used and removed afterwards.
    """
    tmp = None
    if work_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="oqe_")
        work_dir = tmp.name
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        t0 = time.perf_counter()
        mesh = build_mesh(layout, work_dir, mesh_options)
        t1 = time.perf_counter()
        order, m, checks = solve_capacitance(layout, mesh, work_dir, verbose, n_procs)
        t2 = time.perf_counter()
        return CapacitanceMatrix(nets=order, matrix=m, info={
            "n_nodes": mesh.n_nodes, "n_tets": mesh.n_tets, "h_um": (mesh_options or MeshOptions()).min_size,
            "mesh_s": round(t1 - t0, 2), "solve_s": round(t2 - t1, 2), **checks})
    finally:
        if tmp is not None:
            tmp.cleanup()


# Theoretical convergence order of FEM capacitance for thin-film conductors:
# the potential behaves as r^(1/2) at an edge, so the energy error is O(h).
P_THEORY = 1.0
P_BAND = (0.75, 1.5)     # plausible orders (corners lower, smooth parts higher)


@dataclass
class ConvergedCapacitance:
    """Richardson-extrapolated capacitance with an error estimate.

    The extrapolation uses the theoretical order p = 1 on the two finest
    levels. That is robust, because fitting p through three nearly equal levels
    amplifies small mesh-to-mesh noise. The coarsest level gives the observed
    order (`order_p`) as a diagnostic. `error_est` is the change in the
    extrapolated value when p is varied over P_BAND.
    """

    extrapolated: CapacitanceMatrix
    levels: list[CapacitanceMatrix]
    h: list[float]
    order_p: np.ndarray      # observed convergence order per entry (diagnostic)
    error_est: np.ndarray    # order-uncertainty error bar per entry (F)

    def relative_error(self) -> np.ndarray:
        return np.abs(self.error_est) / np.maximum(np.abs(self.extrapolated.matrix), 1e-30)

    def extrapolate(self, quantity) -> "ScalarEstimate":
        """Richardson-extrapolate a derived scalar, e.g. E_C or a coupling.

        `quantity` maps a CapacitanceMatrix to a float. It is evaluated on each
        mesh level and the resulting sequence is extrapolated.
        """
        vals = [float(quantity(lv)) for lv in self.levels]
        return richardson_scalar(self.h, vals)


@dataclass
class ScalarEstimate:
    value: float          # extrapolated value (theoretical order p = 1)
    finest: float         # value on the finest mesh
    error: float          # uncertainty from the unknown convergence order (absolute)
    order_p: float        # observed order from three levels (diagnostic; nan if not monotone)
    levels: list[float]

    def __str__(self) -> str:
        p = "n/a" if np.isnan(self.order_p) else f"{self.order_p:.2f}"
        return f"{self.value:.6g} +- {self.error:.2g} (finest {self.finest:.6g}, observed p = {p})"


def extrapolate_fixed_order(h: list[float], values: list, p: float = P_THEORY):
    """Two-level Richardson with a known order: Q0 = Q3 - (Q2 - Q3) / (r^p - 1).

    It is linear in the inputs, so applied to matrices it keeps symmetry and
    linear sum rules exactly.
    """
    h2, h3 = h[-2], h[-1]
    q2, q3 = (np.asarray(v, float) for v in values[-2:])
    r = h2 / h3
    return q3 - (q2 - q3) / (r ** p - 1.0)


def richardson_scalar(h: list[float], vals: list[float]) -> ScalarEstimate:
    """Extrapolate a scalar with p = 1 and an order-uncertainty error bar."""
    v = float(extrapolate_fixed_order(h, vals, P_THEORY))
    band = [float(extrapolate_fixed_order(h, vals, p)) for p in P_BAND]
    err = max(abs(b - v) for b in band)
    _, p_obs = richardson(h, [np.array([[x]]) for x in vals])
    return ScalarEstimate(v, vals[-1], err, float(p_obs[0, 0]), list(vals))


def richardson(h: list[float], values: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Fit C(h) = C0 + a h^p through three mesh levels, entrywise.

    Returns (C0, p). Where the sequence is not monotone the fit is meaningless,
    so it falls back to the finest value, with p = nan.
    """
    h1, h2, h3 = h
    v1, v2, v3 = (np.asarray(v, float) for v in values)
    c0 = v3.copy()
    p_out = np.full(v3.shape, np.nan)
    it = np.nditer(v3, flags=["multi_index"])
    from scipy.optimize import brentq
    for _ in it:
        i = it.multi_index
        a, b, c = v1[i], v2[i], v3[i]
        d12, d23 = a - b, b - c
        if d12 == 0 or d23 == 0 or np.sign(d12) != np.sign(d23):
            continue
        # (h1^p - h2^p) / (h2^p - h3^p) = d12 / d23  ->  solve for p
        f = lambda p: (h1**p - h2**p) / (h2**p - h3**p) - d12 / d23
        try:
            p = brentq(f, 0.05, 8.0)
        except ValueError:
            continue
        amp = d23 / (h2**p - h3**p)
        c0[i] = c - amp * h3**p
        p_out[i] = p
    return c0, p_out


def extract_converged(layout: Layout, mesh_options: MeshOptions | None = None,
                      factors: tuple[float, float, float] = (2.0, 1.414, 1.0),
                      work_dir: str | Path | None = None,
                      verbose: bool = False, n_procs: int | None = None) -> ConvergedCapacitance:
    """Extract on three uniformly refined meshes and Richardson-extrapolate.

    `factors` scale `mesh_options` (coarse to fine). The finest level is
    `mesh_options` itself.
    """
    base = mesh_options or MeshOptions()
    levels, hs = [], []
    for k, f in enumerate(factors):
        opts = base.scaled(f)
        wd = None if work_dir is None else Path(work_dir) / f"level{k}"
        levels.append(extract_capacitance(layout, opts, wd, verbose, n_procs))
        hs.append(opts.min_size)
    mats = [lv.matrix for lv in levels]
    c0 = extrapolate_fixed_order(hs, mats, P_THEORY)
    err = np.max([np.abs(extrapolate_fixed_order(hs, mats, p) - c0) for p in P_BAND], axis=0)
    _, p_obs = richardson(hs, mats)
    info = {"levels": [lv.info for lv in levels], "h_um": hs, "p_assumed": P_THEORY}
    ext = CapacitanceMatrix(nets=levels[-1].nets, matrix=c0, info=info)
    return ConvergedCapacitance(ext, levels, hs, p_obs, err)
