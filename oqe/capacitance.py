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


@dataclass
class ConvergedCapacitance:
    """Richardson-extrapolated capacitance with an error estimate."""

    extrapolated: CapacitanceMatrix
    levels: list[CapacitanceMatrix]
    h: list[float]
    order_p: np.ndarray      # observed convergence order per matrix entry
    error_est: np.ndarray    # |finest - extrapolated| per entry (F)

    def relative_error(self) -> np.ndarray:
        return np.abs(self.error_est) / np.maximum(np.abs(self.extrapolated.matrix), 1e-30)

    def extrapolate(self, quantity) -> "ScalarEstimate":
        """Richardson-extrapolate a derived scalar, e.g. E_C or a coupling.

        `quantity` maps a CapacitanceMatrix to a float. Extrapolating the
        derived value directly is more reliable than deriving it from the
        entrywise-extrapolated matrix, because matrix entries converge at
        different rates.
        """
        vals = [float(quantity(lv)) for lv in self.levels]
        return richardson_scalar(self.h, vals)


@dataclass
class ScalarEstimate:
    value: float          # best estimate (extrapolated, or finest if unreliable)
    finest: float         # value on the finest mesh
    error: float          # estimated discretisation error of `value` (absolute)
    order_p: float        # observed convergence order (nan if not fitted)
    levels: list[float]
    extrapolated: bool

    def __str__(self) -> str:
        tag = f"p={self.order_p:.2f}" if self.extrapolated else "not extrapolated"
        return f"{self.value:.6g} +- {self.error:.2g} ({tag}; finest {self.finest:.6g})"


def richardson_scalar(h: list[float], vals: list[float], p_range=(0.3, 4.0)) -> ScalarEstimate:
    """Three-level Richardson extrapolation of a scalar with a sanity check.

    If the sequence is not monotone, or the fitted order falls outside
    `p_range`, the data are not in the asymptotic regime. The finest value is
    then returned, with an error equal to twice the last change.
    """
    c0, p = richardson(h, [np.array([[v]]) for v in vals])
    p = float(p[0, 0])
    last = abs(vals[-1] - vals[-2])
    if np.isnan(p) or not (p_range[0] <= p <= p_range[1]):
        return ScalarEstimate(vals[-1], vals[-1], 2 * last, float("nan"), list(vals), False)
    v = float(c0[0, 0])
    # error estimate: the extrapolation distance (conservative)
    return ScalarEstimate(v, vals[-1], max(abs(v - vals[-1]), 1e-30), p, list(vals), True)


def richardson(h: list[float], values: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Fit C(h) = C0 + a h^p through three mesh levels, entrywise.

    Returns (C0, p). Falls back to the finest value where the sequence is not
    monotone (the fit would be meaningless there).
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
            p = brentq(f, 0.2, 6.0)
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
    """Extract on three successively finer meshes and Richardson-extrapolate.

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
    nets = levels[-1].nets
    c0, p = richardson(hs, [lv.matrix for lv in levels])
    info = {"levels": [lv.info for lv in levels], "h_um": hs}
    ext = CapacitanceMatrix(nets=nets, matrix=c0, info=info)
    return ConvergedCapacitance(ext, levels, hs, p, levels[-1].matrix - c0)
