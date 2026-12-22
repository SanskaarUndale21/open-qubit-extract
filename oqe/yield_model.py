"""Design-for-yield: frequency-collision Monte Carlo for fixed-frequency transmons.

Junction resistance varies across a wafer (typically 2-5 % standard deviation).
Because f01 ~ sqrt(E_J) and E_J ~ 1/R_n, a few-percent spread moves each qubit
by tens of MHz. A chip is lost if any neighbouring pair lands in a frequency
collision, i.e. a condition under which two-qubit gates fail or leak.

This module:
  * samples fabricated frequencies from a junction-spread model,
  * checks collision rules for cross-resonance (CR) style architectures,
  * reports the chip yield and which rules cause the failures,
  * searches frequency allocations that maximise yield, and
  * models post-fabrication trimming (laser annealing can only *lower* f).

The rule *types* follow the collision classes used in IBM's laser-annealing
yield study (Hertzberg et al., npj Quantum Information 7, 129 (2021)). The
default window widths are typical values: set them to match your gate
calibration data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CollisionRules:
    """Collision windows in MHz. Edge (j -> k): j is the CR control, k the target.

    i ranges over the other neighbours of the control j (spectators).
    """

    degenerate: float = 17.0        # |f_j - f_k| < w
    half_anharm: float = 4.0        # |f_j - (f_k + a_k/2)| < w   (two-photon 0-2)
    anharm: float = 25.0            # |f_j - (f_k + a_k)| < w     (0-1 vs 1-2)
    require_straddling: bool = True # need f_j + a_j < f_k < f_j for strong CR
    spectator_degenerate: float = 17.0  # |f_i - f_k| < w
    spectator_anharm: float = 25.0      # |f_i - (f_k + a_i)| < w
    two_photon_spectator: float = 17.0  # |2 f_j + a_j - (f_k + f_i)| < w

    def names(self) -> list[str]:
        return ["degenerate", "half_anharm", "anharm", "straddling",
                "spectator_degenerate", "spectator_anharm", "two_photon_spectator"]


@dataclass
class ChipModel:
    """Coupling graph and design targets.

    Args:
        edges: undirected couplings (i, j).
        freqs_GHz: target f01 per qubit.
        anharm_MHz: anharmonicity per qubit (negative), or one value for all.
        directions: optional CR direction per edge as (control, target). By
            default the higher-frequency qubit is the control.
    """

    edges: list[tuple[int, int]]
    freqs_GHz: np.ndarray
    anharm_MHz: np.ndarray | float = -330.0
    directions: list[tuple[int, int]] | None = None

    def __post_init__(self) -> None:
        self.freqs_GHz = np.asarray(self.freqs_GHz, float)
        n = len(self.freqs_GHz)
        a = np.asarray(self.anharm_MHz, float)
        self.anharm_MHz = np.full(n, float(a)) if a.ndim == 0 else a
        if self.directions is None:
            self.directions = [(i, j) if self.freqs_GHz[i] >= self.freqs_GHz[j] else (j, i)
                               for i, j in self.edges]

    @property
    def n(self) -> int:
        return len(self.freqs_GHz)

    def neighbours(self, q: int) -> list[int]:
        return [b if a == q else a for a, b in self.edges if q in (a, b)]


@dataclass
class YieldResult:
    yield_fraction: float
    n_samples: int
    failures_by_rule: dict[str, float]
    collisions_per_chip: float
    fail_mask: np.ndarray = field(repr=False, default=None)

    def stderr(self) -> float:
        p = self.yield_fraction
        return float(np.sqrt(p * (1 - p) / self.n_samples))

    def summary(self) -> str:
        s = [f"yield = {100 * self.yield_fraction:.1f} % +- {100 * self.stderr():.1f} "
             f"({self.n_samples} chips), mean collisions/chip = {self.collisions_per_chip:.2f}"]
        for k, v in sorted(self.failures_by_rule.items(), key=lambda kv: -kv[1]):
            if v > 0:
                s.append(f"  {k:<22} affects {100 * v:5.1f} % of chips")
        return "\n".join(s)


def sample_frequencies(chip: ChipModel, sigma_R: float, n_samples: int,
                       rng: np.random.Generator | None = None,
                       z: np.ndarray | None = None) -> np.ndarray:
    """Fabricated f01 samples (GHz), shape (n_samples, n_qubits).

    Model: E_J ~ 1/R_n, R_n -> R_n (1 + sigma_R * z), and the transmon
    asymptotics f01 = sqrt(8 E_J E_C) - E_C with E_C ~ -alpha. Passing fixed
    standard normals `z` gives common random numbers for optimisation.
    """
    if z is None:
        rng = rng or np.random.default_rng()
        z = rng.standard_normal((n_samples, chip.n))
    ec = -chip.anharm_MHz / 1e3                    # GHz
    plasma = chip.freqs_GHz + ec                   # sqrt(8 EJ EC)
    scale = 1.0 / np.sqrt(np.clip(1.0 + sigma_R * z, 1e-3, None))
    return plasma * scale - ec


def collisions(chip: ChipModel, f: np.ndarray, rules: CollisionRules | None = None
               ) -> dict[str, np.ndarray]:
    """Boolean collision flags per rule, shape (n_samples,) each (any edge)."""
    rules = rules or CollisionRules()
    f = np.atleast_2d(f) * 1e3                     # MHz
    a = chip.anharm_MHz
    out = {k: np.zeros(f.shape[0], bool) for k in rules.names()}
    counts = np.zeros(f.shape[0])
    for j, k in chip.directions:
        fj, fk = f[:, j], f[:, k]
        flags = {
            "degenerate": np.abs(fj - fk) < rules.degenerate,
            "half_anharm": np.abs(fj - (fk + a[k] / 2)) < rules.half_anharm,
            "anharm": np.abs(fj - (fk + a[k])) < rules.anharm,
            "straddling": (~((fj + a[j] < fk) & (fk < fj)) if rules.require_straddling
                           else np.zeros_like(fj, bool)),
        }
        for i in chip.neighbours(j):
            if i == k:
                continue
            fi = f[:, i]
            flags.setdefault("spectator_degenerate", np.zeros_like(fj, bool))
            flags["spectator_degenerate"] = flags["spectator_degenerate"] | (np.abs(fi - fk) < rules.spectator_degenerate)
            flags.setdefault("spectator_anharm", np.zeros_like(fj, bool))
            flags["spectator_anharm"] = flags["spectator_anharm"] | (np.abs(fi - (fk + a[i])) < rules.spectator_anharm)
            flags.setdefault("two_photon_spectator", np.zeros_like(fj, bool))
            flags["two_photon_spectator"] = flags["two_photon_spectator"] | (
                np.abs(2 * fj + a[j] - (fk + fi)) < rules.two_photon_spectator)
        for name, fl in flags.items():
            out[name] |= fl
            counts += fl
    out["_count"] = counts
    return out


def simulate_yield(chip: ChipModel, sigma_R: float, n_samples: int = 20000,
                   rules: CollisionRules | None = None, seed: int | None = 0,
                   z: np.ndarray | None = None, trim: "TrimModel | None" = None) -> YieldResult:
    """Monte Carlo chip yield for a junction-resistance spread sigma_R (e.g. 0.02)."""
    rng = np.random.default_rng(seed)
    f = sample_frequencies(chip, sigma_R, n_samples, rng, z)
    if trim is not None:
        f = trim.apply(chip, f, rng)
    flags = collisions(chip, f, rules)
    count = flags.pop("_count")
    fail = np.zeros(f.shape[0], bool)
    for v in flags.values():
        fail |= v
    return YieldResult(yield_fraction=float(1 - fail.mean()), n_samples=f.shape[0],
                       failures_by_rule={k: float(v.mean()) for k, v in flags.items()},
                       collisions_per_chip=float(count.mean()), fail_mask=fail)


@dataclass
class TrimModel:
    """Post-fabrication frequency trimming (e.g. laser annealing).

    Annealing raises R_n, so it can only lower a qubit's frequency. Qubits
    measured above target are trimmed to target with residual error
    `precision_MHz` (1 sigma). Qubits below target cannot be fixed.
    """

    precision_MHz: float = 5.0

    def apply(self, chip: ChipModel, f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        f = f.copy()
        tgt = np.broadcast_to(chip.freqs_GHz, f.shape)
        above = f > tgt
        f[above] = tgt[above] + rng.normal(0, self.precision_MHz / 1e3, above.sum())
        return f


def optimize_frequencies(chip: ChipModel, sigma_R: float, band_GHz: tuple[float, float] = (4.7, 5.5),
                         step_MHz: float = 10.0, n_samples: int = 4000, passes: int = 4,
                         rules: CollisionRules | None = None, seed: int = 1,
                         fixed_directions: bool = False,
                         starts: list | None = None) -> tuple[ChipModel, list[float]]:
    """Coordinate-descent search for target frequencies that maximise yield.

    Uses common random numbers (the same junction samples for every candidate)
    so that yield differences reflect the allocation, not sampling noise. If
    `fixed_directions` is False, CR directions are re-derived from the
    candidate frequencies (the higher-frequency qubit is the control).

    Coordinate descent is local, so several starting allocations can be given
    in `starts` (default: the chip's own targets). The best result is returned,
    with the convergence trace of that start.
    """
    if starts is not None and len(starts) > 0:
        results = [optimize_frequencies(ChipModel(chip.edges, st, chip.anharm_MHz,
                                                  chip.directions if fixed_directions else None),
                                        sigma_R, band_GHz, step_MHz, n_samples, passes, rules,
                                        seed, fixed_directions, None) for st in starts]
        return max(results, key=lambda r: r[1][-1])
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_samples, chip.n))
    grid = np.arange(band_GHz[0], band_GHz[1] + 1e-9, step_MHz / 1e3)

    def make(freqs):
        return ChipModel(chip.edges, freqs, chip.anharm_MHz,
                         chip.directions if fixed_directions else None)

    def score(freqs):
        return simulate_yield(make(freqs), sigma_R, n_samples, rules, z=z).yield_fraction

    best = chip.freqs_GHz.copy()
    best_y = score(best)
    trace = [best_y]
    for _ in range(passes):
        improved = False
        for q in range(chip.n):
            cand = best.copy()
            ys = []
            for g in grid:
                cand[q] = g
                ys.append(score(cand))
            k = int(np.argmax(ys))
            if ys[k] > best_y + 1e-12:
                best[q], best_y, improved = grid[k], ys[k], True
            trace.append(best_y)
        if not improved:
            break
    return make(best), trace
