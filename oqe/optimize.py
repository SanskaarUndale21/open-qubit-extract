"""Tune one geometry parameter until an extracted quantity hits a target.

Every evaluation is a full field solve, so the search is designed to need few
of them: it brackets the root, then runs Illinois regula falsi, which converges
superlinearly on the smooth, monotone curves typical of capacitance versus
geometry. Each result is cached, so repeated parameter values are free.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class TuneResult:
    x: float
    value: float
    target: float
    converged: bool
    history: list[tuple[float, float]] = field(default_factory=list)

    @property
    def n_evals(self) -> int:
        return len(self.history)

    def summary(self, x_name: str = "x", unit: str = "") -> str:
        lines = [f"{'eval':>4}  {x_name:>12}  {'value':>12}"]
        for k, (x, v) in enumerate(self.history, 1):
            lines.append(f"{k:>4}  {x:>12.4f}  {v:>12.5g}")
        lines.append(f"-> {x_name} = {self.x:.4f}{unit}  value = {self.value:.5g}  "
                     f"(target {self.target:.5g}, {'converged' if self.converged else 'NOT converged'})")
        return "\n".join(lines)


def tune(evaluate: Callable[[float], float], target: float, x0: float, x1: float,
         rtol: float = 2e-3, max_evals: int = 10,
         bounds: tuple[float, float] | None = None,
         callback: Callable[[float, float], None] | None = None) -> TuneResult:
    """Find x with evaluate(x) == target.

    Args:
        evaluate: expensive function of the geometry parameter.
        target: desired value.
        x0, x1: two starting guesses (need not bracket the root).
        rtol: stop when |value - target| <= rtol * |target|.
        max_evals: budget of field solves.
        bounds: hard limits for x (geometry must stay drawable).
        callback: called after each evaluation with (x, value).
    """
    cache: dict[float, float] = {}
    history: list[tuple[float, float]] = []
    lo_b, hi_b = bounds if bounds else (-float("inf"), float("inf"))

    def f(x: float) -> float:
        x = min(max(x, lo_b), hi_b)
        key = round(x, 9)
        if key not in cache:
            cache[key] = evaluate(x)
            history.append((x, cache[key]))
            if callback:
                callback(x, cache[key])
        return cache[key] - target

    def done(r: float) -> bool:
        return abs(r) <= rtol * abs(target)

    a, b = x0, x1
    fa, fb = f(a), f(b)
    if done(fa) or done(fb):
        x, r = (a, fa) if abs(fa) < abs(fb) else (b, fb)
        return TuneResult(x, r + target, target, True, history)

    # Secant steps until the root is bracketed
    while fa * fb > 0 and len(history) < max_evals:
        if fb == fa:
            break
        c = b - fb * (b - a) / (fb - fa)
        # do not jump more than 3x the current step (keeps geometry sane)
        step = c - b
        if abs(step) > 3 * abs(b - a):
            c = b + 3 * abs(b - a) * (1 if step > 0 else -1)
        c = min(max(c, lo_b), hi_b)
        a, fa, b = b, fb, c
        fb = f(b)
        if done(fb):
            return TuneResult(b, fb + target, target, True, history)
        if c in (lo_b, hi_b) and fa * fb > 0:
            break

    if fa * fb > 0:
        x, r = (a, fa) if abs(fa) < abs(fb) else (b, fb)
        return TuneResult(x, r + target, target, False, history)

    # Illinois regula falsi inside the bracket
    side = 0
    while len(history) < max_evals:
        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        if done(fc):
            return TuneResult(c, fc + target, target, True, history)
        if fc * fb > 0:
            b, fb = c, fc
            if side == -1:
                fa /= 2
            side = -1
        else:
            a, fa = c, fc
            if side == +1:
                fb /= 2
            side = +1
    best = min(history, key=lambda h: abs(h[1] - target))
    return TuneResult(best[0], best[1], target, abs(best[1] - target) <= rtol * abs(target), history)
