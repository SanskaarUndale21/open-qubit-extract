import pytest

from oqe.optimize import tune


def test_tune_monotone_function_few_evals():
    calls = []
    def ec(width):            # E_C falls with pad width, like a real transmon
        calls.append(width)
        return 5000.0 / (width + 40.0)
    res = tune(ec, target=12.0, x0=300, x1=350, rtol=1e-4, max_evals=12)
    assert res.converged
    assert ec(res.x) == pytest.approx(12.0, rel=1e-4)
    assert res.n_evals <= 8


def test_tune_respects_bounds():
    res = tune(lambda x: x, target=100.0, x0=1, x1=2, bounds=(0, 10), max_evals=6)
    assert not res.converged and res.x <= 10
