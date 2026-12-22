import numpy as np
import pytest

from oqe.capacitance import extrapolate_fixed_order, richardson, richardson_scalar


@pytest.mark.parametrize("p", [0.8, 1.0, 2.0])
def test_richardson_recovers_exact_limit(p):
    c0, a = np.array([[100.0, -30.0], [-30.0, 90.0]]), np.array([[5.0, 2.0], [2.0, 4.0]])
    h = [2.0, 1.414, 1.0]
    vals = [c0 + a * hh ** p for hh in h]
    est, p_est = richardson(h, vals)
    assert np.allclose(est, c0, rtol=1e-8)
    assert np.allclose(p_est, p, rtol=1e-6)


def test_richardson_nonmonotone_falls_back_to_finest():
    vals = [np.array([[1.0]]), np.array([[2.0]]), np.array([[1.5]])]
    est, p = richardson([2, 1.4, 1], vals)
    assert est[0, 0] == 1.5 and np.isnan(p[0, 0])


def test_fixed_order_exact_for_p1_and_linear():
    c0, a = np.array([[100.0, -30.0], [-30.0, 90.0]]), np.array([[5.0, 2.0], [2.0, 4.0]])
    h = [2.0, 1.414, 1.0]
    vals = [c0 + a * hh for hh in h]
    est = extrapolate_fixed_order(h, vals, 1.0)
    assert np.allclose(est, c0)
    assert np.allclose(est, est.T)          # symmetry preserved


def test_scalar_error_band_brackets_true_value_for_p_in_band():
    for p_true in (0.8, 1.0, 1.4):
        vals = [50.0 + 3.0 * hh ** p_true for hh in (2.0, 1.414, 1.0)]
        est = richardson_scalar([2.0, 1.414, 1.0], vals)
        assert abs(est.value - 50.0) <= est.error + 1e-12
        assert est.order_p == pytest.approx(p_true, rel=1e-6)
