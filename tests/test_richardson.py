import numpy as np
import pytest

from oqe.capacitance import richardson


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
