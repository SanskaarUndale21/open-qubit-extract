import numpy as np
import pytest

from oqe.capacitance import CapacitanceMatrix
from oqe.lom import (analyze_transmon, ec_from_c, ej_from_lj, ej_for_f01, lj_from_ej, transmon_levels,
                     cpw_capacitance_per_m, Resonator)

fF = 1e-15


def maxwell(c_ground, c_mutual):
    """Maxwell matrix from capacitances to ground (diag) and mutuals (dict)."""
    n = len(c_ground)
    C = np.diag(np.array(c_ground, float))
    for (i, j), c in c_mutual.items():
        C[i, j] -= c
        C[j, i] -= c
        C[i, i] += c
        C[j, j] += c
    return C


def test_unit_conversions_roundtrip():
    assert lj_from_ej(ej_from_lj(10.0)) == pytest.approx(10.0)
    assert ej_from_lj(10.0) == pytest.approx(16.346, rel=1e-3)     # textbook: 10 nH ~ 16.3 GHz
    assert ec_from_c(65 * fF) == pytest.approx(0.298, rel=1e-2)    # 65 fF ~ 298 MHz


def test_transmon_levels_match_asymptotics():
    ej, ec = 20.0, 0.25
    lv, n01 = transmon_levels(ej, ec)
    assert lv[1] == pytest.approx(np.sqrt(8 * ej * ec) - ec, rel=2e-3)     # Koch et al.
    # anharmonicity: -E_C to lowest order, about 10 % larger at E_J/E_C = 80
    assert -0.35 < lv[2] - 2 * lv[1] < -0.25
    assert n01 == pytest.approx((ej / (8 * ec)) ** 0.25 / np.sqrt(2), rel=0.04)  # asymptotic


def test_transmon_levels_match_scqubits():
    scq = pytest.importorskip("scqubits")
    for ej, ec, ng in [(15.0, 0.3, 0.0), (5.0, 0.5, 0.25), (30.0, 0.2, 0.1)]:
        ref = scq.Transmon(EJ=ej, EC=ec, ng=ng, ncut=30, truncated_dim=4).eigenvals(4)
        lv, n01 = transmon_levels(ej, ec, ng=ng)
        assert np.allclose(lv, ref - ref[0], rtol=1e-9, atol=1e-9)
        t = scq.Transmon(EJ=ej, EC=ec, ng=ng, ncut=30, truncated_dim=4)
        n_mat = t.matrixelement_table("n_operator", evals_count=2)
        assert n01 == pytest.approx(abs(n_mat[0, 1]), rel=1e-6)


def test_grounded_transmon_beta_is_cg_over_csigma():
    # pad (0) with 60 fF to ground, coupler (1) with 30 fF to ground, Cg = 5 fF
    cap = CapacitanceMatrix(["pad", "bus"], maxwell([60 * fF, 30 * fF], {(0, 1): 5 * fF}))
    res = analyze_transmon(cap, "pad", ["bus"])
    assert res.c_sigma_F == pytest.approx((60 + 5 * 30 / 35) * fF)   # bus floating in series
    huge = CapacitanceMatrix(["pad", "bus"], maxwell([60 * fF, 1e6 * fF], {(0, 1): 5 * fF}))
    r2 = analyze_transmon(huge, "pad", ["bus"])
    assert r2.c_sigma_F == pytest.approx(65 * fF, rel=1e-5)
    assert r2.couplings["bus"].beta == pytest.approx(5 / 65, rel=1e-5)


def test_floating_symmetric_transmon():
    # two pads, 40 fF each to ground, 20 fF between: C_sigma = 20 + 40/2 = 40 fF
    cap = CapacitanceMatrix(["a", "b"], maxwell([40 * fF, 40 * fF], {(0, 1): 20 * fF}))
    res = analyze_transmon(cap, ("a", "b"))
    assert res.c_sigma_F == pytest.approx(40 * fF)


def test_floating_transmon_symmetric_coupler_does_not_couple():
    # coupler equally coupled to both pads -> no dipole coupling (beta = 0)
    cap = CapacitanceMatrix(["a", "b", "c"],
                            maxwell([40 * fF, 40 * fF, 30 * fF], {(0, 1): 20 * fF, (0, 2): 3 * fF, (1, 2): 3 * fF}))
    res = analyze_transmon(cap, ("a", "b"), ["c"])
    assert abs(res.couplings["c"].beta) < 1e-12


def test_g_scales_with_beta_and_resonator():
    cap = CapacitanceMatrix(["pad", "bus"], maxwell([60 * fF, 1 * fF], {(0, 1): 5 * fF}))
    c_line = cpw_capacitance_per_m(10, 6)
    res = analyze_transmon(cap, "pad", ["bus"], {"bus": Resonator(7.0, c_line, 4.3e-3)}, ej_GHz=15)
    g = res.couplings["bus"].g_MHz
    assert 20 < g < 200                      # sensible range for Cg = 5 fF
    assert res.couplings["bus"].chi_MHz < 0  # qubit below resonator, transmon regime


def test_cpw_capacitance_textbook():
    # 10/6 um CPW on silicon is close to 50 ohm: C' ~ sqrt(eps_eff)/(c Z0)
    c = cpw_capacitance_per_m(10, 6, 11.45)
    assert c == pytest.approx(163.5e-12, rel=5e-3)


def test_ej_for_f01_inverts_levels():
    ej = ej_for_f01(5.0, 0.3)
    assert transmon_levels(ej, 0.3)[0][1] == pytest.approx(5.0, abs=1e-7)
