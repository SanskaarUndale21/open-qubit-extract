"""Field-solver integration tests (need Elmer). Run: pytest -m elmer"""
import numpy as np
import pytest
from shapely.geometry import box

from oqe.capacitance import extract_capacitance, extract_converged
from oqe.layout import Layout
from oqe.lom import cpw_capacitance_per_m
from oqe.mesh import MeshOptions

pytestmark = pytest.mark.elmer


def cpw_layout(w=10, s=6, G=300, L=40):
    nets = {"signal": box(-w / 2, 0, w / 2, L),
            "ground": box(-w / 2 - s - G, 0, -w / 2 - s, L).union(box(w / 2 + s, 0, w / 2 + s + G, L))}
    return Layout(nets=nets, window=(-w / 2 - s - G, 0, w / 2 + s + G, L))


def pads_layout():
    win = (-700, -700, 700, 700)
    return Layout(nets={"ground": box(*win).difference(box(-325, -325, 325, 325)),
                        "a": box(-227, 15, 227, 105), "b": box(-227, -105, 227, -15)}, window=win)


def test_cpw_matches_conformal_mapping_after_extrapolation():
    """Analytic benchmark: CPW capacitance per length (conformal mapping)."""
    lay = cpw_layout()
    conv = extract_converged(lay, MeshOptions(min_size=1.0, max_size=40, metal_size=10), n_procs=1)
    c_num = conv.extrapolated.total("signal") / 40e-6
    c_ana = cpw_capacitance_per_m(10, 6, lay.eps_r)
    assert c_num == pytest.approx(c_ana, rel=0.01)
    # each finer level is closer (FEM capacitance converges from above)
    errs = [lv.total("signal") / 40e-6 - c_ana for lv in conv.levels]
    assert errs[0] > errs[1] > errs[2] > 0


def test_maxwell_matrix_physics_and_superposition():
    lay = pads_layout()
    opts = MeshOptions(min_size=8)
    c = extract_capacitance(lay, opts, n_procs=1)
    M = c.matrix
    assert np.allclose(M, M.T, rtol=1e-9)
    assert M[0, 1] < 0 and np.all(np.diag(M) > 0)
    assert np.all(np.linalg.eigvalsh(M) > 0)
    assert c.info["charge_energy_mismatch"] < 1e-6
    # superposition: driving both pads together gives C_aa + C_bb + 2 C_ab
    merged = Layout(nets={"ground": lay.nets["ground"], "ab": lay.nets["a"].union(lay.nets["b"])},
                    window=lay.window)
    cm = extract_capacitance(merged, opts, n_procs=1)
    assert cm.total("ab") == pytest.approx(M.sum(), rel=2e-3)


def test_mirror_symmetric_pads_have_equal_capacitance():
    c = extract_capacitance(pads_layout(), MeshOptions(min_size=8), n_procs=1)
    assert c.total("a") == pytest.approx(c.total("b"), rel=3e-3)


def test_parallel_energy_method_matches_serial_charge_method():
    import shutil
    if not shutil.which("ElmerSolver_mpi"):
        pytest.skip("no MPI Elmer")
    lay = pads_layout()
    s = extract_capacitance(lay, MeshOptions(min_size=8), n_procs=1)
    p = extract_capacitance(lay, MeshOptions(min_size=8), n_procs=4)
    assert p.info["method"] == "energy" and s.info["method"] == "charge"
    assert np.allclose(p.matrix, s.matrix, rtol=5e-3)
