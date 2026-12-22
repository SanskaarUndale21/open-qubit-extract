"""Run Elmer's electrostatic solver and read back the Maxwell capacitance matrix."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .layout import Layout
from .mesh import MeshResult

EPS0 = 8.8541878128e-12

SIF_TEMPLATE = """\
Header
  CHECK KEYWORDS Warn
  Mesh DB "." "elmer_mesh"
End

! One linear solve per signal net ("scanning" step k sets net k to 1 V and all
! other conductors to 0 V). The charge on every net is the sum of the
! FEM reaction loads on its nodes, which gives column k of the Maxwell matrix.
! The stored energy W_k = C_kk / 2 is saved too, as a consistency check.
Simulation
  Max Output Level = {output_level}
  Coordinate System = Cartesian 3D
  Simulation Type = Scanning
  Timestep Intervals = {n_steps}
  Timestep Sizes = 1
  Output Intervals = 0
  Coordinate Scaling = 1.0e-6
End

Constants
  Permittivity Of Vacuum = {eps0}
End

Body 1
  Name = "vacuum"
  Target Bodies(1) = {vac}
  Equation = 1
  Material = 1
End

Body 2
  Name = "substrate"
  Target Bodies(1) = {sub}
  Equation = 1
  Material = 2
End

Equation 1
  Active Solvers(1) = 1
End

Solver 1
  Equation = "Stat Elec Solver"
  Variable = "Potential"
  Variable DOFs = 1
  Procedure = "StatElecSolve" "StatElecSolver"
  Calculate Loads = True
  Calculate Electric Field = False
  Calculate Electric Energy = True
  Linear System Solver = Iterative
  Linear System Iterative Method = CG
  Linear System Preconditioning = ILU0
  Linear System Max Iterations = 10000
  Linear System Convergence Tolerance = 1.0e-11
  Linear System Residual Output = 0
End

Solver 2
  Exec Solver = After Timestep
  Equation = SaveScalars
  Procedure = "SaveData" "SaveScalars"
  Filename = charges.dat
  Parallel Reduce = Logical True
{save_vars}
End

Material 1
  Name = "vacuum"
  Relative Permittivity = 1.0
End

Material 2
  Name = "substrate"
  Relative Permittivity = {eps_r}
End

{bcs}
"""


class ElmerError(RuntimeError):
    pass


def elmer_available() -> bool:
    return shutil.which("ElmerSolver") is not None and shutil.which("ElmerGrid") is not None


def _run(cmd: list[str], cwd: Path, log: Path) -> None:
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "1"))
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    if proc.returncode != 0:
        tail = log.read_text().splitlines()[-25:]
        raise ElmerError(f"{cmd[0]} failed (exit {proc.returncode}). Log tail:\n" + "\n".join(tail))


def read_mesh_names(mesh_dir: Path) -> tuple[dict[str, int], dict[str, int]]:
    """Parse ElmerGrid's mesh.names -> (body name -> id, boundary name -> id).

    ElmerGrid renumbers gmsh physical ids, so ids must be looked up by name.
    """
    bodies, bcs, cur = {}, {}, None
    for line in (mesh_dir / "mesh.names").read_text().splitlines():
        line = line.strip()
        if "bodies" in line:
            cur = bodies
        elif "boundaries" in line:
            cur = bcs
        elif line.startswith("$") and cur is not None:
            name, val = line[1:].split("=")
            cur[name.strip()] = int(val)
    return bodies, bcs


def excitations(n: int, method: str) -> list[tuple[int, ...]]:
    """Excitation steps: which signal nets (0-based) are at 1 V in each step.

    "charge": one step per net; the charges give the full column.
    "energy": every net alone, then every pair; C_ij = W_ij - W_i - W_j.
    """
    single = [(i,) for i in range(n)]
    if method == "charge":
        return single
    if method == "energy":
        return single + [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(f"unknown method {method!r}")


def write_sif(layout: Layout, mesh: MeshResult, path: Path, method: str = "charge",
              verbose: bool = False) -> list[str]:
    """Write the solver input file. Returns the signal-net order of the matrix."""
    bodies, bc_ids = read_mesh_names(path.parent / "elmer_mesh")
    order = [n for n in mesh.net_bc if n != layout.ground]
    steps = excitations(len(order), method)
    bcs = [f"Boundary Condition 1\n  Name = \"outer\"\n  Target Boundaries(1) = {bc_ids['outer']}\n"
           "  ! natural boundary: zero normal field\nEnd\n"]
    mask = {}
    for k, name in enumerate(mesh.net_bc, start=2):
        mask[name] = f"oqe_net_{k}"
        if name == layout.ground:
            pot = "  Potential = 0.0\n"
        else:
            j = order.index(name)
            vals = [1.0 if j in st else 0.0 for st in steps]
            if len(steps) == 1:
                table = f"      0 {vals[0]}\n      2 {vals[0]}"
            else:
                table = "\n".join(f"      {t} {v}" for t, v in enumerate(vals, start=1))
            pot = f"  Potential = Variable Time\n    Real\n{table}\n    End\n"
        bcs.append(f"Boundary Condition {k}\n  Name = \"{name}\"\n  Target Boundaries(1) = {bc_ids[name]}\n"
                   f"{pot}  {mask[name]} = Logical True\nEnd\n")
    save = []
    if method == "charge":
        for i, name in enumerate(order, 1):
            save.append(f"  Variable {i} = Potential Loads\n  Operator {i} = boundary sum\n"
                        f"  Mask Name {i} = String {mask[name]}")
    path.write_text(SIF_TEMPLATE.format(
        output_level=5 if verbose else 3, eps0=EPS0, vac=bodies["vacuum"], sub=bodies["substrate"],
        eps_r=layout.eps_r, n_steps=len(steps), save_vars="\n".join(save), bcs="\n".join(bcs)))
    return order


def read_results(path: Path, n: int, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse charges.dat -> (matrix, energies of the single-net steps)."""
    names = (path.parent / (path.name + ".names")).read_text().lower().splitlines()
    cols = [l for l in names if ":" in l and l.strip()[:1].isdigit()]
    e_col = next(i for i, l in enumerate(cols) if "electric energy" in l)
    data = np.atleast_2d(np.loadtxt(path))
    steps = excitations(n, method)
    if data.shape[0] != len(steps):
        raise ElmerError(f"expected {len(steps)} excitation steps in {path.name}, got {data.shape[0]}")
    W = data[:, e_col]
    if method == "charge":
        return data[:, :n].T.copy(), W[:n].copy()   # step k -> column k
    C = np.zeros((n, n))
    for k, st in enumerate(steps):
        if len(st) == 1:
            C[st[0], st[0]] = 2 * W[k]
    for k, st in enumerate(steps):
        if len(st) == 2:
            i, j = st
            C[i, j] = C[j, i] = W[k] - W[i] - W[j]
    return C, W[:n].copy()


def default_procs() -> int:
    """MPI ranks to use: OQE_NPROCS env var, else min(8, cores) if MPI exists."""
    env = os.environ.get("OQE_NPROCS")
    if env:
        return max(1, int(env))
    if shutil.which("ElmerSolver_mpi") and shutil.which("mpirun"):
        return max(1, min(8, os.cpu_count() or 1))
    return 1


def solve_capacitance(layout: Layout, mesh: MeshResult, work_dir: Path,
                      verbose: bool = False, n_procs: int | None = None
                      ) -> tuple[list[str], np.ndarray, dict]:
    """Run ElmerGrid + ElmerSolver; return (net order, Maxwell matrix in F, checks)."""
    if not elmer_available():
        raise ElmerError("ElmerSolver/ElmerGrid not found on PATH")
    work_dir = Path(work_dir)
    log = work_dir / "elmer.log"
    log.write_text("")
    _run(["ElmerGrid", "14", "2", mesh.path.name, "-out", "elmer_mesh", "-autoclean"],
         work_dir, log)
    n_procs = default_procs() if n_procs is None else n_procs
    # Charge (reaction-load) sums are exact in serial runs, but Elmer's parallel
    # boundary sums are unreliable across partition interfaces. In parallel,
    # use energies, which are reduced correctly.
    method = "charge" if n_procs == 1 else "energy"
    order = write_sif(layout, mesh, work_dir / "case.sif", method, verbose)
    (work_dir / "ELMERSOLVER_STARTINFO").write_text("case.sif\n1\n")
    if n_procs > 1:
        _run(["ElmerGrid", "2", "2", "elmer_mesh", "-metis", str(n_procs)], work_dir, log)
        _run(["mpirun", "--oversubscribe", "-np", str(n_procs), "ElmerSolver_mpi", "case.sif"],
             work_dir, log)
    else:
        _run(["ElmerSolver", "case.sif"], work_dir, log)
    C, W = read_results(work_dir / "charges.dat", len(order), method)
    checks = {"method": method, "n_procs": n_procs}
    if method == "charge":
        # FEM charge and FEM energy must agree (C_kk = 2 W_k)
        err = float(np.max(np.abs(np.diag(C) - 2 * W) / np.abs(2 * W)))
        checks["charge_energy_mismatch"] = err
        checks["asymmetry"] = float(np.max(np.abs(C - C.T)) / np.max(np.abs(np.diag(C))))
        if err > 1e-3:
            raise ElmerError(f"charge/energy mismatch {err:.2e}: check that every conductor "
                             "is a closed, non-overlapping net")
        C = 0.5 * (C + C.T)
    # physical sanity: Maxwell matrix is positive definite with C_ij <= 0
    if np.any(np.linalg.eigvalsh(C) <= 0):
        raise ElmerError("capacitance matrix is not positive definite")
    off = C - np.diag(np.diag(C))
    if np.any(off > 1e-6 * np.max(np.diag(C))):
        raise ElmerError("positive off-diagonal capacitance: unphysical result")
    return order, C, checks
