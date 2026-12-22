# Setup

Tested on Ubuntu 22.04 with Python 3.10, Elmer 26.2 (CSC PPA) and gmsh 4.11.

## 1. Elmer FEM

```bash
sudo add-apt-repository ppa:elmer-csc-ubuntu/elmer-csc-ppa
sudo apt-get update
sudo apt-get install elmerfem-csc
which ElmerSolver ElmerGrid ElmerSolver_mpi    # all three should exist
```

`ElmerSolver_mpi` plus `mpirun` turn on parallel solves. `oqe` uses up to 8
ranks by default. Override with `OQE_NPROCS=4`, or pass `n_procs=` to
`extract_capacitance`.

## 2. Core package

```bash
sudo apt-get install libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1   # gmsh runtime libs
pip install -e ".[plot,test]"
pytest -m "not elmer"      # fast
pytest -m elmer            # field-solver validation (a few minutes)
```

## 3. Qiskit Metal front end (optional)

Qiskit Metal 0.1.5 pins old libraries, so give it its own environment:

```bash
python3.10 -m venv ~/qmetal-env && source ~/qmetal-env/bin/activate
pip install -U pip setuptools wheel
pip install --no-build-isolation pyaedt==0.6.46   # Metal's pinned dependency only builds this way
pip install qiskit-metal==0.1.5 "pytest<8.4"      # pytest>=8.4 needs a newer pygments than Metal allows
pip install -e . --no-deps
```

On a headless machine, prefix scripts with `QT_QPA_PLATFORM=offscreen`.

## Choosing mesh settings

| goal | settings | time (default TransmonPocket, 8 cores) |
|---|---|---|
| fast tuning loop | `MeshOptions(min_size=6)` | ~10-15 s |
| single good estimate | `MeshOptions(min_size=4)` (default) | ~20 s, ≈1 % low in E_C |
| number for a paper | `extract_converged(..., MeshOptions(min_size=4))` + `.extrapolate(...)` | ~45 s, with error bar |

`volume_sizing="field"` evaluates the size field in 3D. It meshes more slowly,
but was slightly more consistent on the analytic benchmark.
