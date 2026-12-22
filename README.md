# open-qubit-extract

**Open-source capacitance extraction, qubit-parameter tuning and design-for-yield for superconducting quantum chips.**
It turns a Qiskit Metal layout into Hamiltonian parameters (E_C, coupling β and g, dispersive shift χ, and the
junction L_J needed to hit a target frequency) using only free tools: gmsh + Elmer FEM. It is validated against analytic
results, with mesh-convergence error bars.

[![tests](https://github.com/SanskaarUndale21/open-qubit-extract/actions/workflows/tests.yml/badge.svg)](https://github.com/SanskaarUndale21/open-qubit-extract/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

![Graded mesh of a transmon](images/mesh_closeup.png)

## The problem

Drawing a superconducting qubit is easy with open-source tools like Qiskit Metal, KQCircuits and gdsfactory.
**Knowing what you drew is not.** The qubit's charging energy, its coupling to buses and readout, and so its frequency
and gate speed all come from a 3D electrostatic simulation of the layout. The standard workflow uses commercial
field solvers (Ansys Q3D/HFSS), which many students, small labs and universities cannot afford. They can design chips
but cannot check them before paying for a fabrication run.

On top of that, every fabricated chip differs from the design. Josephson-junction resistances vary by a few percent,
which shifts qubit frequencies by tens of MHz, and some chips then fail because two neighbouring qubits collide in
frequency. A frequency plan should be judged by its **yield**, not only by its nominal values.

## What this project does

```mermaid
flowchart LR
    A[Qiskit Metal design<br/>or any polygons] --> B[Nets by connectivity<br/>open pins terminated]
    B --> C[gmsh: graded 3D mesh<br/>2nd-order tets]
    C --> D[Elmer: electrostatics<br/>one solve per conductor]
    D --> E[Maxwell C matrix<br/>+ Richardson error bars]
    E --> F[LOM: E_C, beta, g, chi,<br/>L_J for target f01]
    F --> G[Tune geometry<br/>to targets]
    F --> H[Yield Monte Carlo<br/>+ frequency allocation]
```

1. **Extract.** `layout_from_metal` → `extract_capacitance` / `extract_converged` gives the Maxwell capacitance
   matrix from gmsh + Elmer. Runs on multiple cores via MPI.
2. **Model.** `analyze_transmon` turns it into E_C, β, g and χ (lumped-oscillator model, derived exactly from the
   circuit Hamiltonian), and `ej_for_f01` tells you which junction to fabricate.
3. **Tune.** `tune` adjusts a geometry parameter until an extracted quantity hits its target, in about 3-6 field solves.
4. **Yield.** `simulate_yield` / `optimize_frequencies` run a frequency-collision Monte Carlo under junction spread,
   search for frequency plans that maximise yield, and model post-fabrication laser trimming.

## Results

### Validated against an exact analytic result
The coplanar waveguide (CPW) has an exact conformal-mapping capacitance. FEM converges from above, and the
three-level Richardson limit lands on the analytic value:

| CPW w / s | analytic | finest mesh | Richardson limit (error vs exact) |
|---|---|---|---|
| 10 / 6 µm | 163.50 pF/m | +1.8 % | 163.03 – 163.61 pF/m (**−0.29 % … +0.07 %**) |
| 15 / 9 µm | 163.50 pF/m | +1.8 % | 163.39 – 163.48 pF/m (**−0.06 % … −0.01 %**) |
| 20 / 4 µm | 222.54 pF/m | +1.2 % | 222.39 – 222.41 pF/m (**−0.06 % … −0.05 %**) |

(Ranges cover both volume-meshing strategies. Each extrapolated value carries a ±0.5–0.8 % order-uncertainty error
bar, which brackets the exact result in every case. Details: [docs/validation.md](docs/validation.md).)

![CPW validation](images/cpw_validation.png)

The test suite also checks the physics of every extraction:
- The Maxwell matrix is symmetric and positive definite, with negative off-diagonal terms.
- FEM charge equals FEM energy, typically to about 10⁻¹¹.
- Superposition holds: C(a∪b) = C_aa + C_bb + 2C_ab, to 0.2%.
- The serial (charge) and MPI (energy) methods agree.

### A real Qiskit Metal transmon
The default `TransmonPocket` with one coupling pad, from layout to Hamiltonian in about 40 s on 8 cores:

| quantity | finest mesh | Richardson limit | independent mesh family | agreement |
|---|---|---|---|---|
| C_Σ | 62.37 fF | 60.40 ± 0.78 fF | 60.60 ± 0.67 fF | 0.3 % |
| **E_C / h** | 310.6 MHz | **320.2 ± 3.8 MHz** | 319.3 ± 3.3 MHz | 0.3 % |
| pad–pad mutual | 35.38 fF | 33.90 ± 0.59 fF | 34.04 ± 0.52 fF | 0.4 % |
| coupling β | 0.0899 | 0.0877 ± 0.0009 | 0.0878 ± 0.0007 | 0.1 % |

Junction for a 5.000 GHz qubit: **L_J ≈ 14.3 nH** (example 01).

![Transmon convergence](images/transmon_convergence.png)

### Automatic geometry tuning
Target: a **converged** E_C of 270 MHz. The tuner works on a fast mesh, measures that mesh's systematic offset with
one converged extraction, re-tunes against the corrected target, and verifies the result:

| step | pad width | E_C |
|---|---|---|
| pass 1 (3 fast solves) | 526.3 µm | 270.1 MHz on the fast mesh → 280.9 ± 3.1 MHz converged (offset −10.8 MHz) |
| pass 2 (3 fast solves) | 551.7 µm | 259.1 MHz on the fast mesh |
| **final check** | **551.7 µm** | **269.2 ± 3.0 MHz converged** (target 270) |

![Tuning](images/tuning.png)

### The 4-qubit chip: couplings and the junctions to fabricate
For each qubit of the [4-qubit transmon chip](https://github.com/SanskaarUndale21/four-qubit-transmon-chip), extracted
in its full layout neighbourhood (buses and readout lines included):

| qubit | E_C / h | anharmonicity | junction L_J for target f01 | g to buses (MHz) |
|---|---|---|---|---|
| Q1 → 4.8 GHz | 302.4 MHz | −361 MHz | **15.07 nH** | 151 |
| Q2 → 5.0 GHz | 294.6 MHz | −346 MHz | **13.64 nH** | 141, 168 |
| Q3 → 5.2 GHz | 294.8 MHz | −343 MHz | **12.68 nH** | 138, 166 |
| Q4 → 5.4 GHz | 300.6 MHz | −349 MHz | **12.02 nH** | 157 |

Bus-mediated exchange: J/2π = 3.0, 3.6 and 4.5 MHz for Q1–Q2, Q2–Q3 and Q3–Q4. The chip's original design table
*assumed* E_C = 250 MHz (α ≈ −285 MHz). The layout actually gives about 300 MHz (α ≈ −350 MHz), which changes the
junctions to fabricate and, as shown next, the predicted yield.

### Design for yield: why extraction matters
A frequency plan is judged by the fraction of fabricated chips that work. With a typical 2 % junction-resistance
spread, the chip's 4.8/5.0/5.2/5.4 GHz plan gives:

| junction spread σ_R | yield with the *assumed* α (−285 MHz) | yield with the *extracted* α | optimised plan (5.24/5.06/4.88/4.70 GHz) |
|---|---|---|---|
| 2 % | 60.5 % | **89.4 %** | 92.5 % |
| 3 % | 35.5 % | 62.4 % | 66.9 % |
| 4 % | 21.7 % | 40.0 % | 43.8 % |

The extracted anharmonicity changes the yield prediction by about 29 points at 2 %, so a yield study is only as
good as the extraction behind it. With 5 MHz post-fabrication laser trimming, both plans reach about 99.7 % at 2 %.
(50,000 Monte Carlo chips per number; the allocation was optimised on separate samples.)

![Yield](images/yield_vs_sigma.png)

## Quick start

```bash
# Elmer FEM (Ubuntu; official PPA)
sudo add-apt-repository ppa:elmer-csc-ubuntu/elmer-csc-ppa && sudo apt install elmerfem-csc
pip install -e ".[plot,test]"          # numpy, scipy, shapely, gmsh
pip install qiskit-metal==0.1.5        # optional: Qiskit Metal front end (see docs/setup.md)
```

```python
from oqe.metal import layout_from_metal
from oqe.capacitance import extract_capacitance
from oqe.lom import analyze_transmon, ej_for_f01, lj_from_ej

layout = layout_from_metal(design, ["Q1"])            # any rebuilt Qiskit Metal design
cap = extract_capacitance(layout)                     # gmsh + Elmer
print(cap.table())                                    # Maxwell matrix in fF

q = analyze_transmon(cap, ("Q1_pad_top", "Q1_pad_bot"), ["Q1_a"], lj_nH=10)
print(q.summary())                                    # C_sigma, E_C, f01, alpha, beta
print(lj_from_ej(ej_for_f01(5.0, q.ec_GHz)), "nH")    # junction for a 5 GHz qubit
```

Without Qiskit Metal, build a `Layout` from shapely polygons directly (see `tests/test_elmer_integration.py`).

| Example | What it shows |
|---|---|
| [`01_extract_transmon.py`](examples/01_extract_transmon.py) | Layout → matrix → Hamiltonian → required L_J |
| [`02_tune_transmon.py`](examples/02_tune_transmon.py) | Automatic geometry tuning to a target E_C |
| [`03_chip_yield.py`](examples/03_chip_yield.py) | Yield study and frequency re-planning (no field solver needed) |
| [`04_four_qubit_couplings.py`](examples/04_four_qubit_couplings.py) | g and J for every qubit of a full chip |
| [`plot_mesh.py`](examples/plot_mesh.py) | Visualise the graded mesh |

## Accuracy and limitations

- **Accuracy.** Converged values carry a Richardson error bar. On the analytic CPW benchmark every extrapolated value
  is within 0.3 % of the exact result. On the transmon, two independent mesh families agree to 0.3 %. Allowing
  for the convergence-order caveat in [docs/validation.md](docs/validation.md), about 1–2 % is the honest
  uncertainty to quote. A single fine mesh (h = 4 µm) reads capacitances about 3 % high, because FEM is an upper
  bound, so E_C reads about 3 % low. Use `extract_converged` for numbers you publish.
- **Electrostatics only.** This tool gives capacitances, so the lumped-oscillator parameters. It does not give
  eigenmodes, radiative loss or participation ratios (EPR). An eigenmode backend (e.g. AWS Palace) is the natural
  next step; see the roadmap.
- **Thin-film model.** The metal is modelled with zero thickness. Kinetic inductance is not included.
- **Yield rules.** The collision rule types follow IBM's laser-annealing study (Hertzberg et al., *npj Quantum Inf.*
  7, 129, 2021). The default windows are typical values and should be set from your own gate data.
- **Qiskit Metal.** It requires old pinned dependencies (Python 3.10), so the core package does not depend on it.

## Repository layout

```
oqe/                 the package
  layout.py          Layout: named conductor nets on a substrate
  metal.py           Qiskit Metal -> Layout (connectivity, open-pin termination)
  mesh.py            gmsh 3D meshing, graded at metal edges
  elmer.py           Elmer driver: charge (serial) / energy (MPI) methods, physics checks
  capacitance.py     extraction, Richardson extrapolation, error estimates
  lom.py             Hamiltonian parameters: E_C, beta, g, chi, J, L_J
  optimize.py        few-evaluation geometry tuner
  yield_model.py     collision Monte Carlo, frequency allocation, trimming
benchmarks/          analytic CPW validation, transmon convergence (+ results/*.json)
examples/            runnable examples
tests/               unit tests and field-solver integration tests
docs/                theory (all derivations), validation details, setup
```

## Tests

```bash
pytest -m "not elmer"     # fast unit tests: physics formulas, LOM limits, Richardson, tuner, yield model
pytest -m elmer           # field-solver validation: analytic CPW, superposition, symmetry, serial vs MPI
```

CI runs both on every push. It installs Elmer from the official PPA.

## Roadmap

- Eigenmode/EPR backend (AWS Palace) for frequencies, losses and participation ratios
- Kinetic inductance and finite metal thickness
- Flip-chip and multi-layer stacks
- Upstream a Qiskit Metal renderer (`design.renderers.elmer`)
- Active-learning surrogate for multi-parameter tuning

## References

- J. Koch et al., *Charge-insensitive qubit design derived from the Cooper pair box*, PRA 76, 042319 (2007)
- Z. Minev et al., *Circuit quantum electrodynamics (cQED) with modular quasi-lumped models*, arXiv:2103.10344 (2021)
- E. Hertzberg et al., *Laser-annealing Josephson junctions for yielding scaled-up superconducting quantum processors*, npj Quantum Inf. 7, 129 (2021)
- Elmer FEM, CSC – IT Center for Science, https://www.elmerfem.org
- C. Geuzaine and J.-F. Remacle, *Gmsh*, IJNME 79, 1309 (2009)

## License

MIT
