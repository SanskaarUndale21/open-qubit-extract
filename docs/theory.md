# Theory

This page derives every formula the code uses, in the order the pipeline runs.

## 1. Electrostatics and the Maxwell capacitance matrix

The chip's metal is modelled as zero-thickness perfect conductors on the
interface between a dielectric substrate (relative permittivity ε_r, silicon
≈ 11.45 at millikelvin temperatures) and vacuum. With conductor k held at
potential V_k and the ground plane at 0 V, the potential φ solves

```
∇·(ε ∇φ) = 0     in substrate and vacuum
φ = V_k          on conductor k
∂φ/∂n = 0        on the outer box (no field leaves the box)
```

The charges are linear in the voltages, Q = C V, and C is the **Maxwell
capacitance matrix**. It is symmetric and positive definite, and its
off-diagonal entries are ≤ 0:

* `C[i,i]` is the total capacitance of conductor i, with all the others grounded.
* `-C[i,j]` is the mutual (coupling) capacitance between i and j.
* `sum_j C[i,j]` is the capacitance from i straight to ground.

Some tools, Elmer's built-in `Capacitance Matrix` output among them, print
the *partial* capacitances instead: capacitance-to-ground on the diagonal and
positive mutuals off it. `oqe` always returns the Maxwell form.

### How oqe computes C

The problem is solved with second-order (quadratic) tetrahedral finite
elements in Elmer's `StatElecSolver`, in one "scanning" run with one linear
solve per excitation:

* **Serial runs (charge method).** In step k, conductor k is at 1 V and every
  other conductor is at 0 V. The charge on conductor i is the sum of the FEM
  reaction loads (`Potential Loads`) over its nodes. That is the exact
  discrete charge, so the step gives column k of C. The stored energy
  W_k = C_kk/2 is computed in the same step and must agree with the charge.
  The code checks this to 10⁻³, and in practice it agrees to about 10⁻¹¹.
* **MPI-parallel runs (energy method).** Elmer's parallel boundary sums
  double-count nodes on partition interfaces, but its energy is reduced
  correctly. So the code excites every conductor alone and every pair
  together, then uses `C_ij = W_ij − W_i − W_j`.

Both methods compute the same discrete quantity, `u_iᵀ K u_j`. The test suite
checks that they agree, and that the result satisfies the superposition
identity C(a∪b) = C_aa + C_bb + 2 C_ab.

### Discretisation error and Richardson extrapolation

FEM capacitance is an energy upper bound, so it converges from above. At the
edge of a thin conducting sheet the potential behaves as φ ~ r^{1/2}, which
makes the energy (capacitance) error **first order** in the element size:
Q(h) ≈ Q₀ + a h. `extract_converged` solves on three uniformly refined meshes
(h, 1.41h, 2h) and

* **extrapolates with the theoretical order p = 1** from the two finest levels:
  `Q₀ = Q₃ − (Q₂ − Q₃)/(r − 1)`, with r = h₂/h₃. This is linear in the data,
  so the extrapolated matrix stays exactly symmetric;
* **attaches an error bar for the order uncertainty**: the change in Q₀ as p
  varies over [0.75, 1.5], which covers the lower order near corners and the
  higher order of smooth regions;
* **reports the observed order** from all three levels, as a diagnostic.

Why not fit p? With three levels this close together, small mesh-to-mesh
differences (for example from gmsh's multithreaded mesher on machines with
different core counts) change the fitted p a lot. On the analytic CPW
benchmark, fitted-p extrapolation moved by up to 1.5 % between machines,
whereas fixed-p extrapolation stayed within 0.2 % of the exact value.

Derived quantities (E_C, β, ...) are evaluated on each level and extrapolated
as scalars (`ConvergedCapacitance.extrapolate`).

## 2. From capacitances to the transmon Hamiltonian (lumped-oscillator model)

With node voltages V, the charging energy is `H_C = ½ Qᵀ S Q`, where `S = C⁻¹`
is the elastance matrix.

**Qubit coordinate.** A floating transmon has two pads, a and b. The junction
sees `V_q = V_a − V_b = rᵀV` with `r = e_a − e_b`. For a grounded transmon,
`r = e_a`. Change variables to (V_q, V_+, other nodes), where V_+ is any
independent combination of V_a and V_b. The "+" (common) mode has no
inductance, so its conjugate charge is conserved and zero. Setting Q_+ = 0 in
the Hamiltonian leaves

```
1 / C_Σ = rᵀ S r              E_C = e² / (2 C_Σ)
```

This result does not depend on how V_+ is chosen.

**Coupling to another conductor c** (bus, readout, drive):

```
H_int = Q_q Q_c S_qc,     S_qc = rᵀ S e_c
β = S_qc / S_cc           (voltage-division ratio)
```

In the grounded limit, β reduces to the textbook `C_g / C_Σ`, which the unit
tests check. A conductor coupled equally to both pads of a symmetric floating
transmon gives β = 0, which is also tested.

**Resonators.** A transmission-line resonator attached to c is represented by
its lumped capacitance at the voltage antinode, `C_r = c_l L / 2`. The 1/2
comes from `∫cos²`, and the same value holds for λ/2 and λ/4 fundamentals.
C_r is added to `C[c,c]` before inverting, so the loading is exact. Then

```
ħ g = 2e · β · V_zpf · ⟨0|n|1⟩,     V_zpf = √(ħ ω_r / 2 C_r)
χ   = g²/Δ · α/(Δ + α)                (Koch et al., PRA 76, 042319, 2007)
J   = g₁ g₂ / 2 · (1/Δ₁ + 1/Δ₂)       (bus-mediated exchange)
```

**Junction.** `E_J = (Φ₀/2π)² / L_J`. The transmon levels and ⟨0|n|1⟩ come
from exact diagonalisation of `H = 4E_C(n − n_g)² − E_J cos φ` in the charge
basis. The tests check this against scqubits to 10⁻⁹.

CPW line capacitance uses the conformal-mapping result for a thick substrate,

```
c_l = 2 ε₀ (ε_r + 1) K(k) / K(k'),    k = w / (w + 2s)
```

which is also the analytic benchmark the field solver is validated against.

## 3. Geometry tuning

`oqe.optimize.tune` finds the geometry parameter x where an extracted
quantity Q(x) equals a target. It brackets the root with limited secant steps,
then uses Illinois regula falsi, so smooth monotone curves need only about
3-6 field solves. Results are cached, and bounds keep the geometry drawable.

## 4. Fabrication yield

**Frequency spread.** A junction's normal-state resistance varies
lot-to-lot and across the wafer: `R_n → R_n(1 + σ_R z)` with z a standard
normal. Since E_J ∝ 1/R_n and `f₀₁ ≈ √(8E_J E_C) − E_C`,

```
f_fab = (f_target + E_C) / √(1 + σ_R z) − E_C,     E_C ≈ −α
```

so the frequency spread is σ_f ≈ (σ_R/2)(f + E_C). For example, 2% gives
about 53 MHz at 5 GHz.

**Collisions.** For each coupled pair with cross-resonance control j and
target k (by default the higher-frequency qubit is the control), and each
spectator i that also neighbours j, a chip fails if any of these hold:

| rule | condition (default window) |
|---|---|
| degenerate | \|f_j − f_k\| < 17 MHz |
| half_anharm | \|f_j − (f_k + α_k/2)\| < 4 MHz |
| anharm | \|f_j − (f_k + α_k)\| < 25 MHz |
| straddling | not (f_j + α_j < f_k < f_j) |
| spectator_degenerate | \|f_i − f_k\| < 17 MHz |
| spectator_anharm | \|f_i − (f_k + α_i)\| < 25 MHz |
| two_photon_spectator | \|2f_j + α_j − (f_k + f_i)\| < 17 MHz |

The rule types follow the collision classes in the IBM laser-annealing study
(Hertzberg et al., *npj Quantum Information* 7, 129, 2021). The windows are
configurable defaults: set them from your own gate data.

**Allocation search.** `optimize_frequencies` runs coordinate descent over a
frequency grid, with common random numbers: the same junction samples are used
for every candidate, so differences in yield come from the allocation rather
than sampling noise. It starts from several allocations (for example ramp and
alternating) and keeps the best. The final yield should always be quoted on
fresh samples, which the examples do.

**Trimming.** Laser annealing raises R_n, so it can only lower a frequency.
`TrimModel` sets qubits measured above target to target ± the trim precision.
Qubits below target are left as fabricated.
