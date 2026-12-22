"""Lumped-oscillator model: capacitance matrix -> transmon Hamiltonian parameters.

Derivation (see docs/theory.md). With node voltages V and Maxwell matrix C the
charging energy is H = 1/2 Q^T S Q with S = C^-1 (elastance). The qubit
coordinate is the voltage across the junction, V_q = r . V, with
r = e_a - e_b for a floating transmon (pads a, b) or r = e_a for a grounded one.
Because the common ("+") mode of a floating transmon has no inductance, its
charge is conserved (Q_+ = 0), and the qubit sees

    1 / C_sigma = r^T S r                  ->  E_C = e^2 / (2 C_sigma)
    coupling elastance to net c:  S_qc = r^T S e_c

A resonator or bus attached to net c is represented by adding its lumped
capacitance C_r = c_l * L / 2 to C[c, c] before inverting. The qubit couples to
the resonator voltage through the voltage-division ratio
beta = S_qc / S_cc, so

    hbar g = 2 e * beta * V_zpf * <0|n|1>,     V_zpf = sqrt(hbar w_r / 2 C_r).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.constants import e, h, hbar, pi

from .capacitance import CapacitanceMatrix

PHI0 = h / (2 * e)


def ej_from_lj(lj_nH: float) -> float:
    """Josephson energy E_J/h in GHz from junction inductance L_J in nH."""
    return (PHI0 / (2 * pi)) ** 2 / (lj_nH * 1e-9) / h / 1e9


def lj_from_ej(ej_GHz: float) -> float:
    """Junction inductance in nH for E_J/h in GHz."""
    return (PHI0 / (2 * pi)) ** 2 / (ej_GHz * 1e9 * h) * 1e9


def ec_from_c(c_F: float) -> float:
    """Charging energy E_C/h in GHz for a total capacitance in farads."""
    return e ** 2 / (2 * c_F) / h / 1e9


def transmon_levels(ej: float, ec: float, ng: float = 0.0, ncut: int = 30, n_levels: int = 4):
    """Exact transmon eigenenergies (GHz) and <0|n|1>, charge basis.

    H = 4 E_C (n - n_g)^2 - E_J cos(phi). Pure numpy, no scqubits needed.
    """
    n = np.arange(-ncut, ncut + 1)
    H = np.diag(4 * ec * (n - ng) ** 2) - 0.5 * ej * (np.eye(2 * ncut + 1, k=1) + np.eye(2 * ncut + 1, k=-1))
    vals, vecs = np.linalg.eigh(H)
    n01 = abs(vecs[:, 0] @ (n * vecs[:, 1]))
    return vals[:n_levels] - vals[0], n01


def ej_for_f01(f01_GHz: float, ec_GHz: float) -> float:
    """E_J/h (GHz) that puts a transmon with charging energy E_C at f01."""
    from scipy.optimize import brentq
    return brentq(lambda ej: transmon_levels(ej, ec_GHz)[0][1] - f01_GHz,
                  0.5 * ec_GHz, 2000 * ec_GHz, xtol=1e-9)


@dataclass
class Coupling:
    net: str
    beta: float                  # voltage division ratio
    c_coupling_F: float          # effective coupling capacitance beta * C_sigma
    g_MHz: float | None = None   # qubit-resonator coupling g/2pi (if resonator given)
    chi_MHz: float | None = None # dispersive shift chi/2pi (resonator shift per qubit state)


@dataclass
class TransmonResult:
    c_sigma_F: float
    ec_GHz: float
    ej_GHz: float | None = None
    f01_GHz: float | None = None
    anharmonicity_MHz: float | None = None
    n01: float | None = None
    couplings: dict[str, Coupling] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"C_sigma = {self.c_sigma_F * 1e15:.2f} fF   E_C/h = {self.ec_GHz * 1e3:.1f} MHz"]
        if self.f01_GHz is not None:
            lines.append(f"E_J/h = {self.ej_GHz:.3f} GHz   f01 = {self.f01_GHz:.4f} GHz   "
                         f"alpha = {self.anharmonicity_MHz:.1f} MHz   E_J/E_C = {self.ej_GHz / self.ec_GHz:.1f}")
        for c in self.couplings.values():
            s = f"  -> {c.net}: beta = {c.beta:.4f}, C_c = {c.c_coupling_F * 1e15:.2f} fF"
            if c.g_MHz is not None:
                s += f", g/2pi = {c.g_MHz:.2f} MHz"
            if c.chi_MHz is not None:
                s += f", chi/2pi = {c.chi_MHz:.3f} MHz"
            lines.append(s)
        return "\n".join(lines)


@dataclass
class Resonator:
    """A transmission-line resonator attached to a coupler net.

    Args:
        f_GHz: resonator frequency.
        c_per_m: line capacitance per metre (F/m). Use `cpw_capacitance_per_m`.
        length_m: physical length. C_r = c_per_m * length / 2 for both lambda/2
            and lambda/4 fundamental modes (energy-equivalent at the antinode).
        c_r_F: give the lumped capacitance directly instead of c_per_m/length.
    """

    f_GHz: float
    c_per_m: float | None = None
    length_m: float | None = None
    c_r_F: float | None = None

    @property
    def c_lumped(self) -> float:
        if self.c_r_F is not None:
            return self.c_r_F
        if self.c_per_m is None or self.length_m is None:
            raise ValueError("Resonator needs c_r_F or (c_per_m and length_m)")
        return self.c_per_m * self.length_m / 2


def cpw_capacitance_per_m(w_um: float, s_um: float, eps_r: float = 11.45) -> float:
    """Conformal-mapping CPW capacitance per length on a thick substrate (F/m)."""
    from scipy.special import ellipk
    k = w_um / (w_um + 2 * s_um)
    eps0 = 8.8541878128e-12
    return 2 * eps0 * (eps_r + 1) * ellipk(k ** 2) / ellipk(1 - k ** 2)


def cpw_phase_velocity(eps_r: float = 11.45) -> float:
    return 299_792_458.0 / np.sqrt((eps_r + 1) / 2)


def analyze_transmon(cap: CapacitanceMatrix, pads: tuple[str, ...] | str,
                     couplers: list[str] | None = None,
                     resonators: dict[str, Resonator] | None = None,
                     ej_GHz: float | None = None, lj_nH: float | None = None) -> TransmonResult:
    """Transmon parameters from an extracted capacitance matrix.

    Args:
        pads: one net (grounded transmon) or two nets (floating transmon).
        couplers: nets the qubit couples to (buses, readout, drive).
        resonators: optional resonator model per coupler net, for g and chi.
        ej_GHz / lj_nH: junction, for f01, anharmonicity and n01.
    """
    pads = (pads,) if isinstance(pads, str) else tuple(pads)
    couplers = list(couplers or [])
    resonators = dict(resonators or {})
    C = cap.matrix.copy()
    for net, res in resonators.items():
        C[cap.index(net), cap.index(net)] += res.c_lumped
    S = np.linalg.inv(C)
    r = np.zeros(len(cap.nets))
    r[cap.index(pads[0])] = 1.0
    if len(pads) == 2:
        r[cap.index(pads[1])] = -1.0
    elif len(pads) != 1:
        raise ValueError("pads must be one or two nets")

    s_qq = r @ S @ r
    c_sigma = 1.0 / s_qq
    ec = ec_from_c(c_sigma)
    res = TransmonResult(c_sigma_F=c_sigma, ec_GHz=ec)

    if lj_nH is not None:
        ej_GHz = ej_from_lj(lj_nH)
    if ej_GHz is not None:
        levels, n01 = transmon_levels(ej_GHz, ec)
        res.ej_GHz, res.f01_GHz, res.n01 = ej_GHz, levels[1], n01
        res.anharmonicity_MHz = (levels[2] - 2 * levels[1]) * 1e3

    for net in couplers:
        ec_vec = np.zeros(len(cap.nets))
        ec_vec[cap.index(net)] = 1.0
        s_qc = r @ S @ ec_vec
        s_cc = ec_vec @ S @ ec_vec
        beta = s_qc / s_cc
        cpl = Coupling(net=net, beta=float(beta), c_coupling_F=float(abs(beta) * c_sigma))
        if net in resonators and res.n01 is not None:
            rz = resonators[net]
            wr = 2 * pi * rz.f_GHz * 1e9
            v_zpf = np.sqrt(hbar * wr / (2 * rz.c_lumped))
            g = 2 * e * abs(beta) * v_zpf * res.n01 / hbar / (2 * pi)  # Hz
            cpl.g_MHz = g / 1e6
            delta = res.f01_GHz - rz.f_GHz
            alpha = res.anharmonicity_MHz / 1e3
            # dispersive shift chi = g^2/Delta * alpha/(Delta+alpha)  (Koch et al. 2007)
            cpl.chi_MHz = (cpl.g_MHz / 1e3) ** 2 / delta * alpha / (delta + alpha) * 1e3
        res.couplings[net] = cpl
    return res


def bus_coupling_J(g1_MHz: float, g2_MHz: float, f1_GHz: float, f2_GHz: float,
                   f_bus_GHz: float) -> float:
    """Effective qubit-qubit exchange J/2pi (MHz) mediated by a bus resonator."""
    d1, d2 = (f1_GHz - f_bus_GHz) * 1e3, (f2_GHz - f_bus_GHz) * 1e3
    return 0.5 * g1_MHz * g2_MHz * (1 / d1 + 1 / d2)
