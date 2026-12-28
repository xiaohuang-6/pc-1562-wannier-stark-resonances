#!/usr/bin/env python3
"""Core ab initio Kohn-Sham LDA + 3D multi-channel Floquet-Bloch S-matrix library.

All internal calculations use Hartree atomic units (hbar = m_e = e = 4*pi*eps_0 = 1).
Primary sources:
  - GTH96: S. Goedecker, M. Teter, J. Hutter, Phys. Rev. B 54, 1703 (1996),
           arXiv:mtrl-th/9512004v1, Eqs. (1)-(11), Table 5, and Appendix (Teter-Pade xc).
  - HGH98: C. Hartwigsen, S. Goedecker, J. Hutter, Phys. Rev. B 58, 3641 (1998),
           arXiv:cond-mat/9803286, Eqs. (2)-(11), (20)-(29), Table I.
  - GKK01: M. Gluck, F. Keck, A. R. Kolovsky, H. J. Korsch, Phys. Rev. Lett. 86, 3116 (2001),
           arXiv:physics/0010060v2.
  - GKK02: M. Gluck, A. R. Kolovsky, H. J. Korsch, Phys. Rep. 366, 103 (2002),
           arXiv:quant-ph/0111132v2, Eqs. (2.17)-(2.34).

Sign note (audited in Theorem 1): Exact Rayleigh plane-wave expansion gives
(-i)^l (+i)^l = +1 for the separable nonlocal projector matrix element <g|V_l|g'>,
correcting the (-1)^l printing error in HGH98 Eq. (6) and the minus sign in GTH96 Eq. (8).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import eig, eigh, expm, solve

# CODATA 2018 exact conversion factors
HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
AU_FIELD_TO_V_PER_ANG = HA_TO_EV / BOHR_TO_ANG  # 51.42206747632589 V/Ang
HBAR_EV_FS = 0.6582119569  # eV * fs

# Teter-Pade LDA xc functional (GTH96 Appendix, Hartree/electron)
TP_A = (
    0.4581652932831429,
    2.217058676663745,
    0.7405551735357053,
    0.01968227878617998,
)
TP_B = (
    1.0,
    4.504130959426697,
    1.110667363742916,
    0.02359291751427506,
)

# GTH96 Table 5 LDA pseudopotential parameters (arXiv:mtrl-th/9512004v1, p. 12)
GTH96_LDA: Dict[str, dict] = {
    "Si": {
        "source": "GTH96 Table 5 (arXiv:mtrl-th/9512004v1)",
        "Z_nuc": 14,
        "Z": 4,
        "rloc": 0.4400000,
        "C": [-6.9136286],
        "rs": 0.4243338,
        "hs": [[3.2081318, 0.0], [0.0, 2.5888808]],
        "rp": 0.4853587,
        "hp": [[2.6562230]],
    },
    "C": {
        "source": "GTH96 Table 5 (arXiv:mtrl-th/9512004v1)",
        "Z_nuc": 6,
        "Z": 4,
        "rloc": 0.3464730,
        "C": [-8.5753285, 1.2341279],
        "rs": 0.3045228,
        "hs": [[9.5341929]],
        "rp": None,
        "hp": None,
    },
}

# HGH98 Table I scalar-relativistic LDA parameters for Si (arXiv:cond-mat/9803286, p. 7)
_HGH_SI_H12_0 = -0.5 * math.sqrt(3.0 / 5.0) * 3.258196  # HGH98 Eq. (20)
HGH98_LDA_SI: dict = {
    "source": "HGH98 Table I + Eq. (20) (arXiv:cond-mat/9803286)",
    "Z_nuc": 14,
    "Z": 4,
    "rloc": 0.440000,
    "C": [-7.336103],
    "rs": 0.422738,
    "hs": [[5.906928, _HGH_SI_H12_0], [_HGH_SI_H12_0, 3.258196]],
    "rp": 0.484278,
    "hp": [[2.727013]],
}

# Real 3D bulk crystal geometries (experimental 300 K conventional cubic constants, Landolt-Bornstein)
CRYSTALS: Dict[str, dict] = {
    "Si": {
        "name": "Bulk Silicon (diamond cubic, Fd-3m)",
        "structure": "diamond",
        "a_ang": 5.4310,
        "species": [GTH96_LDA["Si"], GTH96_LDA["Si"]],
        "species_names": ["Si", "Si"],
        "tau_frac": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        "centrosymmetric": True,
        "eps_inf_lit": 11.7,
        "Eg_ind_exp_eV": 1.12,
        "Eg_dir_exp_eV": 3.40,
    },
    "C": {
        "name": "Bulk Diamond (diamond cubic, Fd-3m)",
        "structure": "diamond",
        "a_ang": 3.5668,
        "species": [GTH96_LDA["C"], GTH96_LDA["C"]],
        "species_names": ["C", "C"],
        "tau_frac": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        "centrosymmetric": True,
        "eps_inf_lit": 5.70,
        "Eg_ind_exp_eV": 5.47,
        "Eg_dir_exp_eV": 7.30,
    },
    "3C-SiC": {
        "name": "Bulk 3C-SiC (zincblende, F-43m)",
        "structure": "zincblende",
        "a_ang": 4.3596,
        "species": [GTH96_LDA["Si"], GTH96_LDA["C"]],
        "species_names": ["Si", "C"],
        "tau_frac": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        "centrosymmetric": False,
        "eps_inf_lit": 6.52,
        "Eg_ind_exp_eV": 2.39,
        "Eg_dir_exp_eV": 6.00,
    },
}

# FCC minimal reciprocal lattice vectors along high-symmetry field axes
# in integer coordinates of (2*pi/a)
FCC_FIELD_AXES = {
    "111": np.array([1, 1, 1], dtype=int),
    "001": np.array([0, 0, 2], dtype=int),
    "110": np.array([2, 2, 0], dtype=int),
    "-1-1-1": np.array([-1, -1, -1], dtype=int),
}


def teter_pade_xc(rho: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate GTH96 Appendix Teter-Pade LDA eps_xc(rho) and v_xc(rho) in Hartree."""
    a0, a1, a2, a3 = TP_A
    b1, b2, b3, b4 = TP_B
    rho_safe = np.maximum(rho, 1e-30)
    rs = (3.0 / (4.0 * math.pi * rho_safe)) ** (1.0 / 3.0)
    num = a0 + rs * (a1 + rs * (a2 + rs * a3))
    den = rs * (b1 + rs * (b2 + rs * (b3 + rs * b4)))
    dnum = a1 + rs * (2.0 * a2 + 3.0 * rs * a3)
    dden = b1 + rs * (2.0 * b2 + rs * (3.0 * b3 + 4.0 * rs * b4))
    eps = -num / den
    deps_drs = -(dnum * den - num * dden) / (den * den)
    vxc = eps - (rs / 3.0) * deps_drs
    return eps, vxc


def gth_vloc_G(params: dict, Gnorm: np.ndarray, Omega: float) -> np.ndarray:
    """Analytic Fourier transform of GTH/HGH local pseudopotential (GTH96 Eq. (6))."""
    rloc = float(params["rloc"])
    Z = float(params["Z"])
    C = params["C"]
    out = np.zeros_like(Gnorm, dtype=float)
    nz = Gnorm > 1e-12
    g = Gnorm[nz]
    gr2 = (g * rloc) ** 2
    expf = np.exp(-0.5 * gr2)
    pref = math.sqrt((2.0 * math.pi) ** 3) * (rloc ** 3) / Omega
    polys = [
        np.ones_like(g),
        3.0 - gr2,
        15.0 - 10.0 * gr2 + gr2 * gr2,
        105.0 - 105.0 * gr2 + 21.0 * gr2 * gr2 - gr2 * gr2 * gr2,
    ]
    poly = np.zeros_like(g)
    for ci, Pi in zip(C, polys):
        poly += float(ci) * Pi
    out[nz] = -4.0 * math.pi * (Z / Omega) * expf / (g * g) + pref * expf * poly
    poly0 = sum(float(ci) * c0 for ci, c0 in zip(C, (1.0, 3.0, 15.0, 105.0)))
    out[~nz] = 2.0 * math.pi * (Z / Omega) * rloc * rloc + pref * poly0
    return out


def gth_vnl_matrix(
    params: dict,
    Kvecs: np.ndarray,
    tau: np.ndarray,
    Omega: float,
    p_sign: int = 1,
    include_nl: bool = True,
) -> np.ndarray:
    """Separable GTH/HGH nonlocal matrix <K|V_nl|K'> for one atom at tau.

    Exact Rayleigh transform sign is p_sign = +1 (see Theorem 1). Setting
    p_sign = -1 intentionally reproduces the HGH98 Eq. (6) printing error for audits.
    """
    nK = len(Kvecs)
    if not include_nl:
        return np.zeros((nK, nK), dtype=np.complex128)
    Knorm = np.linalg.norm(Kvecs, axis=1)
    inv_sqrt_Om = 1.0 / math.sqrt(Omega)
    ph = np.exp(-1j * (Kvecs @ tau))
    Vnl = np.zeros((nK, nK), dtype=np.complex128)

    hs = params.get("hs")
    if hs is not None:
        rs = float(params["rs"])
        hs_arr = np.asarray(hs, dtype=float)
        ns = hs_arr.shape[0]
        exp_s = np.exp(-0.5 * (Knorm * rs) ** 2)
        p_s = [inv_sqrt_Om * 4.0 * rs * math.sqrt(2.0 * rs) * (math.pi ** 1.25) * exp_s]
        if ns >= 2:
            p_s.append(
                inv_sqrt_Om * 8.0 * rs * math.sqrt(2.0 * rs / 15.0)
                * (math.pi ** 1.25) * exp_s * (3.0 - (Knorm * rs) ** 2)
            )
        y00 = 1.0 / math.sqrt(4.0 * math.pi)
        Ps = np.column_stack([y00 * p_s[i] * ph for i in range(ns)])
        Vnl += (Ps @ hs_arr) @ Ps.conj().T

    hp = params.get("hp")
    if hp is not None:
        rp = float(params["rp"])
        hp_arr = np.asarray(hp, dtype=float)
        np_ = hp_arr.shape[0]
        exp_p = np.exp(-0.5 * (Knorm * rp) ** 2)
        p_p = [inv_sqrt_Om * 8.0 * (rp ** 2) * math.sqrt(rp / 3.0) * (math.pi ** 1.25) * exp_p * Knorm]
        if np_ >= 2:
            p_p.append(
                inv_sqrt_Om * 16.0 * math.sqrt((rp ** 5) / 105.0)
                * (math.pi ** 1.25) * exp_p * Knorm * (5.0 - (Knorm * rp) ** 2)
            )
        K_safe = np.where(Knorm > 1e-12, Knorm, 1.0)
        Khat = Kvecs / K_safe[:, None]
        Khat[Knorm <= 1e-12] = 0.0
        yp_pref = math.sqrt(3.0 / (4.0 * math.pi))
        for alpha in range(3):
            Pp = np.column_stack([yp_pref * Khat[:, alpha] * p_p[i] * ph for i in range(np_)])
            Vnl += p_sign * ((Pp @ hp_arr) @ Pp.conj().T)
    return Vnl


def fcc_lattice(a_ang: float) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """Return (a_bohr, A_rows, B_rows, Omega) for an FCC Bravais lattice."""
    a = a_ang / BOHR_TO_ANG
    A = 0.5 * a * np.array(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=float
    )
    Omega = abs(float(np.linalg.det(A)))
    B = 2.0 * math.pi * np.linalg.inv(A).T
    return a, A, B, Omega


def build_ks_state(
    a_ang: float,
    species: Sequence[dict],
    tau_frac: Sequence[Sequence[float]],
    Ecut_Ha: float,
    nk: int = 4,
    p_sign: int = 1,
    include_nl: bool = True,
    max_iter: int = 45,
    mix_alpha: float = 0.45,
    tol_E: float = 1e-9,
    tol_rho: float = 1e-6,
) -> dict:
    """Self-consistent plane-wave Kohn-Sham LDA solver with GTH/HGH pseudopotentials."""
    a, A, B, Omega = fcc_lattice(a_ang)
    taus = [np.asarray(t, dtype=float) @ A for t in tau_frac]
    n_el = sum(int(p["Z"]) for p in species)
    if n_el % 2 != 0:
        raise ValueError("Closed-shell insulator SCF requires even valence electron count")
    n_occ = n_el // 2

    Gmax_norm = math.sqrt(2.0 * Ecut_Ha)
    bmax = int(math.ceil(Gmax_norm / (2.0 * math.pi / a))) + 2
    idx = np.arange(-bmax, bmax + 1)
    m1, m2, m3 = np.meshgrid(idx, idx, idx, indexing="ij")
    m = np.column_stack([m1.ravel(), m2.ravel(), m3.ravel()])
    G = m @ B
    G2 = np.sum(G * G, axis=1)
    mask = 0.5 * G2 <= Ecut_Ha
    G = G[mask]
    m_pw = m[mask]
    nG = len(G)

    # Alias-free density/potential FFT grid covering 2*Gmax (choose even >= 4*mmax + 2)
    mmax = int(np.max(np.abs(m_pw)))
    Nfft = 4 * mmax + 2
    # Pad to 2,3,5-smooth integer for fast FFT
    def _is_smooth(n: int) -> bool:
        for p in (2, 3, 5):
            while n % p == 0:
                n //= p
        return n == 1
    while Nfft % 2 != 0 or not _is_smooth(Nfft):
        Nfft += 2

    fftf = np.fft.fftfreq(Nfft, d=1.0 / Nfft).astype(int)
    f1, f2, f3 = np.meshgrid(fftf, fftf, fftf, indexing="ij")
    mf_all = np.column_stack([f1.ravel(), f2.ravel(), f3.ravel()])
    Gf_all = mf_all @ B
    Gf_norm = np.linalg.norm(Gf_all, axis=1)
    Gf2 = Gf_norm * Gf_norm
    nz = Gf2 > 1e-12

    Vion_G = np.zeros(len(Gf_all), dtype=np.complex128)
    for sp_p, tau in zip(species, taus):
        vl = gth_vloc_G(sp_p, Gf_norm, Omega)
        Vion_G += vl * np.exp(-1j * (Gf_all @ tau))
    Vion_G[~nz] = 0.0

    # Monkhorst-Pack mesh with inversion symmetry reduction (valid when time-reversal holds)
    ks_1d = (np.arange(nk) + 0.5) / nk - 0.5
    k1, k2, k3 = np.meshgrid(ks_1d, ks_1d, ks_1d, indexing="ij")
    kfrac_all = np.column_stack([k1.ravel(), k2.ravel(), k3.ravel()])
    # Group k and -k by time-reversal symmetry
    seen = {}
    k_list = []
    w_list = []
    for kf in kfrac_all:
        key_p = tuple(int(round(x * 2 * nk)) for x in kf)
        key_m = tuple(-c for c in key_p)
        if key_m in seen:
            w_list[seen[key_m]] += 1
        elif key_p in seen:
            w_list[seen[key_p]] += 1
        else:
            seen[key_p] = len(k_list)
            k_list.append(kf)
            w_list.append(1)
    kvecs = np.array(k_list, dtype=float) @ B
    wk = np.array(w_list, dtype=float) / float(len(kfrac_all))

    pw_idx = (m_pw[:, 0] % Nfft, m_pw[:, 1] % Nfft, m_pw[:, 2] % Nfft)
    d1 = (m_pw[:, 0:1] - m_pw[None, :, 0]) % Nfft
    d2 = (m_pw[:, 1:2] - m_pw[None, :, 1]) % Nfft
    d3 = (m_pw[:, 2:3] - m_pw[None, :, 2]) % Nfft

    T_list = []
    K_list = []
    for kv in kvecs:
        K = kv[None, :] + G
        T_list.append(0.5 * np.sum(K * K, axis=1))
        K_list.append(K)

    rho_r = np.full((Nfft, Nfft, Nfft), n_el / Omega, dtype=float)
    prev_E = 0.0
    converged = False
    iters = 0
    d_rho = float("inf")
    dE = float("inf")
    E_proxy = 0.0
    Vks_G = np.zeros((Nfft, Nfft, Nfft), dtype=np.complex128)
    Vloc_mat = np.zeros((nG, nG), dtype=np.complex128)

    # Simple linear + Anderson(history=4) charge mixing for fast rock-solid convergence
    hist_in: List[np.ndarray] = []
    hist_res: List[np.ndarray] = []
    for it in range(1, max_iter + 1):
        iters = it
        rho_G_flat = (np.fft.fftn(rho_r) / (Nfft ** 3) * Omega).ravel()
        Vh_G = np.zeros_like(rho_G_flat)
        Vh_G[nz] = 4.0 * math.pi * rho_G_flat[nz] / (Omega * Gf2[nz])
        eps_xc, vxc_r = teter_pade_xc(rho_r)
        Vxc_G = (np.fft.fftn(vxc_r) / (Nfft ** 3)).ravel()
        Vks_G = (Vion_G + Vh_G + Vxc_G).reshape((Nfft, Nfft, Nfft))
        Vks_G[0, 0, 0] = 0.0
        Vloc_mat = Vks_G[d1, d2, d3]

        rho_new = np.zeros_like(rho_r)
        band_E = 0.0
        for ik in range(len(kvecs)):
            H = Vloc_mat.copy()
            K = K_list[ik]
            for sp_p, tau in zip(species, taus):
                H += gth_vnl_matrix(sp_p, K, tau, Omega, p_sign=p_sign, include_nl=include_nl)
            H[np.diag_indices(nG)] += T_list[ik]
            evals, evecs = eigh(H)
            band_E += 2.0 * wk[ik] * float(np.sum(evals[:n_occ]))
            for ib in range(n_occ):
                psi_G = np.zeros((Nfft, Nfft, Nfft), dtype=np.complex128)
                psi_G[pw_idx] = evecs[:, ib]
                psi_r = np.fft.ifftn(psi_G) * (Nfft ** 3 / math.sqrt(Omega))
                rho_new += 2.0 * wk[ik] * (psi_r.real * psi_r.real + psi_r.imag * psi_r.imag)

        E_H = 0.5 * float(np.sum(np.conj(rho_G_flat[nz]) * Vh_G[nz]).real)
        E_xc = float(np.mean(rho_r * eps_xc) * Omega)
        E_vxc = float(np.mean(rho_r * vxc_r) * Omega)
        E_proxy = band_E - E_H + E_xc - E_vxc
        res = (rho_new - rho_r).ravel()
        d_rho = float(np.max(np.abs(res)))
        dE = abs(E_proxy - prev_E)
        if it > 1 and dE < tol_E and d_rho < tol_rho:
            converged = True
            break
        prev_E = E_proxy

        x_in = rho_r.ravel().copy()
        hist_in.append(x_in)
        hist_res.append(res)
        if len(hist_in) > 5:
            hist_in.pop(0)
            hist_res.pop(0)
        if len(hist_in) >= 2:
            m_h = len(hist_in) - 1
            dR = np.column_stack([hist_res[j + 1] - hist_res[j] for j in range(m_h)])
            try:
                gram = dR.T @ dR + 1e-12 * np.eye(m_h)
                rhs = dR.T @ hist_res[-1]
                gamma = solve(gram, rhs, assume_a="pos")
                x_bar = hist_in[-1].copy()
                r_bar = hist_res[-1].copy()
                for j in range(m_h):
                    x_bar -= gamma[j] * (hist_in[j + 1] - hist_in[j])
                    r_bar -= gamma[j] * (hist_res[j + 1] - hist_res[j])
                x_next = x_bar + mix_alpha * r_bar
            except np.linalg.LinAlgError:
                x_next = x_in + mix_alpha * res
        else:
            x_next = x_in + mix_alpha * res
        rho_r = np.maximum(x_next.reshape(rho_r.shape), 1e-10)
        rho_r *= n_el / (float(np.mean(rho_r)) * Omega)

    # Zero-field band diagnostics
    def bands_at(kv: np.ndarray, nb: int = 8) -> np.ndarray:
        K = kv[None, :] + G
        H = Vloc_mat.copy()
        H[np.diag_indices(nG)] += 0.5 * np.sum(K * K, axis=1)
        for sp_p, tau in zip(species, taus):
            H += gth_vnl_matrix(sp_p, K, tau, Omega, p_sign=p_sign, include_nl=include_nl)
        return eigh(H, eigvals_only=True)[:nb]

    kG = np.zeros(3)
    kX = (2.0 * math.pi / a) * np.array([1.0, 0.0, 0.0])
    kL = (2.0 * math.pi / a) * np.array([0.5, 0.5, 0.5])
    ev_G = bands_at(kG, n_occ + 4)
    ev_X = bands_at(kX, n_occ + 4)
    ev_L = bands_at(kL, n_occ + 4)
    # Scan Gamma -> X for true CBM along Delta
    delta_t = np.linspace(0.65, 1.0, 8)
    cbm_delta_ev = float("inf")
    cbm_delta_t = 0.85
    for dt_ in delta_t:
        ev_d = bands_at(dt_ * kX, n_occ + 2)
        if float(ev_d[n_occ]) < cbm_delta_ev:
            cbm_delta_ev = float(ev_d[n_occ])
            cbm_delta_t = float(dt_)
    vbm = float(ev_G[n_occ - 1])
    # Collect dominant low-G Fourier components of converged V_KS (for audit & C++ cross-check)
    key_G = {}
    for mvec in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 1)]:
        i1, i2, i3 = mvec[0] % Nfft, mvec[1] % Nfft, mvec[2] % Nfft
        val = complex(Vks_G[i1, i2, i3])
        key_G[f"{mvec[0]},{mvec[1]},{mvec[2]}"] = [float(val.real), float(val.imag)]

    return {
        "a_bohr": a,
        "a_ang": a_ang,
        "A": A,
        "B": B,
        "Omega": Omega,
        "taus": taus,
        "species": list(species),
        "n_el": n_el,
        "n_occ": n_occ,
        "Ecut_Ha": Ecut_Ha,
        "nk": nk,
        "n_ibz_k": len(kvecs),
        "nG": nG,
        "Nfft": Nfft,
        "p_sign": p_sign,
        "include_nl": include_nl,
        "iters": iters,
        "converged": converged,
        "dE_Ha": float(dE),
        "d_rho": float(d_rho),
        "E_elec_proxy_Ha": float(E_proxy),
        "n_el_check": float(np.mean(rho_new) * Omega),
        "Vks_G": Vks_G,
        "Vloc_G_key": key_G,
        "vbm_Ha": vbm,
        "vbw_eV": float((vbm - ev_G[0]) * HA_TO_EV),
        "Eg_Gamma_eV": float((ev_G[n_occ] - vbm) * HA_TO_EV),
        "Eg_Gamma_to_X_eV": float((ev_X[n_occ] - vbm) * HA_TO_EV),
        "Eg_Gamma_to_Delta_eV": float((cbm_delta_ev - vbm) * HA_TO_EV),
        "cbm_delta_frac": cbm_delta_t,
        "Eg_Gamma_to_L_eV": float((ev_L[n_occ] - vbm) * HA_TO_EV),
        "Eg_L_dir_eV": float((ev_L[n_occ] - ev_L[n_occ - 1]) * HA_TO_EV),
        "Eg_X_dir_eV": float((ev_X[n_occ] - ev_X[n_occ - 1]) * HA_TO_EV),
        "ev_Gamma_eV": [float((x - vbm) * HA_TO_EV) for x in ev_G[: n_occ + 4]],
        "ev_L_eV": [float((x - vbm) * HA_TO_EV) for x in ev_L[: n_occ + 4]],
        "ev_X_eV": [float((x - vbm) * HA_TO_EV) for x in ev_X[: n_occ + 4]],
        "G_pw": G,
        "m_pw": m_pw,
        "Vloc_mat": Vloc_mat,
    }


def _fcc_axis_channels(
    B: np.ndarray,
    axis: str,
    Eperp_cut_Ha: float,
    m_search: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int, List[dict]]:
    """Build exact reciprocal-lattice coset + transverse channel decomposition for FCC axis."""
    if axis not in FCC_FIELD_AXES:
        raise ValueError(f"Unsupported FCC axis: {axis}")
    gp_conv = FCC_FIELD_AXES[axis]
    # Convert conventional (2pi/a)*(h,k,l) to primitive b1,b2,b3 coordinates:
    # b1=(-1,1,1), b2=(1,-1,1), b3=(1,1,-1) => (h,k,l) = m1*b1+m2*b2+m3*b3
    # Inverse: m1=(k+l)/2, m2=(h+l)/2, m3=(h+k)/2
    h, k, l = int(gp_conv[0]), int(gp_conv[1]), int(gp_conv[2])
    gp_prim = np.array([(k + l) // 2, (h + l) // 2, (h + k) // 2], dtype=int)
    Gp = gp_prim @ B
    Gnorm = float(np.linalg.norm(Gp))
    nhat = Gp / Gnorm
    d_par = 2.0 * math.pi / Gnorm

    # Integer projection dot((m1,m2,m3), gp_conv): B_i . gp_conv / (2pi/a)^2
    g2_int = h * h + k * k + l * l
    b_int = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=int)
    w_int = b_int @ gp_conv  # exact integer multiples of (2pi/a)^2
    # GCD tells coset modulus M_coset
    g_step = math.gcd(int(w_int[0]), math.gcd(int(w_int[1]), int(w_int[2])))
    M_coset = g2_int // g_step
    w_red = w_int // g_step  # dot(m, w_red) = M_coset * n + c

    # Deduplicate transverse channels by (coset c, rounded G_perp)
    seen = {}
    channels = []
    # Find pivot index with nonzero w_red
    piv = int(np.argmax(np.abs(w_red)))
    rng = range(-m_search, m_search + 1)
    idx_other = [j for j in range(3) if j != piv]
    for u in rng:
        for v in rng:
            for c in range(M_coset):
                m_vec = [0, 0, 0]
                m_vec[idx_other[0]] = u
                m_vec[idx_other[1]] = v
                rem = c - (w_red[idx_other[0]] * u + w_red[idx_other[1]] * v)
                if rem % int(w_red[piv]) != 0:
                    continue
                m_vec[piv] = rem // int(w_red[piv])
                G0 = np.array(m_vec, dtype=float) @ B
                par_frac = float(np.dot(G0, nhat) / Gnorm)
                G0_perp = G0 - (par_frac * Gnorm) * nhat
                ep = 0.5 * float(np.dot(G0_perp, G0_perp))
                if ep <= Eperp_cut_Ha + 1e-12:
                    key = (c, tuple(int(round(x * 1e6)) for x in G0_perp))
                    if key not in seen:
                        seen[key] = len(channels)
                        channels.append(
                            {
                                "m0": m_vec,
                                "c": c,
                                "par_shift": float(c) / float(M_coset),
                                "G_perp": G0_perp,
                                "eps_perp": ep,
                            }
                        )
    # Sort reproducibly by (eps_perp, c, m0)
    channels.sort(key=lambda d: (round(d["eps_perp"], 10), d["c"], tuple(d["m0"])))
    return gp_prim, Gp, nhat, Gnorm, d_par, M_coset, channels


def build_ws3d_propagator(
    ks: dict,
    axis: str,
    F_v_ang: float,
    Eperp_cut_Ha: float,
    Npar: int,
    jmax: int,
    k_perp_vec: Optional[np.ndarray] = None,
    kappa: float = 0.0,
    include_nl: Optional[bool] = None,
    p_sign: Optional[int] = None,
) -> dict:
    """Construct the exact 3D multi-channel velocity-gauge Floquet-Bloch propagator U(T_B)."""
    B = ks["B"]
    Omega = ks["Omega"]
    Vks_G = ks["Vks_G"]
    Nfft = ks["Nfft"]
    species = ks["species"]
    taus = ks["taus"]
    use_nl = ks["include_nl"] if include_nl is None else include_nl
    use_ps = ks["p_sign"] if p_sign is None else p_sign

    gp_prim, Gp, nhat, Gnorm, d_par, M_coset, channels = _fcc_axis_channels(
        B, axis, Eperp_cut_Ha
    )
    if k_perp_vec is None:
        k_perp_vec = np.zeros(3, dtype=float)
    else:
        k_perp_vec = np.asarray(k_perp_vec, dtype=float)
        # Project strictly orthogonal to nhat
        k_perp_vec = k_perp_vec - float(np.dot(k_perp_vec, nhat)) * nhat

    F_au = F_v_ang / AU_FIELD_TO_V_PER_ANG
    if F_au <= 0.0:
        raise ValueError("Field amplitude F_v_ang must be positive (use axis='-1-1-1' to reverse)")
    T_B = Gnorm / F_au
    hw_B_eV = (2.0 * math.pi / T_B) * HA_TO_EV

    nch = len(channels)
    nlen = 2 * Npar + 1
    n_idx = np.arange(-Npar, Npar + 1, dtype=int)
    ms = np.zeros((nch * nlen, 3), dtype=int)
    kpar_top = np.zeros(nch, dtype=float)
    kpar_bot = np.zeros(nch, dtype=float)
    eps_perp_ch = np.zeros(nch, dtype=float)
    for ic, ch in enumerate(channels):
        m0 = np.array(ch["m0"], dtype=int)
        base = ic * nlen
        for jn, ni in enumerate(n_idx):
            ms[base + jn] = m0 + int(ni) * gp_prim
        eps_perp_ch[ic] = 0.5 * float(np.sum((k_perp_vec + ch["G_perp"]) ** 2))
        kpar_top[ic] = (kappa + Npar + ch["par_shift"]) * Gnorm
        kpar_bot[ic] = (kappa - Npar - 1 + ch["par_shift"]) * Gnorm

    Gbasis = ms @ B
    dim = len(ms)
    # Local potential matrix (time-independent in velocity gauge!)
    d1 = (ms[:, 0:1] - ms[None, :, 0]) % Nfft
    d2 = (ms[:, 1:2] - ms[None, :, 1]) % Nfft
    d3 = (ms[:, 2:3] - ms[None, :, 2]) % Nfft
    Vloc = Vks_G[d1, d2, d3]

    k0 = k_perp_vec + kappa * Gp
    dt = T_B / float(jmax)
    U = np.eye(dim, dtype=np.complex128)
    for j in range(jmax):
        tj = (j + 0.5) * dt
        K = k0[None, :] + Gbasis - (F_au * tj) * nhat[None, :]
        if use_nl:
            H = Vloc.copy()
            for sp_p, tau in zip(species, taus):
                H += gth_vnl_matrix(sp_p, K, tau, Omega, p_sign=use_ps, include_nl=True)
            H[np.diag_indices(dim)] += 0.5 * np.sum(K * K, axis=1)
            U = expm(-1j * dt * H) @ U
        else:
            # Exact Strang splitting when V_nl = 0 with exact analytic kinetic step phase!
            if j == 0:
                expV = expm(-1j * dt * Vloc)
            K0 = k0[None, :] + Gbasis - (F_au * (j * dt)) * nhat[None, :]
            K1 = k0[None, :] + Gbasis - (F_au * ((j + 1) * dt)) * nhat[None, :]
            Kp0 = K0 @ nhat
            Kp1 = K1 @ nhat
            Kperp2 = np.sum(K0 * K0, axis=1) - Kp0 * Kp0
            phase = (Kp0 ** 3 - Kp1 ** 3) / (6.0 * F_au) + 0.5 * dt * Kperp2
            halfT = np.exp(-0.5j * phase)
            U = ((halfT[:, None] * expV) * halfT[None, :]) @ U

    uni_err = float(np.max(np.abs(U.conj().T @ U - np.eye(dim))))

    # Build truncated non-Hermitian operator B_N (maps n+1 -> n, row n=+Npar is zero)
    Bmat = np.zeros((dim, dim), dtype=np.complex128)
    top_rows = np.zeros(nch, dtype=int)
    bot_rows = np.zeros(nch, dtype=int)
    for ic in range(nch):
        base = ic * nlen
        Bmat[base : base + nlen - 1, :] = U[base + 1 : base + nlen, :]
        top_rows[ic] = base + nlen - 1
        bot_rows[ic] = base

    return {
        "axis": axis,
        "F_v_ang": float(F_v_ang),
        "F_au": float(F_au),
        "Gnorm": Gnorm,
        "d_par_bohr": d_par,
        "d_par_ang": d_par * BOHR_TO_ANG,
        "M_coset": M_coset,
        "T_B_au": T_B,
        "hw_B_eV": hw_B_eV,
        "Eperp_cut_Ha": float(Eperp_cut_Ha),
        "nch": nch,
        "Npar": Npar,
        "nlen": nlen,
        "jmax": jmax,
        "dim": dim,
        "kappa": float(kappa),
        "uni_err": uni_err,
        "U": U,
        "Bmat": Bmat,
        "top_rows": top_rows,
        "bot_rows": bot_rows,
        "kpar_top": kpar_top,
        "kpar_bot": kpar_bot,
        "eps_perp_ch": eps_perp_ch,
        "nhat": nhat,
        "channels": channels,
        "ms": ms,
        "Gbasis": Gbasis,
        "Vloc": Vloc,
        "k0": k0,
    }


def solve_bn_poles(prop: dict, min_abs: float = 0.05) -> List[dict]:
    """Diagonalize truncated B_N and convert eigenvalues to complex energies (eV)."""
    Bmat = prop["Bmat"]
    hw_B = prop["hw_B_eV"]
    evals, evecs = eig(Bmat)
    # Check contraction identity residual on top eigenvalues
    res_list = []
    for idx in range(len(evals)):
        lam = evals[idx]
        al = abs(lam)
        if al < min_abs:
            continue
        v = evecs[:, idx]
        res = float(np.linalg.norm(Bmat @ v - lam * v))
        Er_eV = -(float(np.angle(lam)) / (2.0 * math.pi)) * hw_B
        Gam_eV = -(math.log(max(al, 1e-300)) / math.pi) * hw_B
        tau_fs = (HBAR_EV_FS / Gam_eV) if Gam_eV > 1e-30 else float("inf")
        res_list.append(
            {
                "lam_re": float(lam.real),
                "lam_im": float(lam.imag),
                "abs_lam": float(al),
                "Er_eV": float(Er_eV),
                "Gamma_eV": float(Gam_eV),
                "tau_fs": float(tau_fs),
                "eig_res": res,
            }
        )
    res_list.sort(key=lambda d: (d["Gamma_eV"], d["Er_eV"]))
    return res_list


def eval_smatrix_3d(prop: dict, E_eV: complex) -> np.ndarray:
    """Evaluate exact finite-N multi-channel scattering matrix S_N(E; k_perp).

    Theorem 1 proves S_N(E) is strictly unitary (S_N^dag S_N = I_nch) for every
    finite N and every real E, with exact poles at eigenvalues of B_N.
    """
    E_au = complex(E_eV) / HA_TO_EV
    F_au = prop["F_au"]
    T_B = prop["T_B_au"]
    lam = np.exp(-1j * E_au * T_B)
    nch = prop["nch"]
    dim = prop["dim"]
    Bmat = prop["Bmat"]
    U = prop["U"]
    top_rows = prop["top_rows"]
    bot_rows = prop["bot_rows"]
    kpar_top = prop["kpar_top"]
    kpar_bot = prop["kpar_bot"]
    eps_perp = prop["eps_perp_ch"]

    e_top = np.zeros((dim, nch), dtype=np.complex128)
    for ic in range(nch):
        e_top[top_rows[ic], ic] = 1.0
    U_bot = U[bot_rows, :]

    A = Bmat - lam * np.eye(dim, dtype=np.complex128)
    X = solve(A, e_top)
    M = -(U_bot @ X)

    # Free Airy momentum-space phase ratios C0_in(c') / C0_out(c)
    c0_top = np.exp((1j / F_au) * (kpar_top ** 3 / 6.0 - (E_au - eps_perp) * kpar_top))
    c0_bot = np.exp((1j / F_au) * (kpar_bot ** 3 / 6.0 - (E_au - eps_perp) * kpar_bot))
    S = (1.0 / c0_bot[:, None]) * M * c0_top[None, :]
    return S


def filter_kappa_stable(
    poles_a: Sequence[dict],
    poles_b: Sequence[dict],
    hw_B_eV: float,
    tol_Er_frac: float = 1e-2,
    tol_Gam_rel: float = 0.08,
    min_Gam_eV: float = 1e-7,
    max_Gam_frac_hwB: float = 0.5,
) -> List[dict]:
    """Keep only true Wannier-Stark resonances stable under longitudinal kappa shift."""
    matched = []
    used_b = set()
    for pa in poles_a:
        if pa["Gamma_eV"] < -1e-9 or pa["Gamma_eV"] > max_Gam_frac_hwB * hw_B_eV:
            continue
        best_j = -1
        best_dist = float("inf")
        best_dEr = 0.0
        best_dGam = 0.0
        for j, pb in enumerate(poles_b):
            if j in used_b:
                continue
            dEr = pa["Er_eV"] - pb["Er_eV"]
            # Wrap modulo Bloch energy hw_B_eV
            dEr -= hw_B_eV * round(dEr / hw_B_eV)
            dGam = abs(pa["Gamma_eV"] - pb["Gamma_eV"])
            g_scale = max(abs(pa["Gamma_eV"]), abs(pb["Gamma_eV"]), min_Gam_eV)
            dist = abs(dEr) / hw_B_eV + dGam / g_scale
            if dist < best_dist:
                best_dist = dist
                best_j = j
                best_dEr = abs(dEr)
                best_dGam = dGam
        if best_j >= 0:
            pb = poles_b[best_j]
            g_scale = max(abs(pa["Gamma_eV"]), abs(pb["Gamma_eV"]), min_Gam_eV)
            if best_dEr / hw_B_eV <= tol_Er_frac and best_dGam / g_scale <= tol_Gam_rel:
                used_b.add(best_j)
                rec = dict(pa)
                rec["kappa_dEr_eV"] = float(best_dEr)
                rec["kappa_dGam_eV"] = float(best_dGam)
                rec["kappa_dGam_rel"] = float(best_dGam / g_scale)
                matched.append(rec)
    matched.sort(key=lambda d: (d["Gamma_eV"], d["Er_eV"]))
    return matched


def build_1d_gkk_propagator(
    V_harmonics: Dict[int, complex],
    hbar: float,
    F: float,
    Npar: int,
    jmax: int,
    kappa: float = 0.0,
    period: float = 2.0 * math.pi,
) -> dict:
    """Exact 1D GKK02 Floquet-Bloch propagator for V(x) = sum_m V_m e^{i m G x}."""
    G = 2.0 * math.pi / period
    T_B = hbar * G / F
    hw_B = 2.0 * math.pi * hbar / T_B
    dim = 2 * Npar + 1
    ns = np.arange(-Npar, Npar + 1, dtype=int)
    Vmat = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(dim):
        for j in range(dim):
            dm = int(ns[i] - ns[j])
            if dm in V_harmonics:
                Vmat[i, j] = V_harmonics[dm]
    dt = T_B / float(jmax)
    expV = expm(-1j * dt * Vmat / hbar)
    U = np.eye(dim, dtype=np.complex128)
    for j in range(jmax):
        t0_j = j * dt
        t1_j = (j + 1) * dt
        p0 = (ns + kappa) * hbar * G - F * t0_j
        p1 = (ns + kappa) * hbar * G - F * t1_j
        # Exact integral int_{t0}^{t1} (p0 - F(t-t0))^2 / (2 hbar) dt = (p0^3 - p1^3) / (6 hbar F)
        phase = (p0 * p0 * p0 - p1 * p1 * p1) / (6.0 * hbar * F)
        halfT = np.exp(-0.5j * phase)
        U = ((halfT[:, None] * expV) * halfT[None, :]) @ U
    uni_err = float(np.max(np.abs(U.conj().T @ U - np.eye(dim))))
    Bmat = np.zeros((dim, dim), dtype=np.complex128)
    Bmat[: dim - 1, :] = U[1:dim, :]
    k_top = (Npar + kappa) * G
    k_bot = (-Npar - 1 + kappa) * G
    return {
        "hbar": hbar,
        "F": F,
        "G": G,
        "period": period,
        "T_B": T_B,
        "hw_B": hw_B,
        "Npar": Npar,
        "dim": dim,
        "jmax": jmax,
        "kappa": kappa,
        "uni_err": uni_err,
        "U": U,
        "Bmat": Bmat,
        "k_top": k_top,
        "k_bot": k_bot,
    }


def eval_smatrix_1d(prop: dict, E: complex) -> complex:
    """Exact finite-N 1D GKK02 scattering matrix S_N(E), |S_N(E)| == 1 for real E."""
    hbar = prop["hbar"]
    F = prop["F"]
    T_B = prop["T_B"]
    dim = prop["dim"]
    lam = np.exp(-1j * complex(E) * T_B / hbar)
    e_top = np.zeros(dim, dtype=np.complex128)
    e_top[dim - 1] = 1.0
    x = solve(prop["Bmat"] - lam * np.eye(dim, dtype=np.complex128), e_top)
    M = -complex(np.dot(prop["U"][0, :], x))
    k_top = prop["k_top"]
    k_bot = prop["k_bot"]
    c0_top = np.exp((1j / F) * ((hbar ** 2) * (k_top ** 3) / 6.0 - complex(E) * k_top))
    c0_bot = np.exp((1j / F) * ((hbar ** 2) * (k_bot ** 3) / 6.0 - complex(E) * k_bot))
    return complex((c0_top / c0_bot) * M)
