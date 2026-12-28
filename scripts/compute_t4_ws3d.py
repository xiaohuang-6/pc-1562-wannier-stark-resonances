#!/usr/bin/env python3
"""Theorem 4: Ab initio 3D multi-channel Floquet-Bloch S-matrix poles & WS spectra.

Computes complex Wannier-Stark resonance energies E_{alpha}(k_perp) - i*Gamma_{alpha}(k_perp)/2
for real 3D bulk crystals (Si, Diamond C, polar 3C-SiC) from the converged frozen-KS-LDA
potentials of Theorem 3 plus exact velocity-gauge Peierls nonlocal GTH96/HGH98 projectors.

Every reported resonance must survive longitudinal kappa_parallel-invariance filtering
(kappa=0.0 vs kappa=0.29), with explicit Npar, jmax, and Eperp_cut convergence tables,
crystallographic anisotropy ([111], [001], [110]), transverse BZ dispersion (bar{G}-bar{M}-bar{K}),
polar nonreciprocity in 3C-SiC ([111] vs [-1,-1,-1]), HGH98 & local-only ablations, and
explicit 3D multi-channel unitary S-matrix / Wigner-Smith time-delay verification!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

if sys.flags.optimize:
    raise SystemExit("Optimized Python (-O / -OO) is refused for PC-1562 scripts.")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ws_core as W


def _load_ks_from_json(pot_entry: dict, species_override=None, include_nl: bool = True, p_sign: int = 1) -> dict:
    a_ang = pot_entry["a_ang"]
    a, A, B, Omega = W.fcc_lattice(a_ang)
    Nfft = int(pot_entry["Nfft"])
    Vks_G = np.zeros((Nfft, Nfft, Nfft), dtype=np.complex128)
    for m1, m2, m3, re, im in pot_entry["Vks_G_sparse"]:
        Vks_G[m1 % Nfft, m2 % Nfft, m3 % Nfft] = complex(re, im)
    if species_override is not None:
        species = species_override
    else:
        species = [W.HGH98_LDA_SI if nm == "Si_HGH98" else W.GTH96_LDA[nm] for nm in pot_entry["species_names"]]
    taus = [np.asarray(t, dtype=float) @ A for t in pot_entry["tau_frac"]]
    return {
        "a_ang": a_ang, "a_bohr": a, "A": A, "B": B, "Omega": Omega,
        "taus": taus, "species": species, "Vks_G": Vks_G, "Nfft": Nfft,
        "include_nl": include_nl, "p_sign": p_sign, "vbm_Ha": pot_entry["vbm_Ha"],
    }


def _solve_stable(
    ks: dict,
    axis: str,
    F_v_ang: float,
    Eperp_cut: float,
    Npar: int,
    jmax: int,
    k_perp: np.ndarray | None = None,
    kappa_b: float = 0.29,
    tol_Er_frac: float = 0.015,
    tol_Gam_rel: float = 0.12,
    max_keep: int = 6,
) -> dict:
    pa = W.build_ws3d_propagator(ks, axis, F_v_ang, Eperp_cut, Npar, jmax, k_perp_vec=k_perp, kappa=0.0)
    pb = W.build_ws3d_propagator(ks, axis, F_v_ang, Eperp_cut, Npar, jmax, k_perp_vec=k_perp, kappa=kappa_b)
    poles_a = W.solve_bn_poles(pa, min_abs=0.08)
    poles_b = W.solve_bn_poles(pb, min_abs=0.08)
    stable = W.filter_kappa_stable(
        poles_a, poles_b, pa["hw_B_eV"],
        tol_Er_frac=tol_Er_frac, tol_Gam_rel=tol_Gam_rel,
        min_Gam_eV=1e-6, max_Gam_frac_hwB=0.55,
    )
    return {
        "axis": axis,
        "F_v_ang": float(F_v_ang),
        "hw_B_eV": float(pa["hw_B_eV"]),
        "d_par_ang": float(pa["d_par_ang"]),
        "M_coset": int(pa["M_coset"]),
        "Eperp_cut_Ha": float(Eperp_cut),
        "nch": int(pa["nch"]),
        "Npar": int(Npar),
        "jmax": int(jmax),
        "dim": int(pa["dim"]),
        "uni_err_a": float(pa["uni_err"]),
        "uni_err_b": float(pb["uni_err"]),
        "n_stable": len(stable),
        "poles": stable[:max_keep],
    }, pa


def compute_all_ws3d(repo: Path) -> dict:
    t0 = time.time()
    pots = json.loads((repo / "data/ks_potentials.json").read_text(encoding="utf-8"))["potentials"]
    ks_si = _load_ks_from_json(pots["Si"])
    ks_si_hgh = _load_ks_from_json(pots["Si_HGH98"])
    ks_c = _load_ks_from_json(pots["C"])
    ks_sic = _load_ks_from_json(pots["3C-SiC"])

    # 1. Convergence study on Si [111] at F = 1.5 V/Ang, k_perp = bar{Gamma}
    # Pair-matched tracking across Npar=4..7, jmax=16..32, Eperp=1.0..2.6 Ha
    conv_Npar = []
    for np_ in [4, 5, 6, 7]:
        rec, _ = _solve_stable(ks_si, "111", 1.5, Eperp_cut=1.8, Npar=np_, jmax=24, max_keep=12)
        conv_Npar.append(rec)

    conv_jmax = []
    for jm in [16, 24, 32]:
        rec, _ = _solve_stable(ks_si, "111", 1.5, Eperp_cut=1.8, Npar=6, jmax=jm, max_keep=12)
        conv_jmax.append(rec)

    conv_Eperp = []
    for ep in [1.0, 1.8, 2.6]:
        rec, _ = _solve_stable(ks_si, "111", 1.5, Eperp_cut=ep, Npar=6, jmax=24, max_keep=12)
        conv_Eperp.append(rec)

    # 2. Field-strength sweep on bulk Si [111] (strong-field regime 0.6 to 3.0 V/Ang)
    si_field_sweep = []
    for fv in [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]:
        np_use = 7 if fv <= 1.0 else 6
        jm_use = 28 if fv <= 1.0 else 24
        rec, _ = _solve_stable(ks_si, "111", fv, Eperp_cut=1.8, Npar=np_use, jmax=jm_use)
        si_field_sweep.append(rec)
        top = rec["poles"][0] if rec["poles"] else None
        top_s = f"Er={top['Er_eV']:+.4f} Gam={top['Gamma_eV']:.4e}" if top else "NONE"
        print(f"Si[111] F={fv:.2f} hwB={rec['hw_B_eV']:.3f} n_st={rec['n_stable']} {top_s}", flush=True)

    # 3. Transverse BZ dispersion on Si [111] at F = 1.5 V/Ang
    B_si = ks_si["B"]
    g1_t = B_si[0] - B_si[1]
    g2_t = B_si[1] - B_si[2]
    k_M = 0.5 * g1_t
    k_K = (g1_t + g2_t) / 3.0
    kpath = [
        ("Gamma_bar", np.zeros(3)),
        ("0.5_M", 0.5 * k_M),
        ("M_bar", k_M),
        ("M_to_K", 0.5 * (k_M + k_K)),
        ("K_bar", k_K),
        ("0.5_K", 0.5 * k_K),
    ]
    si_kperp_disp = []
    for label, kp in kpath:
        rec, _ = _solve_stable(ks_si, "111", 1.5, Eperp_cut=1.8, Npar=6, jmax=24, k_perp=kp)
        rec["k_label"] = label
        rec["k_perp_au"] = [float(x) for x in kp]
        si_kperp_disp.append(rec)
        top = rec["poles"][0] if rec["poles"] else None
        print(f"Si[111] kp={label:10s} n_st={rec['n_stable']} Gam0={top['Gamma_eV']:.4e}" if top else f"Si[111] kp={label} NONE", flush=True)

    # 4. Crystallographic anisotropy in bulk Si at F = 1.5 V/Ang: [111] vs [001] vs [110]
    si_anisotropy = {}
    for ax in ["111", "001", "110"]:
        rec, _ = _solve_stable(ks_si, ax, 1.5, Eperp_cut=1.8, Npar=6, jmax=24)
        si_anisotropy[ax] = rec
        top = rec["poles"][0] if rec["poles"] else None
        print(f"Si[{ax}] F=1.5 hwB={rec['hw_B_eV']:.3f} nch={rec['nch']} n_st={rec['n_stable']} "
              + (f"Gam0={top['Gamma_eV']:.4e}" if top else "NONE"), flush=True)

    # 5. Bulk Diamond C [111] wide-gap comparison (F = 1.5, 2.0, 3.0, 4.0 V/Ang)
    c_field_sweep = []
    for fv in [1.5, 2.0, 3.0, 4.0]:
        rec, _ = _solve_stable(ks_c, "111", fv, Eperp_cut=3.5, Npar=6, jmax=24)
        c_field_sweep.append(rec)
        top = rec["poles"][0] if rec["poles"] else None
        print(f"C[111] F={fv:.2f} hwB={rec['hw_B_eV']:.3f} nch={rec['nch']} n_st={rec['n_stable']} "
              + (f"Gam0={top['Gamma_eV']:.4e}" if top else "NONE"), flush=True)

    # 6. Polar 3C-SiC nonreciprocal Zener tunneling test: [111] vs [-1,-1,-1]
    sic_polarity = []
    for fv in [1.5, 2.5]:
        rec_p, _ = _solve_stable(ks_sic, "111", fv, Eperp_cut=2.5, Npar=6, jmax=24)
        rec_m, _ = _solve_stable(ks_sic, "-1-1-1", fv, Eperp_cut=2.5, Npar=6, jmax=24)
        sic_polarity.append({"F_v_ang": fv, "plus_111": rec_p, "minus_111": rec_m})
        gp = rec_p["poles"][0]["Gamma_eV"] if rec_p["poles"] else None
        gm = rec_m["poles"][0]["Gamma_eV"] if rec_m["poles"] else None
        print(f"3C-SiC F={fv:.2f}: +111 Gam0={gp}  -111 Gam0={gm}", flush=True)

    # 7. Si [111] ablations at F = 1.5 V/Ang: HGH98 vs GTH96 vs local-only (V_nl = 0)
    rec_hgh, _ = _solve_stable(ks_si_hgh, "111", 1.5, Eperp_cut=1.8, Npar=6, jmax=24)
    ks_si_loc = _load_ks_from_json(pots["Si"], include_nl=False)
    rec_loc, _ = _solve_stable(ks_si_loc, "111", 1.5, Eperp_cut=1.8, Npar=6, jmax=24)

    # 8. Explicit 3D multi-channel unitary S-matrix verification on Si [111] F = 1.5 V/Ang
    # Use compact Eperp_cut=1.0, Npar=4 for ultra-clean S-matrix + Wigner-Smith scan (also cross-checked by C++17!)
    rec_sref, p_sref = _solve_stable(ks_si, "111", 1.5, Eperp_cut=1.0, Npar=4, jmax=16)
    hw_s = p_sref["hw_B_eV"]
    s_uni_errs = []
    for ef in [-0.4, -0.2, 0.0, 0.15, 0.35, 0.48]:
        S = W.eval_smatrix_3d(p_sref, ef * hw_s)
        err = float(np.max(np.abs(S.conj().T @ S - np.eye(p_sref["nch"]))))
        s_uni_errs.append(err)
    # Pick a cleanly resolved stable pole in rec_sref for Wigner-Smith peak verification
    s_ws_check = None
    if rec_sref["poles"]:
        # Pick the most isolated narrow-to-moderate stable pole for clean Wigner-Smith verification
        cands = [p for p in rec_sref["poles"] if 1e-3 <= p["Gamma_eV"] <= 0.08]
        target = min(cands, key=lambda p: p["Gamma_eV"]) if cands else rec_sref["poles"][0]
        E0 = target["Er_eV"]
        G0 = max(target["Gamma_eV"], 1e-4)
        h_e = max(G0 * 1e-3, 1e-6)
        def tau_w3d(Ev: float) -> float:
            Sm = W.eval_smatrix_3d(p_sref, Ev - h_e)
            S0 = W.eval_smatrix_3d(p_sref, Ev)
            Sp = W.eval_smatrix_3d(p_sref, Ev + h_e)
            dS = (Sp - Sm) / (2.0 * h_e)
            return float((-1j * np.trace(S0.conj().T @ dS)).real)
        es = np.linspace(E0 - 2.5 * G0, E0 + 2.5 * G0, 61)
        tws = np.array([tau_w3d(float(e)) for e in es])
        pk = int(np.argmax(tws))
        pk_E = float(es[pk])
        if 0 < pk < len(es) - 1:
            den = float(tws[pk - 1] - 2.0 * tws[pk] + tws[pk + 1])
            if abs(den) > 1e-18:
                de = float(es[1] - es[0])
                pk_E = float(es[pk] + 0.5 * de * (tws[pk - 1] - tws[pk + 1]) / den)
        s_ws_check = {
            "pole_Er_eV": E0,
            "pole_Gamma_eV": target["Gamma_eV"],
            "ws_peak_Er_eV": pk_E,
            "ws_peak_dEr_eV": float(abs(pk_E - E0)),
            "ws_peak_tau_inv_eV": float(tws[pk]),
            "ws_bg_min_tau_inv_eV": float(np.min(tws)),
            "S_det_abs_near_pole": float(abs(np.linalg.det(W.eval_smatrix_3d(p_sref, complex(E0 + max(G0 * 1e-3, 1e-6), -0.5 * target["Gamma_eV"]))))),
            "S_det_abs_at_zero": float(abs(np.linalg.det(W.eval_smatrix_3d(p_sref, complex(E0, +0.5 * target["Gamma_eV"]))))),
        }

    # Check inversion symmetry on centrosymmetric Si: [+111] vs [-1,-1,-1] MUST agree!
    rec_si_m, _ = _solve_stable(ks_si, "-1-1-1", 1.5, Eperp_cut=1.8, Npar=6, jmax=24)

    return {
        "schema": "pc1562-t4/1",
        "elapsed_s": float(time.time() - t0),
        "si_111_convergence_Npar": conv_Npar,
        "si_111_convergence_jmax": conv_jmax,
        "si_111_convergence_Eperp": conv_Eperp,
        "si_111_field_sweep": si_field_sweep,
        "si_111_kperp_dispersion": si_kperp_disp,
        "si_anisotropy_1p5_V_ang": si_anisotropy,
        "si_inversion_check_minus111": rec_si_m,
        "diamond_c_111_field_sweep": c_field_sweep,
        "sic_3c_polarity_test": sic_polarity,
        "si_111_ablation_hgh98": rec_hgh,
        "si_111_ablation_local_only": rec_loc,
        "smatrix_3d_si111_verification": {
            "params": {"F_v_ang": 1.5, "Eperp_cut_Ha": 1.0, "Npar": 4, "jmax": 16, "nch": p_sref["nch"], "dim": p_sref["dim"]},
            "max_unitarity_err": float(max(s_uni_errs)),
            "unitarity_errs": s_uni_errs,
            "ref_record": rec_sref,
            "wigner_smith": s_ws_check,
        },
    }


def main() -> None:
    repo = Path(".")
    res = compute_all_ws3d(repo)
    out = repo / "data/results_t4.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T4_OK wrote {out} ({out.stat().st_size} B) in {res['elapsed_s']:.1f}s "
          f"S3D_uni={res['smatrix_3d_si111_verification']['max_unitarity_err']:.2e}")


if __name__ == "__main__":
    main()
