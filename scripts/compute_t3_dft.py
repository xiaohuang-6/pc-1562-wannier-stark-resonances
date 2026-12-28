#!/usr/bin/env python3
"""Theorem 3: First-principles self-consistent plane-wave Kohn-Sham LDA for Si, C, and 3C-SiC.

Uses exact GTH96 Table 5 LDA pseudopotentials (arXiv:mtrl-th/9512004v1) and the
Teter-Pade Ceperley-Alder LDA exchange-correlation functional (GTH96 Appendix).
Also runs:
  - Plane-wave cutoff convergence check (Ecut sweep) for Si, C, and 3C-SiC.
  - Scalar-relativistic HGH98 Table I + Eq. (20) cross-check for Si.
  - Ablations: p_sign=-1 (reproducing the HGH98 Eq. (6) printing error) and local-only (V_nl=0).
  - Exports compact JSON V_KS(G) potentials (data/ks_potentials.json) for Theorem 4 & C++17.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

if sys.flags.optimize:
    raise SystemExit("Optimized Python (-O / -OO) is refused for PC-1562 scripts.")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ws_core as W


def _export_vks_sparse(ks: dict, tol: float = 1e-11) -> list:
    """Export nonzero Fourier components of Vks_G as [[m1, m2, m3, re, im], ...]."""
    V = ks["Vks_G"]
    N = ks["Nfft"]
    out = []
    half = N // 2
    for i1 in range(N):
        m1 = i1 if i1 < half else i1 - N
        for i2 in range(N):
            m2 = i2 if i2 < half else i2 - N
            for i3 in range(N):
                m3 = i3 if i3 < half else i3 - N
                z = complex(V[i1, i2, i3])
                if abs(z) > tol:
                    out.append([int(m1), int(m2), int(m3), float(z.real), float(z.imag)])
    out.sort(key=lambda row: (row[0] ** 2 + row[1] ** 2 + row[2] ** 2, row[0], row[1], row[2]))
    return out


def _strip_summary(ks: dict) -> dict:
    keys = [
        "a_ang", "a_bohr", "Omega", "n_el", "n_occ", "Ecut_Ha", "nk", "n_ibz_k",
        "nG", "Nfft", "p_sign", "include_nl", "iters", "converged", "dE_Ha",
        "d_rho", "E_elec_proxy_Ha", "n_el_check", "Vloc_G_key", "vbm_Ha",
        "vbw_eV", "Eg_Gamma_eV", "Eg_Gamma_to_X_eV", "Eg_Gamma_to_Delta_eV",
        "cbm_delta_frac", "Eg_Gamma_to_L_eV", "Eg_L_dir_eV", "Eg_X_dir_eV",
        "ev_Gamma_eV", "ev_L_eV", "ev_X_eV",
    ]
    return {k: ks[k] for k in keys}


def compute_all_dft() -> tuple[dict, dict]:
    t0 = time.time()
    # Production cutoffs (verified by Ecut convergence table below)
    prod_specs = {
        "Si": (16.0, 4),
        "C": (32.0, 4),
        "3C-SiC": (28.0, 4),
    }

    crystals_out = {}
    potentials_out = {}
    for mat, (ecut, nk) in prod_specs.items():
        spec = W.CRYSTALS[mat]
        ks = W.build_ks_state(
            spec["a_ang"], spec["species"], spec["tau_frac"], Ecut_Ha=ecut, nk=nk
        )
        assert ks["converged"], f"SCF failed to converge for {mat}"
        assert abs(ks["n_el_check"] - ks["n_el"]) < 1e-6, f"Charge conservation failed for {mat}"
        rec = _strip_summary(ks)
        rec["name"] = spec["name"]
        rec["structure"] = spec["structure"]
        rec["centrosymmetric"] = spec["centrosymmetric"]
        rec["Eg_ind_exp_eV"] = spec["Eg_ind_exp_eV"]
        rec["Eg_dir_exp_eV"] = spec["Eg_dir_exp_eV"]
        rec["eps_inf_lit"] = spec["eps_inf_lit"]
        rec["lda_bias_ind_eV"] = float(rec["Eg_Gamma_to_Delta_eV"] - spec["Eg_ind_exp_eV"])
        rec["lda_bias_dir_eV"] = float(rec["Eg_Gamma_eV"] - spec["Eg_dir_exp_eV"])
        crystals_out[mat] = rec
        potentials_out[mat] = {
            "a_ang": spec["a_ang"],
            "species_names": spec["species_names"],
            "tau_frac": spec["tau_frac"],
            "Nfft": ks["Nfft"],
            "Ecut_Ha": ecut,
            "vbm_Ha": ks["vbm_Ha"],
            "n_occ": ks["n_occ"],
            "ev_Gamma_eV": ks["ev_Gamma_eV"],
            "Vks_G_sparse": _export_vks_sparse(ks, tol=1e-9),
        }
        print(f"DFT {mat}: Ecut={ecut} nG={ks['nG']} Nfft={ks['Nfft']} it={ks['iters']} "
              f"Eg_G={rec['Eg_Gamma_eV']:.4f} Eg_ind={rec['Eg_Gamma_to_Delta_eV']:.4f} VBW={rec['vbw_eV']:.4f}")

    # Cutoff convergence check for Si (10, 13, 16, 18 Ha), C (24, 32 Ha), 3C-SiC (22, 28 Ha)
    conv_table = {}
    for mat, ecuts in [("Si", [10.0, 13.0, 16.0, 18.0]), ("C", [24.0, 32.0]), ("3C-SiC", [22.0, 28.0])]:
        spec = W.CRYSTALS[mat]
        rows = []
        for ec in ecuts:
            if abs(ec - prod_specs[mat][0]) < 1e-12:
                ks_c = crystals_out[mat]
            else:
                ks_c = W.build_ks_state(spec["a_ang"], spec["species"], spec["tau_frac"], Ecut_Ha=ec, nk=4)
            rows.append({
                "Ecut_Ha": ec,
                "nG": ks_c["nG"],
                "Nfft": ks_c["Nfft"],
                "Eg_Gamma_eV": ks_c["Eg_Gamma_eV"],
                "Eg_Gamma_to_Delta_eV": ks_c["Eg_Gamma_to_Delta_eV"],
                "vbw_eV": ks_c["vbw_eV"],
                "E_elec_proxy_Ha": ks_c["E_elec_proxy_Ha"],
                "iters": ks_c["iters"],
            })
        conv_table[mat] = rows

    # HGH98 scalar-relativistic Si cross-check
    si_spec = W.CRYSTALS["Si"]
    ks_hgh = W.build_ks_state(
        si_spec["a_ang"], [W.HGH98_LDA_SI, W.HGH98_LDA_SI], si_spec["tau_frac"],
        Ecut_Ha=16.0, nk=4, p_sign=1
    )
    potentials_out["Si_HGH98"] = {
        "a_ang": si_spec["a_ang"],
        "species_names": ["Si_HGH98", "Si_HGH98"],
        "tau_frac": si_spec["tau_frac"],
        "Nfft": ks_hgh["Nfft"],
        "Ecut_Ha": 16.0,
        "vbm_Ha": ks_hgh["vbm_Ha"],
        "n_occ": ks_hgh["n_occ"],
        "ev_Gamma_eV": ks_hgh["ev_Gamma_eV"],
        "Vks_G_sparse": _export_vks_sparse(ks_hgh, tol=1e-9),
    }

    # Ablation 1: HGH98 Eq. (6) / GTH96 Eq. (8) printed p-channel minus sign on Si
    ks_m1 = W.build_ks_state(
        si_spec["a_ang"], si_spec["species"], si_spec["tau_frac"],
        Ecut_Ha=14.0, nk=4, p_sign=-1
    )

    # Ablation 2: Local-only (V_nl = 0) on Si (using converged GTH96 V_KS? No, self-consistent local-only!)
    ks_loc = W.build_ks_state(
        si_spec["a_ang"], si_spec["species"], si_spec["tau_frac"],
        Ecut_Ha=14.0, nk=4, include_nl=False
    )

    res = {
        "schema": "pc1562-t3/1",
        "elapsed_s": float(time.time() - t0),
        "crystals": crystals_out,
        "convergence": conv_table,
        "ablation_hgh98_si": _strip_summary(ks_hgh),
        "ablation_p_sign_minus1": _strip_summary(ks_m1),
        "ablation_local_only_si": _strip_summary(ks_loc),
    }
    pot_bundle = {"schema": "pc1562-ks-pot/1", "potentials": potentials_out}
    return res, pot_bundle


def main() -> None:
    res, pot = compute_all_dft()
    out_r = Path("data/results_t3.json")
    out_p = Path("data/ks_potentials.json")
    out_r.parent.mkdir(parents=True, exist_ok=True)
    out_r.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out_p.write_text(json.dumps(pot, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    print(f"T3_OK wrote {out_r} ({out_r.stat().st_size} B) and {out_p} ({out_p.stat().st_size} B) in {res['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
