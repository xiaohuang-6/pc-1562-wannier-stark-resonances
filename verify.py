#!/usr/bin/env python3
"""Independent verification harness for PC-1562 (zero-trust audit of all 5 theorems + C++17 + manifest)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.flags.optimize:
    print("Optimized Python (-O / -OO) is refused for PC-1562 verification.", file=sys.stderr)
    raise SystemExit(2)


def _check_finite(val: float, name: str) -> None:
    if not isinstance(val, (int, float)) or not math.isfinite(val):
        raise AssertionError(f"Non-finite value for {name}: {val!r}")


def verify_manifest(repo: Path) -> int:
    mpath = repo / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError("manifest.json missing")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    if data.get("schema") != "pc-manifest/1" or data.get("problem") != "PC-001562":
        raise AssertionError(f"Bad manifest header: {data.get('schema')} / {data.get('problem')}")
    files = data.get("files", {})
    if not files:
        raise AssertionError("Empty manifest files dict")
    for rel, meta in sorted(files.items()):
        p = repo / rel
        if not p.is_file():
            raise AssertionError(f"Manifest file missing: {rel}")
        raw = p.read_bytes()
        if len(raw) != meta["bytes"]:
            raise AssertionError(f"Byte-size mismatch for {rel}: {len(raw)} != {meta['bytes']}")
        h = hashlib.sha256(raw).hexdigest()
        if h != meta["sha256"]:
            raise AssertionError(f"SHA-256 mismatch for {rel}: {h} != {meta['sha256']}")
    return len(files)


def verify_bundle(
    t1: dict,
    t2: dict,
    t3: dict,
    t4: dict,
    t5: dict,
    audit: dict,
    cpp: dict,
    check_manifest_flag: bool = True,
    run_cpp_live: bool = False,
    repo: Path | None = None,
) -> dict:
    # --- Theorem 1 checks ---
    if t1.get("schema") != "pc1562-t1/1":
        raise AssertionError("Bad T1 schema")
    for nm, v in t1["projector_norms"].items():
        if v != "1":
            raise AssertionError(f"T1 projector norm {nm} != 1: {v}")
    for nm, v in t1["fourier_transform_ratios"].items():
        if v != "1":
            raise AssertionError(f"T1 FT ratio {nm} != 1: {v}")
    if t1["rayleigh_signs"]["1"]["exact_sign"] != 1 or t1["rayleigh_signs"]["1"]["hgh98_eq6_printed"] != -1:
        raise AssertionError("T1 Rayleigh l=1 sign audit corrupted")
    if not t1["velocity_gauge_nonlocal_exact"] or not t1["finite_N_smatrix_unitary_symbolic"]:
        raise AssertionError("T1 symbolic theorem flags false")
    if t1["fcc_cosets"]["111"]["coset_count"] != 3 or t1["fcc_cosets"]["001"]["coset_count"] != 2 or t1["fcc_cosets"]["110"]["coset_count"] != 2:
        raise AssertionError("T1 FCC coset counts corrupted")
    _check_finite(t1["teter_pade_dirac_err_upper"], "t1.dirac_err")
    if t1["teter_pade_dirac_err_upper"] >= 1e-14:
        raise AssertionError(f"T1 Dirac exchange error too large: {t1['teter_pade_dirac_err_upper']}")
    if len(t1["teter_pade_table_arb80"]) != 13:
        raise AssertionError("T1 Table 7 entry count != 13")
    for rs_k, row in t1["teter_pade_table_arb80"].items():
        if row["fd_err_upper"] >= 1e-20:
            raise AssertionError(f"T1 Teter-Pade derivative error at rs={rs_k}")

    # --- Theorem 2 checks ---
    if t2.get("schema") != "pc1562-t2/1":
        raise AssertionError("Bad T2 schema")
    b1 = t2["benchmark_1d_gkk02"]
    if b1["smatrix_max_unitarity_err"] >= 1e-11:
        raise AssertionError(f"T2 1D S-matrix unitarity failed: {b1['smatrix_max_unitarity_err']}")
    if b1["smatrix_free_limit_err"] >= 1e-12:
        raise AssertionError(f"T2 1D S-matrix free limit failed: {b1['smatrix_free_limit_err']}")
    if len(b1["converged_poles"]) < 2:
        raise AssertionError("T2 fewer than 2 converged 1D poles")
    for p in b1["converged_poles"]:
        if p["Gamma_eV"] <= 0.0 or p["abs_lam"] >= 1.0 or p["abs_lam"] <= 0.0:
            raise AssertionError(f"T2 invalid 1D resonance pole: {p}")
    ws1 = b1["ladder1_wigner_smith"]
    if ws1["ws_peak_err"] >= 5e-3 * b1["converged_poles"][1]["Gamma_eV"] + 1e-4:
        raise AssertionError(f"T2 Wigner-Smith peak mismatch: {ws1['ws_peak_err']}")
    if ws1["ws_fwhm_rel_err"] >= 0.05:
        raise AssertionError(f"T2 Wigner-Smith FWHM mismatch: {ws1['ws_fwhm_rel_err']}")
    if ws1["pole_to_zero_ratio"] <= 1e3:
        raise AssertionError(f"T2 S-matrix pole-to-zero ratio too small: {ws1['pole_to_zero_ratio']}")
    cap = b1["independent_cap_check"]
    if cap["dGam_rel_vs_BN"] >= 0.03 or cap["dEr_vs_BN"] >= 5e-3:
        raise AssertionError(f"T2 independent CAP check mismatch: {cap}")

    b2 = t2["benchmark_2d_gkk01"]
    if b2["eps0_sep_dGam"] >= 1e-10 or b2["eps0_sep_dEr"] >= 1e-10 or b2.get("kron_operator_err", 1.0) >= 1e-10:
        raise AssertionError(f"T2 2D separability failed: {b2}")
    if b2["eps1_Gamma_ratio"] <= 1.05:
        raise AssertionError(f"T2 2D non-separable dispersion missing: {b2['eps1_Gamma_ratio']}")

    b3 = t2["benchmark_3d_separable"]
    if b3["dEr_eV"] >= 1e-8 or b3["dGam_eV"] >= 1e-8 or b3.get("kron_c0_operator_err", 1.0) >= 1e-9 or b3["smatrix_3d_unitarity_err"] >= 1e-10:
        raise AssertionError(f"T2 3D separable equivalence failed: {b3}")
    if b3["propagator_unitarity_err"] >= 1e-10:
        raise AssertionError(f"T2 3D propagator non-unitary: {b3['propagator_unitarity_err']}")

    # --- Theorem 3 checks ---
    if t3.get("schema") != "pc1562-t3/1":
        raise AssertionError("Bad T3 schema")
    for mat in ("Si", "C", "3C-SiC"):
        c = t3["crystals"][mat]
        if not c["converged"]:
            raise AssertionError(f"T3 SCF not converged for {mat}")
        if abs(c["n_el_check"] - c["n_el"]) >= 1e-5:
            raise AssertionError(f"T3 charge conservation violated for {mat}: {c['n_el_check']} vs {c['n_el']}")
        if c["Eg_Gamma_eV"] <= 0.5 or c["vbw_eV"] <= 5.0:
            raise AssertionError(f"T3 unphysical bands for {mat}: Eg_G={c['Eg_Gamma_eV']}, VBW={c['vbw_eV']}")
    si = t3["crystals"]["Si"]
    cc = t3["crystals"]["C"]
    sic = t3["crystals"]["3C-SiC"]
    # Physical LDA ordering: indirect E_g(Si) < E_g(3C-SiC) < E_g(C); direct Gamma E_g(Si) < E_g(C) < E_g(3C-SiC)
    if not (si["Eg_Gamma_to_Delta_eV"] < sic["Eg_Gamma_to_Delta_eV"] < cc["Eg_Gamma_to_Delta_eV"]):
        raise AssertionError("T3 LDA indirect gap ordering Si < 3C-SiC < C violated")
    if not (si["Eg_Gamma_eV"] < cc["Eg_Gamma_eV"] < sic["Eg_Gamma_eV"]):
        raise AssertionError("T3 LDA direct Gamma gap ordering Si < C < 3C-SiC violated")
    if abs(si["Eg_Gamma_eV"] - t3["ablation_hgh98_si"]["Eg_Gamma_eV"]) >= 0.25:
        raise AssertionError("T3 GTH96 vs HGH98 Si direct gap diverged")
    # Printed minus sign ablation must break Si gap substantially
    if abs(si["Eg_Gamma_to_Delta_eV"] - t3["ablation_p_sign_minus1"]["Eg_Gamma_to_Delta_eV"]) <= 0.1:
        raise AssertionError("T3 p_sign=-1 ablation unexpectedly matched p_sign=+1")

    # --- Theorem 4 checks ---
    if t4.get("schema") != "pc1562-t4/1":
        raise AssertionError("Bad T4 schema")
    for rec in t4["si_111_field_sweep"]:
        u_lim = 5e-9 if rec["F_v_ang"] <= 1.0 else 1e-12
        if rec["uni_err_a"] >= u_lim or rec["uni_err_b"] >= u_lim:
            raise AssertionError(f"T4 Si[111] non-unitary U at F={rec['F_v_ang']}: {rec['uni_err_a']:.2e}, {rec['uni_err_b']:.2e}")
        for p in rec["poles"]:
            _check_finite(p["Er_eV"], "p.Er_eV")
            _check_finite(p["Gamma_eV"], "p.Gamma_eV")
            if p["Gamma_eV"] < -1e-9 or p["abs_lam"] > 1.0 + 1e-10:
                raise AssertionError(f"T4 non-contractive pole at F={rec['F_v_ang']}: {p}")
    # Must have stable poles across the majority of Si field sweep points
    n_si_with_poles = sum(1 for r in t4["si_111_field_sweep"] if r["n_stable"] >= 1)
    if n_si_with_poles < 5:
        raise AssertionError(f"T4 too few Si[111] field points with stable poles: {n_si_with_poles}")
    # Centrosymmetric Si [+111] vs [-1,-1,-1]: identical Gamma and exact Fd-3m non-symmorphic shift +0.25*hw_B!
    si_p = t4["si_anisotropy_1p5_V_ang"]["111"]
    si_m = t4["si_inversion_check_minus111"]
    if si_p["poles"] and si_m["poles"]:
        gp, gm = si_p["poles"][0]["Gamma_eV"], si_m["poles"][0]["Gamma_eV"]
        if abs(gp - gm) / max(gp, gm, 1e-9) >= 1e-3:
            raise AssertionError(f"T4 inversion symmetry broken in centrosymmetric Si: {gp} vs {gm}")
        hw_si = si_p["hw_B_eV"]
        dEr_inv = (si_m["poles"][0]["Er_eV"] - si_p["poles"][0]["Er_eV"] - 0.25 * hw_si)
        dEr_inv -= hw_si * round(dEr_inv / hw_si)
        if abs(dEr_inv) >= 1e-3:
            raise AssertionError(f"T4 Fd-3m inversion-center shift violated: {dEr_inv}")
    # 3D multi-channel S-matrix unitarity check
    s3v = t4["smatrix_3d_si111_verification"]
    if s3v["max_unitarity_err"] >= 1e-10:
        raise AssertionError(f"T4 3D S-matrix unitarity violated: {s3v['max_unitarity_err']}")

    # --- Theorem 5 checks ---
    if t5.get("schema") != "pc1562-t5/1":
        raise AssertionError("Bad T5 schema")
    rt = t5["realtime_decay_1d"]
    if rt["rel_diff"] >= 0.05:
        raise AssertionError(f"T5 real-time decay mismatch vs B_N pole: {rt['rel_diff']}")
    for row in t5["si_111_lifetimes_arb80"]:
        if row["Gamma_eV"] <= 0.0:
            raise AssertionError("T5 non-positive Gamma in lifetime table")

    # --- Audit checks ---
    if audit.get("schema") != "pc1562-audit/1":
        raise AssertionError("Bad audit schema")
    if audit["n_checked_by_calculation"] != len(audit["checked_by_calculation"]):
        raise AssertionError("Audit checked count mismatch")
    if audit["n_flagged"] != sum(1 for c in audit["checked_by_calculation"] if c["flagged"]):
        raise AssertionError("Audit flagged count mismatch")
    if audit["n_flagged"] < 2:
        raise AssertionError("Audit expected >= 2 programmatically flagged primary-source discrepancies")

    # --- C++17 cross-check ---
    if cpp.get("schema") != "pc1562-cpp/1":
        raise AssertionError("Bad C++ schema")
    cpp_limits = {
        "T1_max_err": 1e-12,
        "T2_U_unitarity_err": 1e-12,
        "T2_S1D_unitarity_err": 1e-12,
        "T2_pole_diff": 1e-10,
        "T2_eig_res": 1e-10,
        "T3_hermiticity_err": 1e-12,
        "T3_vbm_diff_eV": 1e-8,
        "T3_eig_res": 1e-10,
        "T4_U_unitarity_err": 1e-10,
        "T4_S3D_unitarity_err": 1e-10,
        "T4_pole_diff": 1e-9,
        "T4_eig_res": 1e-9,
        "T5_lifetime_rel_err": 1e-12,
    }
    for k, lim in cpp_limits.items():
        val = float(cpp[k])
        _check_finite(val, f"cpp.{k}")
        if val >= lim:
            raise AssertionError(f"C++17 check {k}={val:.3e} >= {lim:.1e}")

    # Optionally recompile & rerun C++17 live
    if run_cpp_live:
        assert repo is not None
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "ws3d_cc"
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                 str(repo / "cpp/ws3d_crosscheck.cpp"), "-o", str(exe)],
                check=True,
                cwd=str(repo),
            )
            out_txt = subprocess.run([str(exe)], check=True, cwd=str(repo), capture_output=True, text=True).stdout
            cpp_live = json.loads(out_txt)
            for k, lim in cpp_limits.items():
                if float(cpp_live[k]) >= lim:
                    raise AssertionError(f"Live C++17 check {k}={cpp_live[k]} >= {lim}")

    n_manifest = 0
    if check_manifest_flag:
        assert repo is not None
        n_manifest = verify_manifest(repo)

    return {
        "T1_dirac_err": float(t1["teter_pade_dirac_err_upper"]),
        "T2_1D_S_uni_err": float(b1["smatrix_max_unitarity_err"]),
        "T2_CAP_dGam_rel": float(cap["dGam_rel_vs_BN"]),
        "T2_2D_sep_dGam": float(b2["eps0_sep_dGam"]),
        "T2_3D_sep_dGam_eV": float(b3["dGam_eV"]),
        "T2_3D_S_uni_err": float(b3["smatrix_3d_unitarity_err"]),
        "T3_Si_Eg_Gamma_eV": float(si["Eg_Gamma_eV"]),
        "T3_Si_Eg_ind_eV": float(si["Eg_Gamma_to_Delta_eV"]),
        "T3_C_Eg_Gamma_eV": float(cc["Eg_Gamma_eV"]),
        "T3_C_Eg_ind_eV": float(cc["Eg_Gamma_to_Delta_eV"]),
        "T3_SiC_Eg_Gamma_eV": float(sic["Eg_Gamma_eV"]),
        "T4_Si_field_points_with_poles": int(n_si_with_poles),
        "T4_3D_S_uni_err": float(s3v["max_unitarity_err"]),
        "T5_realtime_rel_diff": float(rt["rel_diff"]),
        "audit_checked": int(audit["n_checked_by_calculation"]),
        "audit_flagged": int(audit["n_flagged"]),
        "audit_manual": int(audit["n_manual_reading_only"]),
        "cpp_T1_max_err": float(cpp["T1_max_err"]),
        "cpp_T2_pole_diff": float(cpp["T2_pole_diff"]),
        "cpp_T3_vbm_diff_eV": float(cpp["T3_vbm_diff_eV"]),
        "cpp_T4_S3D_unitarity_err": float(cpp["T4_S3D_unitarity_err"]),
        "cpp_T4_pole_diff": float(cpp["T4_pole_diff"]),
        "manifest_files": int(n_manifest),
    }


def main() -> None:
    repo = Path(".").resolve()
    t1 = json.loads((repo / "data/results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((repo / "data/results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((repo / "data/results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((repo / "data/results_t4.json").read_text(encoding="utf-8"))
    t5 = json.loads((repo / "data/results_t5.json").read_text(encoding="utf-8"))
    audit = json.loads((repo / "data/audit_report.json").read_text(encoding="utf-8"))
    cpp = json.loads((repo / "data/cpp_results.json").read_text(encoding="utf-8"))
    run_cpp = os.environ.get("PC1562_SKIP_LIVE_CPP", "0") != "1"
    summary = verify_bundle(t1, t2, t3, t4, t5, audit, cpp, check_manifest_flag=True, run_cpp_live=run_cpp, repo=repo)
    print("PC-1562 VERIFICATION PASSED")
    for k in sorted(summary):
        print(f"  {k}: {summary[k]}")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
