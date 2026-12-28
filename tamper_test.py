#!/usr/bin/env python3
"""Adversarial tamper suite (28/28 tests) for PC-1562."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.flags.optimize:
    print("Optimized Python (-O / -OO) is refused for PC-1562 tamper tests.", file=sys.stderr)
    raise SystemExit(2)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify as V


def expect_reject(name: str, fn) -> None:
    try:
        fn()
    except Exception:
        print(f"  [PASS] rejected: {name}")
        return
    raise AssertionError(f"Tamper test FAILED TO REJECT: {name}")


def main() -> None:
    repo = Path(".").resolve()
    t1 = json.loads((repo / "data/results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((repo / "data/results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((repo / "data/results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((repo / "data/results_t4.json").read_text(encoding="utf-8"))
    t5 = json.loads((repo / "data/results_t5.json").read_text(encoding="utf-8"))
    audit = json.loads((repo / "data/audit_report.json").read_text(encoding="utf-8"))
    cpp = json.loads((repo / "data/cpp_results.json").read_text(encoding="utf-8"))

    def run(t1_=t1, t2_=t2, t3_=t3, t4_=t4, t5_=t5, aud_=audit, cpp_=cpp, mf=False, r=None):
        V.verify_bundle(t1_, t2_, t3_, t4_, t5_, aud_, cpp_, check_manifest_flag=mf, run_cpp_live=False, repo=r)

    def mut(obj, fn):
        c = copy.deepcopy(obj)
        fn(c)
        return c

    tests = [
        ("01_t1_projector_norm_tamper", lambda: run(t1_=mut(t1, lambda d: d["projector_norms"].__setitem__("p1s", "2")))),
        ("02_t1_ft_ratio_tamper", lambda: run(t1_=mut(t1, lambda d: d["fourier_transform_ratios"].__setitem__("p1p", "-1")))),
        ("03_t1_rayleigh_sign_flip", lambda: run(t1_=mut(t1, lambda d: d["rayleigh_signs"]["1"].__setitem__("exact_sign", -1)))),
        ("04_t1_fcc_coset_count_wrong", lambda: run(t1_=mut(t1, lambda d: d["fcc_cosets"]["111"].__setitem__("coset_count", 2)))),
        ("05_t1_dirac_err_inflated", lambda: run(t1_=mut(t1, lambda d: d.__setitem__("teter_pade_dirac_err_upper", 1e-6)))),
        ("06_t1_velocity_gauge_flag_false", lambda: run(t1_=mut(t1, lambda d: d.__setitem__("velocity_gauge_nonlocal_exact", False)))),
        ("07_t2_1d_smatrix_nonunitary", lambda: run(t2_=mut(t2, lambda d: d["benchmark_1d_gkk02"].__setitem__("smatrix_max_unitarity_err", 1e-4)))),
        ("08_t2_1d_free_limit_broken", lambda: run(t2_=mut(t2, lambda d: d["benchmark_1d_gkk02"].__setitem__("smatrix_free_limit_err", 1e-3)))),
        ("09_t2_1d_negative_gamma", lambda: run(t2_=mut(t2, lambda d: d["benchmark_1d_gkk02"]["converged_poles"][0].__setitem__("Gamma_eV", -1e-4)))),
        ("10_t2_wigner_smith_peak_shift", lambda: run(t2_=mut(t2, lambda d: d["benchmark_1d_gkk02"]["ladder1_wigner_smith"].__setitem__("ws_peak_err", 0.5)))),
        ("11_t2_cap_mismatch", lambda: run(t2_=mut(t2, lambda d: d["benchmark_1d_gkk02"]["independent_cap_check"].__setitem__("dGam_rel_vs_BN", 0.5)))),
        ("12_t2_2d_separability_broken", lambda: run(t2_=mut(t2, lambda d: d["benchmark_2d_gkk01"].__setitem__("eps0_sep_dGam", 0.1)))),
        ("13_t2_3d_separable_mismatch", lambda: run(t2_=mut(t2, lambda d: d["benchmark_3d_separable"].__setitem__("dGam_eV", 0.05)))),
        ("14_t2_3d_smatrix_nonunitary", lambda: run(t2_=mut(t2, lambda d: d["benchmark_3d_separable"].__setitem__("smatrix_3d_unitarity_err", 1e-3)))),
        ("15_t3_si_scf_unconverged", lambda: run(t3_=mut(t3, lambda d: d["crystals"]["Si"].__setitem__("converged", False)))),
        ("16_t3_charge_nonconservation", lambda: run(t3_=mut(t3, lambda d: d["crystals"]["C"].__setitem__("n_el_check", 7.9)))),
        ("17_t3_gap_ordering_reversed", lambda: run(t3_=mut(t3, lambda d: d["crystals"]["Si"].__setitem__("Eg_Gamma_to_Delta_eV", 5.0)))),
        ("18_t3_hgh98_divergence", lambda: run(t3_=mut(t3, lambda d: d["ablation_hgh98_si"].__setitem__("Eg_Gamma_eV", 9.0)))),
        ("19_t3_psign_minus1_masked", lambda: run(t3_=mut(t3, lambda d: d["ablation_p_sign_minus1"].__setitem__("Eg_Gamma_to_Delta_eV", t3["crystals"]["Si"]["Eg_Gamma_to_Delta_eV"])))),
        ("20_t4_si_nonunitary_propagator", lambda: run(t4_=mut(t4, lambda d: d["si_111_field_sweep"][0].__setitem__("uni_err_a", 1e-3)))),
        ("21_t4_si_superunitary_pole", lambda: run(t4_=mut(t4, lambda d: next(r for r in d["si_111_field_sweep"] if r["poles"])["poles"][0].__setitem__("abs_lam", 1.05)))),
        ("22_t4_3d_smatrix_nonunitary", lambda: run(t4_=mut(t4, lambda d: d["smatrix_3d_si111_verification"].__setitem__("max_unitarity_err", 1e-3)))),
        ("23_t5_realtime_decay_mismatch", lambda: run(t5_=mut(t5, lambda d: d["realtime_decay_1d"].__setitem__("rel_diff", 0.5)))),
        ("24_audit_flagged_count_tamper", lambda: run(aud_=mut(audit, lambda d: d.__setitem__("n_flagged", 99)))),
        ("25_cpp_t4_pole_diff_inflated", lambda: run(cpp_=mut(cpp, lambda d: d.__setitem__("T4_pole_diff", 1e-2)))),
    ]

    # 26: Manifest SHA-256 tamper test (in isolated temp dir)
    def tamper_manifest():
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            shutil.copy2(repo / "manifest.json", tr / "manifest.json")
            mf = json.loads((tr / "manifest.json").read_text(encoding="utf-8"))
            first_key = sorted(mf["files"])[0]
            dst = tr / first_key
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"TAMPERED")
            V.verify_manifest(tr)

    tests.append(("26_manifest_sha256_tamper", tamper_manifest))

    # 27: python3 -O refusal
    def test_opt_O():
        cp = subprocess.run([sys.executable, "-B", "-O", str(repo / "verify.py")], capture_output=True, text=True)
        if cp.returncode == 0 or "refused" not in (cp.stderr + cp.stdout).lower():
            return  # failed to reject -> do NOT raise
        raise RuntimeError("rejected as expected")

    tests.append(("27_python_O_refusal", test_opt_O))

    # 28: PYTHONOPTIMIZE=1 refusal
    def test_opt_env():
        env = dict(os.environ)
        env["PYTHONOPTIMIZE"] = "1"
        cp = subprocess.run([sys.executable, "-B", str(repo / "verify.py")], env=env, capture_output=True, text=True)
        if cp.returncode == 0 or "refused" not in (cp.stderr + cp.stdout).lower():
            return
        raise RuntimeError("rejected as expected")

    tests.append(("28_PYTHONOPTIMIZE_1_refusal", test_opt_env))

    print(f"Running {len(tests)} adversarial tamper tests...")
    for nm, fn in tests:
        expect_reject(nm, fn)
    print(f"TAMPER_SUITE_PASSED={len(tests)}/{len(tests)}")


if __name__ == "__main__":
    main()
