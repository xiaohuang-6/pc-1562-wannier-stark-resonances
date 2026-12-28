# Research & Debugging Log — PC-1562

Chronological record of findings, caught errors, fixes, and verification milestones. Exact provenance events are archived in `trace/events.jsonl` (`pc-trace/1`).

## 1. Collision Check & Literature Audit
- Queried `OpenRSI-Foundation/physics-commons` via both GraphQL and REST `search/issues` (`per_page=100`): zero hits for `"PC-1562"`, `"PC-001562"`, and `"1712.05685"`; the single hit for `"Wannier-Stark"` (`#11548`) belongs to unrelated problem `PC-371` (`acc=0, active=0` exact collision confirmed).
- Initial guessed arXiv identifiers `cond-mat/9512122`, `cond-mat/9805018`, and `cond-mat/0202290` resolved to unrelated papers (liquid metal surface melting, Au/K-Rb mixtures). All three were immediately deleted upon reading their titles/abstracts and replaced with OpenAlex-resolved identifiers: `mtrl-th/9512004` (GTH96), `cond-mat/9803286` (HGH98), `physics/0010060` (GKK01), `cond-mat/0205633` (SIV02), `cond-mat/0309259` (SIV04), and `1503.01870` (LP15).
- Audited post-2018 literature through late 2026 (`arXiv:2104.08971`, `arXiv:2401.17368`, `doi:10.1103/PhysRevB.111.014313`, `arXiv:2606.26444`, `arXiv:2610.38630`). None compute static-field complex-energy Wannier–Stark S-matrix poles for real 3D bulk crystals.

## 2. Primary-Source Sign & Indexing Bugs Caught Prior to Production
- **HGH98 Eq. (6) `(-1)^l` & GTH96 Eq. (8) minus sign:** Visual inspection of rendered PDF pages revealed a printed `(-1)^l` prefactor in HGH98 Eq. (6) and a `-` sign before the `l=1` term in GTH96 Eq. (8). Exact Rayleigh expansion yields `(-i)^l (+i)^l = +1` for all `l` (so repulsive `p`-core projectors remain positive). Flagged programmatically in `AUD-01` and tested by the `p_sign=-1` Si ablation in Theorem 3 (`AUD-02`).
- **GKK02 Eq. (2.18) vs Fig. 2.2 MATLAB snippet:** Visual inspection of `quant-ph/0111132v2` p. 19 showed `p = -hbar*([-NN:NN]' + kappa)` and `B = [z' 0; U z]` (`12 x 12` for `N=11`), reversing the sign of `p` so row 1 corresponds to incoming `k -> +inf` and dropping row `N` (`k -> -inf`). Reconciled explicitly with the momentum-shift convention `e^{-i G_par x_par} |n> = |n-1>` in `ws_core.py` and audited in `AUD-09`.
- **RMP 90, 021002 Table II Diamond gap:** Rendered p. 13 lists `E_g = 7.4 eV` for diamond `C` without specifying "direct"; fundamental indirect gap is `5.47 eV` (flagged in `AUD-03`).

## 3. Implementation & Performance Fixes
- Removed cached per-$k$ nonlocal matrix list `Vnl_list` from `build_ks_state()` in `scripts/ws_core.py` to keep peak RAM far below the `1905M` Slurm shared-node limit (~800 MB -> < 80 MB).
- Reused converged production DFT states inside the `Ecut` convergence loop in `scripts/compute_t3_dft.py` (halving SCF runtime).
- Guarded `tamper_test.py` test `21_t4_si_superunitary_pole` with `next(r for r in ... if r["poles"])` instead of blindly indexing `[0]`.
- Verified `cpp/ws3d_crosscheck.cpp` syntax cleanly under `g++ -std=c++17 -O2 -Wall -Wextra -Werror`.

## 4. First Full Compute Run & Caught Bugs / Discoveries
- **Theorem 3 (ab initio KS-LDA DFT) succeeded & cross-checked to `3.16e-15` in C++17:** `Si` (`Eg_G = 2.5487 eV`, `Eg_ind = 0.5176 eV`, `VBW = 11.9316 eV`), `C` (`Eg_G = 5.5339 eV`, `Eg_ind = 4.0543 eV`, `VBW = 21.3809 eV`), `3C-SiC` (`Eg_G = 6.2736 eV`, `Eg_ind = 1.3243 eV`, `VBW = 15.3490 eV`). `HGH98` scalar-relativistic `Si` matches `GTH96` within `4.2 meV` at Gamma (`2.5445 eV`). Printed minus-sign ablation (`p_sign=-1`) collapses `Si` `VBW` from `11.93` to `0.11 eV` (`Eg_G = 0.024 eV`); local-only (`V_nl=0`) produces an unphysical metal (`Eg_ind = -1.86 eV`, `VBW = 70.92 eV`). C++17 independently confirmed `T3_hermiticity_err = 9.31e-17`, `T3_vbm_diff_eV = 2.43e-12 eV`, `T3_eig_res = 3.16e-15`.
- **GTH96 Table 7 sign-inversion discovery (`AUD-06`, `AUD-07`):** Comparing Teter–Padé minus Perdew–Zunger against `arXiv:mtrl-th/9512004v1` Table 7 (p. 15) revealed matching magnitudes (`~0.04 Ha` at `r_s=0.01`, `~0.4–0.8 mHa` at `r_s=0.10–2.00`) with inverted signs, consistent with `best - Pade` / `best - PZ` rather than the printed column headings `Pade - best` / `PZ - best`.
- **Bug fixes prior to v2 compute:**
  1. `ws_core.py` `build_1d_gkk_propagator`: replaced midpoint kinetic phase with exact analytic step integral `(p0^3 - p1^3)/(6 hbar F)`, eliminating the `0.0256` free-limit S-matrix error.
  2. `compute_t2_benchmarks.py`: raised CAP grid `nx = 320 -> 500` (`eta=0.002`, `x_min=-14*pi`) to tighten `CAP_dGam_rel`; fixed 2D GKK01 anti-diagonal truncation ghost by checking exact Kronecker equivalence `B_2D(eps=0) == B_1D kron B_1D` and applying `(kx, ky)`-shift filtering at `eps=1`; deepened 3D separable potential (`V0=0.20 Ha, F=0.8 V/Ang, Eperp_cut=3.2 Ha, Npar=6, jmax=32`).
  3. `compute_t4_ws3d.py`: upgraded production 3D Floquet–Bloch runs from `Npar=4, jmax=16` to `Npar=6, jmax=24` (with convergence sweep up to `Npar=7, jmax=32, Eperp_cut=2.6 Ha`), after `Npar=4` showed a narrow-pole mode switch at `+1.101 eV` vs converged `-1.275 eV`. Upgraded 3D Wigner–Smith check to target an isolated stable pole (`Gamma in [1e-3, 0.08] eV`) with parabolic peak refinement.
  4. `cpp/ws3d_crosscheck.cpp`: fixed `extract_double_after` to skip leading `"` before `[` for `flint.arb.str()` intervals (fixing `T1` and `T5` parsing); fixed `T2`/`T4` JSON parsing to seek from `{` because `sort_keys=True` places `"lam_im"` before `"lam_re"`; matched `T2` exact Strang kinetic phase so `T2` pole agreement reaches machine precision.
- **Final v2 polish & precision milestones:**
  1. Switched 1D CAP Laplacian from 2nd-order to 4th-order finite differences (`nx=600`, `x_c=-8*pi`, `eta=0.001`), eliminating the `O(dx^2)` dispersion error in the WKB tunneling exponent and dropping `CAP_dGam_rel` from `10.01%` to `1.34%`.
  2. Verified exact Kronecker equivalence `B_2D(eps=0) == B_1D kron B_1D` (`6.01e-14`, `eps0_sep_dGam = 1.25e-15`, `eps0_sep_dEr = 2.78e-17`) and `B_3D[c=0] == U_perp kron B_1D` (`1.92e-12`, `dEr = 3.14e-14 eV`, `dGam = 1.15e-15 eV`).
  3. Corrected `verify.py` direct-gap ordering assertion to match actual DFT-LDA physics (`indirect: Si < 3C-SiC < C`; `direct Gamma: Si (2.55) < C (5.53) < 3C-SiC (6.27)`).
  4. Verified non-symmorphic `Fd-3m` inversion symmetry in centrosymmetric `Si`: `+111` vs `-111` match `Gamma` to `0.01%` and shift `E_r` by exact `+0.25 * hbar * omega_B` to `6 ueV`.
  5. Zero-dependency ISO C++17 cross-check achieved `T1=8.88e-16`, `T2_pole=4.66e-15`, `T3_eig_res=3.16e-15`, `T4_S3D_uni=1.57e-12`, `T4_pole=3.37e-14`, `T5=0`.
- **Gate & remote verification:** Executing manifest build, double-run byte-identical `verify.sh`, `28/28` adversarial tamper tests, `-O`/`PYTHONOPTIMIZE=1` refusal, leak scan, and fresh remote `clean-clone` verification (scheduler IDs kept outside the repository).
