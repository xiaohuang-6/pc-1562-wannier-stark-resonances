# PC-1562: Ab Initio Complex-Energy Wannier–Stark Resonances in Bulk Crystalline Solids

First-principles (frozen-ground-state Kohn–Sham LDA) multi-channel 3D Floquet–Bloch scattering-matrix ($S$-matrix) computation of complex-energy Wannier–Stark resonances $\mathcal{E}_\alpha(\mathbf{k}_\perp) = E_\alpha(\mathbf{k}_\perp) - \frac{i}{2}\Gamma_\alpha(\mathbf{k}_\perp)$ for three real 3D bulk crystals: **silicon** ($\mathrm{Si}$, diamond cubic $Fd\bar{3}m$), **diamond** ($\mathrm{C}$, diamond cubic $Fd\bar{3}m$), and polar **cubic silicon carbide** ($\text{3C-SiC}$, zincblende $F\bar{4}3m$).

**Scope:** Substantial **partial result** on [PC-1562](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1562) (`PC-001562`, posed in Kruchinin, Krausz, and Yakovlev, *Rev. Mod. Phys.* **90**, 021002 (2018), [`arXiv:1712.05685v2`](https://arxiv.org/abs/1712.05685)). All primary electronic potentials are parameter-free *ab initio* self-consistent Kohn–Sham LDA potentials built from Goedecker–Teter–Hutter (GTH96) Table 5 norm-conserving pseudopotentials and the Teter–Padé Ceperley–Alder exchange–correlation functional. Remaining gaps to a full many-body breakdown theory—frozen $V_{\mathrm{KS}}[n_0]$ (no field-induced self-consistent density redistribution), LDA band-gap underestimation vs. GW/experiment, fixed macroscopic internal field $F_{\mathrm{int}} = F_{\mathrm{ext}}/\varepsilon_\infty$, neglected electron–phonon scattering and excitonic attraction, and finite momentum-truncation sensitivity—are documented explicitly in [proof.md](proof.md).

## Contents

- [proof.md](proof.md): Complete derivations, theorems, numerical tables, convergence studies, literature audit, and scope limitations.
- [sources.md](sources.md): Primary sources inspected directly (PDFs, arXiv preprints, Crossref/OpenAlex metadata).
- [log.md](log.md): Chronological research log documenting caught primary-source discrepancies and implementation fixes.
- `scripts/ws_core.py`: Core GTH96/HGH98 dual-space Gaussian pseudopotential, Teter–Padé LDA xc, plane-wave Kohn–Sham SCF, FCC coset decomposition, and 1D/3D Floquet–Bloch $S$-matrix library.
- `scripts/prove_theorem_1.py` $\to$ `data/results_t1.json`: Symbolic (`SymPy 1.14.0`) and 80-dps outward-rounded Arb (`python-flint 0.9.0`) proofs.
- `scripts/compute_t2_benchmarks.py` $\to$ `data/results_t2.json`: 1D GKK02, explicit unitary $S_N(E)$, Wigner–Smith time delay, independent 4th-order finite-difference CAP, 2D GKK01 Kronecker separability, and 3D separable FCC equivalence.
- `scripts/compute_t3_dft.py` $\to$ `data/results_t3.json`, `data/ks_potentials.json`: Self-consistent KS-LDA ground states for `Si`, `C`, `3C-SiC`, `Si_HGH98`, plus `p_sign=-1` and local-only ablations.
- `scripts/compute_t4_ws3d.py` $\to$ `data/results_t4.json`: 3D multi-channel nonlocal Floquet–Bloch $S$-matrix poles, $\kappa_\parallel$-invariance filtering, convergence sweeps, field sweeps, transverse BZ dispersion, anisotropy, polar nonreciprocity, and 3D Wigner–Smith check.
- `scripts/compute_t5_validation.py` $\to$ `data/results_t5.json`: Independent real-time wavepacket survival-probability decay check, Kane–Zener/scissors comparison, dielectric field mapping, and 80-dps Arb lifetime bounds.
- `scripts/audit_literature.py` $\to$ `data/audit_report.json`: Dynamic primary-source printed-PDF audit (`11` calculated checks with `5` programmatically flagged discrepancies + `14` manual reading entries).
- `cpp/ws3d_crosscheck.cpp` $\to$ `data/cpp_results.json`: Zero-dependency ISO C++17 (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`) independent cross-check of Theorems 1–5 including Padé[6,6] matrix exponential, 3D KS Hamiltonians, 3D nonlocal propagator, and unitary 3D $S_N(E)$.
- [verify.py](verify.py), [verify.sh](verify.sh), [tamper_test.py](tamper_test.py): Independent verification harness, SHA-256 manifest audit, `28/28` adversarial tamper tests, and `-O` / `PYTHONOPTIMIZE=1` refusal.
- `trace/events.jsonl`: Redacted `pc-trace/1` provenance log of the research process.
- `manifest.json`, `check_output.txt`, `summary.json`: Pinned SHA-256 manifest and verified deterministic output.

## Reproducing

```bash
bash verify.sh            # Verifies all JSON certificates, manifest SHA-256, and live C++17 cross-check
python3 -B tamper_test.py # Runs 28 adversarial math/code/manifest/Python-flag tamper tests
```

Full regeneration from scratch runs `scripts/prove_theorem_1.py`, `scripts/compute_t2_benchmarks.py`, `scripts/compute_t3_dft.py`, `scripts/compute_t4_ws3d.py`, `scripts/compute_t5_validation.py`, and `scripts/audit_literature.py`, compiles `cpp/ws3d_crosscheck.cpp` with `-std=c++17 -O2 -Wall -Wextra -Werror`, and executes `verify.sh`.

## Key Results Summary

- **KS-LDA band gaps (GTH96, verified to `3.16e-15` in C++17):** `Si` ($E_g^\Gamma = 2.5487\,\mathrm{eV}$, $E_g^{\mathrm{ind}} = 0.5176\,\mathrm{eV}$, $\mathrm{VBW} = 11.9316\,\mathrm{eV}$), `C` ($E_g^\Gamma = 5.5339\,\mathrm{eV}$, $E_g^{\mathrm{ind}} = 4.0543\,\mathrm{eV}$, $\mathrm{VBW} = 21.3809\,\mathrm{eV}$), `3C-SiC` ($E_g^\Gamma = 6.2736\,\mathrm{eV}$, $E_g^{\mathrm{ind}} = 1.3243\,\mathrm{eV}$, $\mathrm{VBW} = 15.3490\,\mathrm{eV}$).
- **Strong-field complex WS resonances at $F_{\mathrm{int}} = 1.50\,\mathrm{V/\AA}$ along `[111]`:**
  - `Si`: $\Gamma_0(\bar{\Gamma}) = 6.711\times 10^{-3}\,\mathrm{eV}$ ($\tau_0 = 98.1\,\mathrm{fs}$); transverse BZ dispersion spans $6.71\times 10^{-3}$ to $5.02\times 10^{-2}\,\mathrm{eV}$ ($7.48\times$); centrosymmetric `Si[-1-1-1]` matches `Gamma` to $0.01\%$ and shifts $E_r$ by the exact $Fd\bar{3}m$ non-symmorphic offset $+0.25\,\hbar\omega_B$ to $6\,\mu\mathrm{eV}$.
  - `3C-SiC`: $\Gamma_0([111]) = 2.808\times 10^{-4}\,\mathrm{eV}$ ($24\times$ below `Si`), with polar nonreciprocity reaching $3.34\times$ at $F_{\mathrm{int}} = 2.50\,\mathrm{V/\AA}$ (`+111`: $6.213\times 10^{-4}\,\mathrm{eV}$ vs `-111`: $2.077\times 10^{-3}\,\mathrm{eV}$).
  - `C` (diamond): $\Gamma_0([111]) = 4.234\times 10^{-5}\,\mathrm{eV}$ ($\tau_0 = 15.5\,\mathrm{ps}$, $159\times$ below `Si`).
- **Primary-source printed-PDF audit:** Flags `5/11` calculated checks including the `(-1)^l` sign typo in HGH98 Eq. (6) (and `-` in GTH96 Eq. (8)), catastrophic `Si` bandwidth collapse ($11.93 \to 0.11\,\mathrm{eV}$) under that printed sign, the unlabeled direct `7.4 eV` diamond gap in RMP 90, 021002 Table II, and the inverted sign convention in GTH96 Table 7 (`mtrl-th/9512004v1`, p. 15).

## License

Text and data are licensed under CC BY 4.0; code is licensed under Apache-2.0.
