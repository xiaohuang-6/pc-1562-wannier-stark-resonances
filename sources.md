# Primary Sources for PC-1562

Every source listed below was opened directly (full PDF text/rendered pages, arXiv API, or Crossref/OpenAlex metadata as indicated). No third-party PDFs or `.tex` sources are redistributed in this repository.

## Problem Card Source

1. **Kruchinin, S. Yu., Krausz, F., and Yakovlev, V. S.** (2018), *Colloquium: Strong-field Phenomena in Periodic Systems*, Rev. Mod. Phys. **90**, 021002; [arXiv:1712.05685v2](https://arxiv.org/abs/1712.05685).
   - Inspected: v2 PDF text + rendered pp. 9–13 (Sec. II.C Eqs. (28)–(33), Fig. 5–7, Table II, Eq. (51)).
   - Exact problem pose (p. 9): states that *ab initio* calculations of Wannier–Stark resonances had so far been reported only for artificial periodic structures and model potentials rather than real solids.

## Pseudopotential & Exchange-Correlation Foundations

2. **Goedecker, S., Teter, M., and Hutter, J.** (1996), *Separable dual-space Gaussian pseudopotentials*, Phys. Rev. B **54**, 1703; [arXiv:mtrl-th/9512004v1](https://arxiv.org/abs/mtrl-th/9512004).
   - Inspected: v1 PDF text + rendered pp. 2–4, 12 (Table 5: LDA parameters for `Si` and `C`), 14 (Appendix: Teter–Padé LDA xc), and 15 (Table 7).
   - Audit finding: Eq. (8) prints a minus sign in front of the $p$-channel nonlocal term; exact Rayleigh expansion gives $(-i)^l (+i)^l = +1$.
3. **Hartwigsen, C., Goedecker, S., and Hutter, J.** (1998), *Relativistic separable dual-space Gaussian pseudopotentials from H to Rn*, Phys. Rev. B **58**, 3641; [arXiv:cond-mat/9803286](https://arxiv.org/abs/cond-mat/9803286).
   - Inspected: PDF text + rendered pp. 2–3, 5 (Eqs. (20)–(31)), 7–8 (Table I: scalar-relativistic `Si` LDA parameters).
   - Audit finding: Eq. (6) prints $(-1)^l$ in front of the nonlocal sum; exact Rayleigh expansion gives $+1$ (flagged in `AUD-01` and tested quantitatively in `AUD-02`).

## Floquet–Bloch S-Matrix & Wannier–Stark Literature

4. **Glück, M., Kolovsky, A. R., and Korsch, H. J.** (2002), *Wannier–Stark resonances in optical and semiconductor superlattices*, Phys. Rep. **366**, 103–182; [arXiv:quant-ph/0111132v2](https://arxiv.org/abs/quant-ph/0111132).
   - Inspected: v2 PDF text + rendered p. 19 (Fig. 2.2 MATLAB snippet, Eqs. (2.17)–(2.34)) and p. 69 (noting 2D/3D extensions were largely open).
5. **Glück, M., Keck, F., Kolovsky, A. R., and Korsch, H. J.** (2001), *Wannier–Stark states of a quantum particle in 2D lattices*, Phys. Rev. Lett. **86**, 3116; [arXiv:physics/0010060v2](https://arxiv.org/abs/physics/0010060).
   - Inspected: v2 PDF text (Eqs. (1)–(15), Fig. 3–4). First 2D extension for a model cosine optical lattice.
6. **Souza, I., Íñiguez, J., and Vanderbilt, D.** (2002), *First-Principles Approach to Insulators in Finite Electric Fields*, Phys. Rev. Lett. **89**, 117602; [arXiv:cond-mat/0205633](https://arxiv.org/abs/cond-mat/0205633).
   - Inspected: PDF text. Berry-phase electric enthalpy functional yielding metastable real-polarization states on finite $k$-grids, not complex-energy S-matrix poles.
7. **Souza, I., Íñiguez, J., and Vanderbilt, D.** (2004), *Dynamics of Berry-phase polarization in time-dependent electric fields*, Phys. Rev. B **69**, 085106; [arXiv:cond-mat/0309259](https://arxiv.org/abs/cond-mat/0309259).
   - Inspected: PDF text.
8. **Lee, W.-R., and Park, K.** (2015), *Direct manifestation of topological order in the winding number of the Wannier–Stark ladder*, Phys. Rev. B **92**, 195144; [arXiv:1503.01870](https://arxiv.org/abs/1503.01870).
   - Inspected: PDF text. Cited in RMP 90, 021002 Eq. (51) for Zak/Chern quantization.

## Recent Post-2018 Literature Audit (through late 2026)

9. **Derrien, T. J.-Y., Tancogne-Dejean, N., Zhukov, V. P., Appel, H., Rubio, A., and Bulgakova, N. M.** (2021), *Photoionization and transient Wannier–Stark ladder in silicon: First-principles simulations versus Keldysh theory*, Phys. Rev. B **104**, L241201; [arXiv:2104.08971](https://arxiv.org/abs/2104.08971).
   - Inspected: PDF text. Real-time TDDFT under ultrashort pulsed laser fields revealing transient Wannier–Stark/Floquet features; does not compute static-field complex-energy S-matrix poles or Zener decay widths $\Gamma_{n,l}$.
10. **De Beule, C., Gassner, S., Talkington, S., and Mele, E. J.** (2024), *Floquet–Bloch theory for nonperturbative response to a static drive*, Phys. Rev. B **109**, 235421; [arXiv:2401.17368](https://arxiv.org/abs/2401.17368).
    - Inspected: PDF text. Hermitian Floquet–Bloch framework for a 2D finite-band tight-binding honeycomb model; real quasienergies, no continuum escape or *ab initio* 3D crystal potential.
11. **Zhang, H. P., and Song, Z.** (2025), *Formation of generalized Wannier–Stark ladders: Theorem and applications*, Phys. Rev. B **111**, 014313; `doi:10.1103/PhysRevB.111.014313` ([arXiv:2411.11897](https://arxiv.org/abs/2411.11897)).
    - Metadata/abstract verified via OpenAlex. Interacting 1D extended Bose–Hubbard models.
12. **Nguyen, D.-H.-M.** (2026), *Quantum Hall effect in three-dimensional lattice induced by Wannier–Stark–Landau localization*, [arXiv:2606.26444](https://arxiv.org/abs/2606.26444).
    - Inspected: PDF abstract/text. Cubic tight-binding lattice under parallel $\mathbf{E} \parallel \mathbf{B}$ fields.
13. **Gao, X., Deng, X., Chen, S., Zhang, Y., Zhang, C., Xiao, W., and Fang, X.** (2026), *Competition and cancellation in a tilted Rice–Mele chain: exact Wannier–Stark offset and spectral readout*, [arXiv:2610.38630](https://arxiv.org/abs/2610.38630).
    - Downloaded and inspected (author list verified via OpenAlex); confirms 2026 work remains 1D model-based.

## Foundational & Cited References (Metadata Verified via Crossref/OpenAlex)

- **Avron, J. E.** (1976), Phys. Rev. Lett. **37**, 1568; `doi:10.1103/PhysRevLett.37.1568`
- **Avron, J. E.** (1982), Ann. Phys. **143**, 33; `doi:10.1016/0003-4916(82)90213-5`
- **Nenciu, G.** (1991), Rev. Mod. Phys. **63**, 91; `doi:10.1103/RevModPhys.63.91`
- **Rosam, B. et al.** (2003), Phys. Rev. B **68**, 125301; `doi:10.1103/PhysRevB.68.125301` (closed-access; metadata verified via OpenAlex)
- **OpenRSI Physics Commons problem page `PC-001562`**: https://openrsi.foundation/openrsi-physics/commons/p/PC-001562/
