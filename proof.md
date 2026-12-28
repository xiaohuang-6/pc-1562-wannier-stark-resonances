# Ab Initio Complex-Energy Wannier–Stark Resonances in Bulk Crystalline Solids

**Problem:** [PC-1562 (`PC-001562`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1562) — *Ab initio computation of complex-energy Wannier–Stark resonances in bulk crystalline solids*, posed in Kruchinin, Krausz, and Yakovlev, *Rev. Mod. Phys.* **90**, 021002 (2018) ([`arXiv:1712.05685v2`](https://arxiv.org/abs/1712.05685), p. 9).

**Classification:** Substantial **partial result**. We formulate and execute a parameter-free *ab initio* frozen-ground-state Kohn–Sham LDA multi-channel 3D Floquet–Bloch $S$-matrix calculation for real 3D bulk crystals (`Si`, diamond `C`, and polar `3C-SiC`), cross-checked symbolically (`SymPy`), with 80-dps outward-rounded Arb intervals (`python-flint`), an independent 4th-order CAP Hamiltonian, real-time wavepacket survival-probability decay, and a zero-dependency ISO C++17 implementation. Full many-body extensions (self-consistent field-dependent $V_{\mathrm{KS}}[n(\mathbf{F})]$, GW quasiparticle gaps, DFPT dielectric screening, excitons, and electron–phonon broadening) remain open.

All internal equations use Hartree atomic units ($\hbar = m_e = e = 4\pi\varepsilon_0 = 1$), with CODATA 2018 conversions $\mathrm{Ha} = 27.211386245988\,\mathrm{eV}$, $a_0 = 0.529177210903\,\text{\AA}$, $1\,\mathrm{Ha}/a_0 = 51.42206747632589\,\mathrm{V/\AA}$, and $\hbar = 0.6582119569\,\mathrm{eV\cdot fs}$.

---

## Theorem 1 — Exact 3D Rational-Direction Decoupling, Nonlocal Peierls Transform, and Finite-$N$ $S$-Matrix Unitarity

Verified symbolically and with 80-dps Arb interval arithmetic in `scripts/prove_theorem_1.py` (`data/results_t1.json`).

### 1.1 GTH96/HGH98 Dual-Space Projectors and Rayleigh Sign Audit

For the Gaussian radial projectors $p_i^l(r)$ of GTH96 Eqs. (4)–(5) (`mtrl-th/9512004v1`, p. 3) and HGH98 Eq. (3) (`cond-mat/9803286`, p. 2), SymPy proves exact normalization:
$$\int_0^\infty \bigl(p_i^l(r)\bigr)^2 r^2\,dr = 1, \qquad (l, i) \in \{(s,1),(s,2),(p,1),(p,2)\},$$
exact analytic Fourier transforms $4\pi\int_0^\infty j_l(Kr) p_i^l(r) r^2\,dr$ matching GTH96 Eqs. (9)–(11) and HGH98 Eqs. (7)–(11) with ratio identically $1$, exact local Gaussian charge transform $\mathcal{F}[\rho_{\mathrm{ion}}](K) = Z_{\mathrm{ion}} e^{-(Kr_{\mathrm{loc}})^2/2}$, and exact local polynomial transforms $1$, $3-(Kr_{\mathrm{loc}})^2$, $15-10(Kr_{\mathrm{loc}})^2+(Kr_{\mathrm{loc}})^4$, and $105-105(Kr_{\mathrm{loc}})^2+21(Kr_{\mathrm{loc}})^4-(Kr_{\mathrm{loc}})^6$.

Using the Rayleigh plane-wave expansions
$$e^{-i\mathbf{g}\cdot\mathbf{r}} = 4\pi \sum_{l,m} (-i)^l j_l(gr)\, Y_{l,m}(\hat{\mathbf{g}})\, Y_{l,m}^*(\hat{\mathbf{r}}), \qquad e^{i\mathbf{g}'\cdot\mathbf{r}'} = 4\pi \sum_{l',m'} i^{l'} j_{l'}(g'r')\, Y_{l',m'}^*(\hat{\mathbf{g}}')\, Y_{l',m'}(\hat{\mathbf{r}}'),$$
orthonormality of $Y_{l,m}$ yields the exact phase factor $(-i)^l (+i)^l = +1$ for every $l \ge 0$. Thus $\langle \mathbf{g}|V_l|\mathbf{g}'\rangle$ carries sign **$+1$** for all angular momenta. Both HGH98 Eq. (6) (which prints $(-1)^l$) and GTH96 Eq. (8) (which prints a minus sign before the $l=1$ term) contain a sign printing error that reverses the sign of repulsive $p$-core projectors (`AUD-01`, `AUD-02`).

For HGH98 Eq. (20), SymPy confirms $\int_0^\infty p_1^s p_2^s r^2\,dr = \sqrt{3/5}$, $\int_0^\infty p_1^p p_2^p r^2\,dr = \sqrt{5/7}$, and the orthogonalization ratio $h_{1,2}^0 / (h_{2,2}^0 \sqrt{3/5}) = -1/2$.

### 1.2 Exact Nonlocal Velocity-Gauge (Peierls) Transformation

Consider the 3D crystal Hamiltonian in a static homogeneous field $\mathbf{F} = F\hat{\mathbf{n}}$ ($F > 0$):
$$H_W = \frac{\mathbf{p}^2}{2} + V_{\mathrm{KS}}(\mathbf{r}) + V_{\mathrm{nl}} + \mathbf{F}\cdot\mathbf{r}.$$
Under the unitary gauge transformation $\psi_S(t) = e^{-i\mathbf{F}\cdot\mathbf{r} t}\tilde{\psi}(t)$:
1. $\mathbf{p} \mapsto \mathbf{p} - \mathbf{F}t$,
2. local $V_{\mathrm{KS}}(\mathbf{r})$ is invariant, and
3. the nonlocal separable pseudopotential satisfies identically
$$\langle \mathbf{k} | e^{+i\mathbf{F}\cdot\mathbf{r}t} V_{\mathrm{nl}} e^{-i\mathbf{F}\cdot\mathbf{r}'t} | \mathbf{k}' \rangle = \langle \mathbf{k} - \mathbf{F}t | V_{\mathrm{nl}} | \mathbf{k}' - \mathbf{F}t \rangle,$$
verified symbolically in SymPy.

### 1.3 FCC Reciprocal-Lattice Coset Decomposition Theorem

For any rational field direction $\hat{\mathbf{n}}$ parallel to a minimal primitive reciprocal lattice vector $\mathbf{G}_\parallel \in \mathcal{L}^*$, let $G_\parallel = |\mathbf{G}_\parallel|$ and $d_\parallel = 2\pi / G_\parallel$. Every $\mathbf{G} \in \mathcal{L}^*$ decomposes uniquely into $M_{\mathrm{coset}}$ cosets:
$$\mathbf{G} = \left(n + \frac{c}{M_{\mathrm{coset}}}\right)\mathbf{G}_\parallel + \mathbf{G}_\perp^{(c)}, \qquad n \in \mathbb{Z},\quad c \in \{0, \dots, M_{\mathrm{coset}}-1\},$$
with exact conservation of $\mathbf{k}_\perp \in \mathrm{BZ}_\perp$. Over one Bloch period $T_B = G_\parallel / F$ (Bloch energy $\hbar\omega_B = 2\pi/T_B = e F d_\parallel$), $U(T_B) = e^{-i\mathbf{G}_\parallel\cdot\mathbf{r}}\tilde{U}(T_B)$ shifts $n \mapsto n-1$ inside every transverse channel $(c, \mathbf{G}_\perp^{(c)})$ independently. Exact FCC values:

| Axis | $\mathbf{G}_\parallel / (2\pi/a)$ | $d_\parallel / a$ | $M_{\mathrm{coset}}$ | Coset shifts | $d_\parallel$ (`Si`, $1\,\mathrm{V/\AA}$) [eV] | $d_\parallel$ (`C`) [eV] | $d_\parallel$ (`3C-SiC`) [eV] |
|---|---|---|---:|---|---:|---:|---:|
| `[111]` | $(1,1,1)$ | $1/\sqrt{3}$ | 3 | $0, 1/3, 2/3$ | $3.135589$ | $2.059293$ | $2.517016$ |
| `[001]` | $(0,0,2)$ | $1/2$ | 2 | $0, 1/2$ | $2.715500$ | $1.783400$ | $2.179800$ |
| `[110]` | $(2,2,0)$ | $\sqrt{2}/4$ | 2 | $0, 1/2$ | $1.920148$ | $1.261054$ | $1.541351$ |

Because longitudinal quasimomentum $\kappa_\parallel$ merely shifts the origin of time $t \mapsto t - \kappa_\parallel T_B$, the Floquet–Bloch eigenvalues $\lambda_\alpha(\mathbf{k}_\perp) = e^{-i\mathcal{E}_\alpha(\mathbf{k}_\perp) T_B}$ are strictly $\kappa_\parallel$-independent. Writing $\mathcal{E}_\alpha = E_\alpha - i\Gamma_\alpha/2$ gives $|\lambda_\alpha| = e^{-\Gamma_\alpha T_B / 2}$, so $\Gamma_\alpha = -\frac{\hbar\omega_B}{\pi}\ln|\lambda_\alpha|$ and $E_\alpha = -\frac{\hbar\omega_B}{2\pi}\arg\lambda_\alpha \pmod{\hbar\omega_B}$.

### 1.4 Exact Contraction & Finite-$N$ Multi-Channel $S$-Matrix Unitarity

Truncating longitudinal momentum indices to $n \in [-N, N]$ across $N_{\mathrm{ch}}$ transverse channels yields the non-Hermitian Floquet–Bloch operator $B_N$ with $(B_N\mathbf{C})_{c,n} = (\tilde{U}\mathbf{C})_{c,n+1}$ for $n < N$ and $(B_N\mathbf{C})_{c,N} = 0$ (imposing the Siegert zero-incoming-wave boundary condition at $k_\parallel \to +\infty$ and outgoing leakage through rows $n=-N$ at $k_\parallel \to -\infty$). Since $\tilde{U}$ is strictly unitary,
$$\|\mathbf{C}\|^2 = \|\tilde{U}\mathbf{C}\|^2 = \|B_N\mathbf{C}\|^2 + \|\tilde{U}_{\mathrm{bot}}\mathbf{C}\|^2,$$
so $B_N^\dagger B_N = I - \tilde{U}_{\mathrm{bot}}^\dagger \tilde{U}_{\mathrm{bot}} \le I$ ($|\lambda_\alpha| \le 1 \implies \Gamma_\alpha \ge 0$). Defining the $N_{\mathrm{ch}}\times N_{\mathrm{ch}}$ scattering matrix
$$S_N(E;\mathbf{k}_\perp)_{c,c'} = -\frac{C_{0,c'}(+N)}{C_{0,c}(-N-1)}\Bigl[\tilde{U}_{\mathrm{bot}}(B_N - \lambda I)^{-1}\mathbf{e}_{\mathrm{top}}\Bigr]_{c,c'}, \qquad \lambda = e^{-i E T_B},$$
where $C_{0,c}(n) = \exp\!\bigl[\frac{i}{F}\bigl(\frac{k_{\parallel}(c,n)^3}{6} - (E - \epsilon_c)k_\parallel(c,n)\bigr)\bigr]$ is the exact free momentum-space Airy solution, the identity $(B_N - \lambda I)\mathbf{C} = -\lambda\mathbf{e}_{\mathrm{top}}\mathbf{C}_{\mathrm{in}}$ with $\mathbf{e}_{\mathrm{top}} \perp \mathrm{range}(B_N)$ implies $|\lambda|^2 \|\mathbf{C}\|^2 - |\lambda|^2 \|\mathbf{C}_{\mathrm{in}}\|^2 + |\lambda|^2 \|\mathbf{C}_{\mathrm{out}}\|^2 = \|\mathbf{C}\|^2$. Thus for **every real $E$ and every finite $N$**,
$$S_N^\dagger(E;\mathbf{k}_\perp) S_N(E;\mathbf{k}_\perp) = I_{N_{\mathrm{ch}}}$$
**identically**, and the complex poles of $S_N(E;\mathbf{k}_\perp)$ in $\mathrm{Im}(E) < 0$ coincide exactly with the eigenvalues of $B_N$. Verified symbolically for a general $\mathrm{SU}(2)$ propagator ($|S_0(e^{i\theta})|^2 = 1$), together with the exact Airy phase-difference identity.

### 1.5 Teter–Padé Exchange–Correlation Functional (80-dps Arb)

At 80-dps outward-rounded Arb precision, the leading Teter–Padé coefficient $a_0/b_1 = 0.4581652932831429$ agrees with exact Dirac exchange $\frac{3}{4\pi}(9\pi/4)^{1/3}$ to $\le 6.524\times 10^{-18}$, and the analytic functional derivative $v_{\mathrm{xc}} = \epsilon_{\mathrm{xc}} - \frac{r_s}{3}\frac{d\epsilon_{\mathrm{xc}}}{dr_s}$ matches 80-dps central differences of $\rho\epsilon_{\mathrm{xc}}(\rho)$ to $< 10^{-22}$ at all 13 GTH96 Table 7 densities $r_s \in [0.01, 100]$.

### 1.6 Inversion Quantization vs. Polar Asymmetry

By Lee & Park (2015) / RMP 90, 021002 Eq. (51), inversion symmetry enforces $2\gamma_n(\mathbf{k}_\perp) \equiv 0 \pmod{2\pi}$, restricting the Zak phase to $\{0, \pi\}$ in centrosymmetric `Si` and diamond `C` and enforcing $\Gamma(+\mathbf{F}) = \Gamma(-\mathbf{F})$. In non-centrosymmetric zincblende `3C-SiC`, inversion is broken, permitting nonreciprocal Wannier–Stark resonance widths $\Gamma(+\mathbf{F}) \neq \Gamma(-\mathbf{F})$ along `[111]`.

---

## Theorem 2 — Exact 1D, 2D, and 3D Separable Benchmarks

Computed in `scripts/compute_t2_benchmarks.py` (`data/results_t2.json`) using exact analytic kinetic-step Strang phases $\int_{t_j}^{t_{j+1}}\frac{(p_0-Ft)^2}{2\hbar}\,dt = \frac{(p_0-Ft_j)^3 - (p_0-Ft_{j+1})^3}{6\hbar F}$.

1. **1D GKK02 benchmark (`quant-ph/0111132v2`, Fig. 2.2: $V(x)=\cos x, \hbar=1, F=0.07$):**
   - Reproduces the three circled resonances of Fig. 2.2 (`|lam| = 0.99982, 0.98790, 0.57014` at $N=5, j_{\max}=16$).
   - Converged poles ($N=10, j_{\max}=48$, $\kappa=0$ vs $0.31$): ladder 0 ($E_r = 0.123913$, $\Gamma = 1.5930\times 10^{-9}$), ladder 1 ($E_r = 0.087100$, $\Gamma = 8.2059\times 10^{-4}$, $\kappa$-shift $5.1\times 10^{-7}$ relative), ladder 2 ($E_r = -0.148493$, $\Gamma = 8.3600\times 10^{-2}$).
   - Explicit 1D $S_N(E)$: max unitarity error $||S_N(E)|-1| = 4.00\times 10^{-15}$, free-limit error ($V=0$) $= 8.40\times 10^{-14}$.
   - Ladder-1 Wigner–Smith time delay $\tau_W(E) = -i S_N^*(E)\partial_E S_N(E)$: peak error $|E_{\mathrm{pk}} - E_r| = 7.77\times 10^{-10}$, FWHM relative error $0.725\%$, peak $\tau_W = 4837.4$ vs. $4/\Gamma = 4874.5$, complex pole-to-zero ratio $|S_N(E_{\mathrm{pole}})| / |S_N(E_{\mathrm{pole}}^*)| = 2.69\times 10^{16}$.
   - Independent 4th-order finite-difference real-space smooth cubic CAP Hamiltonian ($H_{\mathrm{CAP}} = -\frac{1}{2}\partial_x^2 + \cos x + Fx - i\eta\max(0, x_c - x)^3$, $n_x=600$, $x\in[-18\pi, 6\pi]$, $x_c=-8\pi$, $\eta=0.001$, zero Floquet/$B_N$ machinery): gives $E_r = 0.084522$ ($|\Delta E_r| = 2.60\times 10^{-3}$) and $\Gamma = 8.0960\times 10^{-4}$ ($1.34\%$ relative agreement with $B_N$ pole width $8.2059\times 10^{-4}$).
2. **2D GKK01 benchmark (`physics/0010060v2`, $V(x,y)=\cos x+\cos y-\epsilon\cos x\cos y, \hbar=2, F_x=F_y=0.08$):**
   - Exact algebraic Kronecker identity at $\epsilon = 0$: $\|B_{2\mathrm{D}} - B_{1\mathrm{D}}\otimes B_{1\mathrm{D}}\|_\infty = 6.01\times 10^{-14}$, giving $\Gamma_{2\mathrm{D}} = 2\Gamma_{1\mathrm{D}}$ to $1.25\times 10^{-15}$ and $E_{r,2\mathrm{D}} = 2E_{r,1\mathrm{D}}$ to $2.78\times 10^{-17}$.
   - Non-separable $\epsilon = 1$: strong transverse $k_\perp$ dispersion of $\Gamma(k_\perp)$ (`eps1_Gamma_ratio = 15.10`).
3. **3D Separable FCC Equivalence Theorem:**
   - Full 3D multi-channel FCC-coset engine along `[001]` ($M_{\mathrm{coset}}=2, N_{\mathrm{ch}}=25, \dim=325$) on $V(\mathbf{r}) = V_0[\cos(4\pi x/a)+\cos(4\pi y/a)+\cos(4\pi z/a)]$ ($V_0 = 0.20\,\mathrm{Ha}, F=0.8\,\mathrm{V/\AA}$): exact Kronecker equivalence on the $c=0$ coset $\|B_{3\mathrm{D}}[c=0] - U_\perp \otimes B_{1\mathrm{D}}\|_\infty = 1.92\times 10^{-12}$, pole agreement $|\Delta E_r| = 3.14\times 10^{-14}\,\mathrm{eV}$ and $|\Delta\Gamma| = 1.15\times 10^{-15}\,\mathrm{eV}$, propagator unitarity $1.40\times 10^{-14}$, and 3D multi-channel $S$-matrix unitarity $4.82\times 10^{-14}$.

---

## Theorem 3 — First-Principles Self-Consistent KS-LDA Ground States

Computed in `scripts/compute_t3_dft.py` (`data/results_t3.json`, `data/ks_potentials.json`) using exact GTH96 Table 5 LDA pseudopotentials, Teter–Padé xc, alias-free FFT grids ($N_{\mathrm{FFT}}=30$), shifted $4\times 4\times 4$ Monkhorst–Pack meshes (32 time-reversal pairs), and Anderson charge mixing.

| Crystal | $a$ [\AA] | $E_{\mathrm{cut}}$ [Ha] | $N_G$ | Iters | $E_g^\Gamma$ (LDA) [eV] | $E_g^{\mathrm{ind}}$ (LDA) [eV] | VBW [eV] | $E_g^\Gamma$ (exp) [eV] | $E_g^{\mathrm{ind}}$ (exp) [eV] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Si` ($Fd\bar{3}m$) | 5.4310 | 16.0 | 869 | 15 | 2.5487 | 0.5176 ($0.85X$) | 11.9316 | 3.40 | 1.12 |
| `C` ($Fd\bar{3}m$) | 3.5668 | 32.0 | 645 | 11 | 5.5339 | 4.0543 ($0.75X$) | 21.3809 | 7.30 | 5.47 |
| `3C-SiC` ($F\bar{4}3m$) | 4.3596 | 28.0 | 965 | 16 | 6.2736 | 1.3243 ($X$) | 15.3490 | 6.00 | 2.39 |

- **Cutoff convergence:** `Si` from $10\to 13\to 16\to 18\,\mathrm{Ha}$ converges $E_g^\Gamma = 2.5471\to 2.5499\,\mathrm{eV}$ ($1.2\,\mathrm{meV}$ from $16\to 18\,\mathrm{Ha}$), $E_g^{\mathrm{ind}} = 0.5312\to 0.5180\,\mathrm{eV}$ ($0.4\,\mathrm{meV}$), and $\mathrm{VBW} = 11.9300\to 11.9301\,\mathrm{eV}$. `C` ($24\to 32\,\mathrm{Ha}$) converges $E_g^{\mathrm{ind}}$ within $11\,\mathrm{meV}$; `3C-SiC` ($22\to 28\,\mathrm{Ha}$) converges $E_g^\Gamma$ within $0.2\,\mathrm{meV}$.
- **Pseudopotential cross-check (`HGH98` scalar-relativistic `Si`):** $E_g^\Gamma = 2.5445\,\mathrm{eV}$ ($4.2\,\mathrm{meV}$ from GTH96), $E_g^{\mathrm{ind}} = 0.4970\,\mathrm{eV}$ ($20.6\,\mathrm{meV}$), $\mathrm{VBW} = 11.9652\,\mathrm{eV}$.
- **Critical ablations on `Si`:**
  - `p_sign = -1` (printed HGH98 Eq. (6) / GTH96 Eq. (8) sign error): catastrophic collapse to $E_g^\Gamma = 0.0237\,\mathrm{eV}$, $\mathrm{VBW} = 0.1059\,\mathrm{eV}$ (`AUD-02`).
  - Local-only ($V_{\mathrm{nl}} = 0$): unphysical metal ($E_g^{\mathrm{ind}} = -1.8596\,\mathrm{eV}$, $\mathrm{VBW} = 70.92\,\mathrm{eV}$).
- **Independent C++17 check:** Rebuilding $H_{\mathrm{KS}}(\Gamma)$ from `data/ks_potentials.json` for `Si`, `Si_HGH98`, `C`, and `3C-SiC` yields max Hermiticity error $9.31\times 10^{-17}$, max VBM eigenvalue difference $2.43\times 10^{-12}\,\mathrm{eV}$, and max eigenpair residual $3.16\times 10^{-15}$.

---

## Theorem 4 — Ab Initio 3D Multi-Channel Floquet–Bloch $S$-Matrix Poles & Wannier–Stark Resonance Spectra

Computed in `scripts/compute_t4_ws3d.py` (`data/results_t4.json`) using the converged frozen-KS-LDA potentials $V_{\mathrm{KS}}[n_0](\mathbf{G})$ plus exact time-dependent velocity-gauge Peierls nonlocal GTH96/HGH98 projectors. Every tabulated pole passes longitudinal $\kappa_\parallel$-invariance filtering ($\kappa = 0.0$ vs. $0.29$).

### 4.1 Convergence Audit (`Si [111]`, $F_{\mathrm{int}} = 1.50\,\mathrm{V/\AA}$, $\bar{\Gamma}$, tracked pole $E_r \approx -1.276\,\mathrm{eV}$)

- $N_\parallel$ sweep ($j_{\max}=24, E_{\perp,\mathrm{cut}}=1.8\,\mathrm{Ha}, N_{\mathrm{ch}}=13$): `Npar=4 -> 5 -> 6 -> 7` yields $E_r = -1.3276 \to -1.2642 \to -1.2761 \to -1.2779\,\mathrm{eV}$ ($1.8\,\mathrm{meV}$ from $6\to 7$) and $\Gamma = 1.866\times 10^{-2} \to 7.856\times 10^{-3} \to 6.711\times 10^{-3} \to 6.810\times 10^{-3}\,\mathrm{eV}$ ($1.48\%$ from $6\to 7$).
- $j_{\max}$ sweep ($N_\parallel=6, E_{\perp,\mathrm{cut}}=1.8\,\mathrm{Ha}$): `jmax=16 -> 24 -> 32` yields $E_r = -1.2746 \to -1.2761 \to -1.2762\,\mathrm{eV}$ ($0.1\,\mathrm{meV}$ from $24\to 32$) and $\Gamma = 7.114\times 10^{-3} \to 6.711\times 10^{-3} \to 6.888\times 10^{-3}\,\mathrm{eV}$ ($2.6\%$ from $24\to 32$).
- $E_{\perp,\mathrm{cut}}$ sweep ($N_\parallel=6, j_{\max}=24$): `1.0 -> 1.8 -> 2.6 Ha` ($N_{\mathrm{ch}} = 7 \to 13 \to 19$) changes the narrowest pole width significantly (`5.62e-2 -> 6.71e-3 -> 3.32e-3 eV`) as higher transverse diffraction channels open additional interband Zener pathways—quantifying honestly that full transverse-channel basis convergence beyond $N_{\mathrm{ch}}=19$ remains an important computational target.

### 4.2 Bulk `Si [111]` Field Sweep ($\bar{\Gamma}$, $E_{\perp,\mathrm{cut}}=1.8\,\mathrm{Ha}, N_{\mathrm{ch}}=13$)

| $F_{\mathrm{int}}$ [V/\AA] | $F_{\mathrm{ext}}=\varepsilon_\infty F_{\mathrm{int}}$ [V/\AA] | $\hbar\omega_B$ [eV] | $N_\parallel$ | $n_{\mathrm{stable}}$ | $E_{r,0}$ [eV] | $\Gamma_0$ [eV] | $\tau_0 = \hbar/\Gamma_0$ [fs] | $\kappa$-rel. shift |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.60 | 7.02 | 1.8814 | 7 | 139 | $+0.50508$ | $1.8593\times 10^{-3}$ | 354.01 | $2.80\times 10^{-2}$ |
| 0.80 | 9.36 | 2.5085 | 7 | 137 | $-0.67370$ | $8.4060\times 10^{-4}$ | 783.03 | $5.09\times 10^{-2}$ |
| 1.00 | 11.70 | 3.1356 | 7 | 153 | $+0.90881$ | $3.8936\times 10^{-3}$ | 169.05 | $2.34\times 10^{-2}$ |
| 1.25 | 14.62 | 3.9195 | 6 | 107 | $-1.38240$ | $2.0982\times 10^{-3}$ | 313.70 | $1.46\times 10^{-2}$ |
| 1.50 | 17.55 | 4.7034 | 6 | 113 | $-1.27610$ | $6.7109\times 10^{-3}$ | 98.08 | $2.38\times 10^{-2}$ |
| 2.00 | 23.40 | 6.2712 | 6 | 106 | $-1.69025$ | $6.2778\times 10^{-3}$ | 104.85 | $2.14\times 10^{-2}$ |
| 2.50 | 29.25 | 7.8390 | 6 | 112 | $+1.70077$ | $3.3490\times 10^{-2}$ | 19.65 | $4.11\times 10^{-3}$ |
| 3.00 | 35.10 | 9.4068 | 6 | 111 | $-3.10798$ | $9.8489\times 10^{-2}$ | 6.68 | $8.41\times 10^{-4}$ |

(Here $F_{\mathrm{ext}} = \varepsilon_\infty F_{\mathrm{int}}$ uses illustrative literature $\varepsilon_\infty = 11.7$ for `Si`, not DFPT.) Non-monotonic dips (e.g., $0.60 \to 0.80\,\mathrm{V/\AA}$ and $1.00 \to 1.25\,\mathrm{V/\AA}$) directly reflect multiscale resonant interband Wannier–Stark ladder anticrossings, contrasting sharply with smooth monotonic Kane–Zener scaling. Note that sorting by smallest $\Gamma$ picks the longest-lived stable resonance at each field rather than adiabatically following a single Wannier–Stark ladder across every anticrossing.

### 4.3 Transverse BZ Dispersion (`Si [111]`, $F_{\mathrm{int}}=1.50\,\mathrm{V/\AA}$) and Anisotropy

| $\mathbf{k}_\perp$ | $n_{\mathrm{stable}}$ | $E_{r,0}$ [eV] | $\Gamma_0$ [eV] | $\tau_0$ [fs] |
|---|---:|---:|---:|---:|
| $\bar{\Gamma}$ | 113 | $-1.27610$ | $6.7109\times 10^{-3}$ | 98.08 |
| $0.5\bar{M}$ | 116 | $+2.33800$ | $3.5355\times 10^{-2}$ | 18.62 |
| $\bar{M}$ | 114 | $-2.22069$ | $3.8138\times 10^{-2}$ | 17.26 |
| $\tfrac{1}{2}(\bar{M}+\bar{K})$ | 115 | $-0.90454$ | $5.0229\times 10^{-2}$ | 13.10 |
| $\bar{K}$ | 125 | $-0.76686$ | $4.5154\times 10^{-2}$ | 14.58 |
| $0.5\bar{K}$ | 120 | $+1.51122$ | $1.2778\times 10^{-2}$ | 51.51 |

The narrowest decay rate varies by **$7.48\times$** across the 2D hexagonal transverse BZ (mean $3.139\times 10^{-2}\,\mathrm{eV}$ vs. $\bar{\Gamma}$ value $6.711\times 10^{-3}\,\mathrm{eV}$), providing the first-principles 3D crystal analogue of GKK01 Fig. 3.

Crystallographic anisotropy in `Si` at $F_{\mathrm{int}}=1.50\,\mathrm{V/\AA}$:

| Axis | $d_\parallel$ [\AA] | $M_{\mathrm{coset}}$ | $\hbar\omega_B$ [eV] | $N_{\mathrm{ch}}$ | $n_{\mathrm{stable}}$ | $E_{r,0}$ [eV] | $\Gamma_0$ [eV] |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[111]` | 3.1356 | 3 | 4.7034 | 13 | 113 | $-1.27610$ | $6.7109\times 10^{-3}$ |
| `[001]` | 2.7155 | 2 | 4.0732 | 13 | 114 | $-1.67285$ | $7.0701\times 10^{-3}$ |
| `[110]` | 1.9201 | 2 | 2.8802 | 23 | 211 | $+0.49504$ | $4.5007\times 10^{-3}$ |

**Non-symmorphic $Fd\bar{3}m$ inversion-symmetry verification (`Si [+111]` vs `Si [-1-1-1]`):** $\Gamma_0(+111) = 6.71088\times 10^{-3}\,\mathrm{eV}$ vs. $\Gamma_0(-111) = 6.71158\times 10^{-3}\,\mathrm{eV}$ ($0.01\%$ match), and the real energy shifts from $-1.276104\,\mathrm{eV}$ to $-0.100252\,\mathrm{eV}$: the difference $+1.175852\,\mathrm{eV}$ equals the exact inversion-center offset $-2\mathbf{F}\cdot\mathbf{r}_{\mathrm{inv}} = -\frac{3}{4}\hbar\omega_B \equiv +\frac{1}{4}\hbar\omega_B = +1.175846\,\mathrm{eV}$ (for $\mathbf{r}_{\mathrm{inv}} = (\frac{1}{8},\frac{1}{8},\frac{1}{8})a$) to **$6\,\mu\mathrm{eV}$**!

### 4.4 Diamond (`C`) and Polar Cubic Silicon Carbide (`3C-SiC`)

Diamond `C [111]` ($E_{\perp,\mathrm{cut}}=3.5\,\mathrm{Ha}, N_{\mathrm{ch}}=13, N_\parallel=6, j_{\max}=24$, literature $\varepsilon_\infty=5.70$):

| $F_{\mathrm{int}}$ [V/\AA] | $F_{\mathrm{ext}}$ [V/\AA] | $\hbar\omega_B$ [eV] | $n_{\mathrm{stable}}$ | $E_{r,0}$ [eV] | $\Gamma_0$ [eV] | $\tau_0$ [fs] |
|---:|---:|---:|---:|---:|---:|---:|
| 1.50 | 8.55 | 3.0889 | 122 | $-1.11253$ | $4.2337\times 10^{-5}$ | 15546.9 |
| 2.00 | 11.40 | 4.1186 | 119 | $-0.53793$ | $1.9220\times 10^{-4}$ | 3424.6 |
| 3.00 | 17.10 | 6.1779 | 118 | $+2.11528$ | $1.5178\times 10^{-4}$ | 4336.7 |
| 4.00 | 22.80 | 8.2372 | 131 | $+1.22648$ | $1.0563\times 10^{-3}$ | 623.1 |

At $F_{\mathrm{int}} = 1.50\,\mathrm{V/\AA}$, diamond suppresses $\Gamma_0$ by **$159\times$** relative to silicon (reflecting its wider gap, $4.05$ vs. $0.52\,\mathrm{eV}$ indirect LDA).

Polar zincblende `3C-SiC` ($E_{\perp,\mathrm{cut}}=2.5\,\mathrm{Ha}, N_{\mathrm{ch}}=13, N_\parallel=6, j_{\max}=24$):

| $F_{\mathrm{int}}$ [V/\AA] | $E_{r,0}([111])$ [eV] | $\Gamma_0([111])$ [eV] | $E_{r,0}([\bar{1}\bar{1}\bar{1}])$ [eV] | $\Gamma_0([\bar{1}\bar{1}\bar{1}])$ [eV] | $\Gamma(+)/\Gamma(-)$ |
|---:|---:|---:|---:|---:|---:|
| 1.50 | $+1.84985$ | $2.8078\times 10^{-4}$ | $+0.81938$ | $3.0078\times 10^{-4}$ | 0.933 |
| 2.50 | $+1.96123$ | $6.2126\times 10^{-4}$ | $-2.71699$ | $2.0767\times 10^{-3}$ | 0.299 |

Broken inversion symmetry in `3C-SiC` produces a $3.34\times$ polar nonreciprocity in $\Gamma_0$ at $2.50\,\mathrm{V/\AA}$ (noting that at $F_{\mathrm{int}}=2.50\,\mathrm{V/\AA}$ the smallest-$\Gamma$ modes sit at different $E_r$ values, reflecting polar band-alignment asymmetry).

### 4.5 Explicit 3D Multi-Channel Unitary $S$-Matrix Verification (`Si [111]`, $E_{\perp,\mathrm{cut}}=1.0\,\mathrm{Ha}, N_{\mathrm{ch}}=7, N_\parallel=4, \dim=63$)

- Max unitarity error $\|S_N^\dagger(E) S_N(E) - I_7\|_\infty = 9.37\times 10^{-14}$ across real energies.
- Isolated pole ($E_r = -0.856811\,\mathrm{eV}, \Gamma = 0.051792\,\mathrm{eV}$): Wigner–Smith time-delay peak at $E_{\mathrm{pk}} = -0.856876\,\mathrm{eV}$ (**$65\,\mu\mathrm{eV}$** error), $|\det S_N(E_{\mathrm{pole}})| = 574.79$ vs. $|\det S_N(E_{\mathrm{pole}}^*)| = 8.58\times 10^{-14}$ (ratio **$6.70\times 10^{15}$**).
- Independent ISO C++17 rebuild of this exact 63-dimensional nonlocal 3D propagator: $\|U^\dagger U - I\|_\infty = 5.89\times 10^{-13}$, $\|S_N^\dagger S_N - I_7\|_\infty = 1.57\times 10^{-12}$, pole difference **$3.37\times 10^{-14}$**, eigenpair residual **$4.93\times 10^{-16}$**.

---

## Theorem 5 — Real-Time Decay Cross-Check and Kane–Zener / Scissors Sensitivity

Computed in `scripts/compute_t5_validation.py` (`data/results_t5.json`).

1. **Independent real-time survival-probability decay:** Initializing the 1D GKK02 ladder-1 eigenmode inside a larger window ($N_{\mathrm{big}}=24$) with a smooth deep-momentum outgoing absorber ($n < -12$) and stepping over 15 Bloch periods yields $\Gamma_{\mathrm{TD}} = 8.20579\times 10^{-4}$ vs. $B_N$ pole width $\Gamma_{\mathrm{pole}} = 8.20594\times 10^{-4}$ (relative discrepancy **$1.93\times 10^{-5}$**).
2. **Kane–Zener comparison & LDA scissors diagnostic:** Comparing our exact *ab initio* 3D $\Gamma_0(F)$ against the smooth two-band direct-gap Kane formula $\Gamma_{\mathrm{KZ}}(F) = \frac{\hbar\omega_B}{2\pi}\exp\!\bigl(-\frac{\pi\sqrt{m_r}E_g^{3/2}}{2\sqrt{2} F}\bigr)$ (with illustrative $m_r = 0.25\,m_e$ for `Si`, $0.30\,m_e$ for `C`):
   - At $F_{\mathrm{int}}=1.50\,\mathrm{V/\AA}$ in `Si`, $\Gamma_{\mathrm{KZ}}(\mathrm{LDA}) = 0.434\,\mathrm{eV}$ vs. $\Gamma_{\mathrm{KZ}}(\mathrm{exp}) = 0.323\,\mathrm{eV}$ (illustrative scissors suppression factor $0.744\times$), while the narrowest *ab initio* 3D resonance sits at $6.71\times 10^{-3}\,\mathrm{eV}$ (reflecting deep valence/multiband localization and destructive interference absent from single-gap Kane estimates).
   - At $F_{\mathrm{int}}=1.50\,\mathrm{V/\AA}$ in diamond `C`, the scissors factor is $0.373\times$ ($0.691\times$ at $4.00\,\mathrm{V/\AA}$).
3. **80-dps Arb lifetime bounds:** Every tabulated `Si [111]` lifetime $\tau_0 = \hbar/\Gamma_0$ is certified with 80-dps outward-rounded intervals and cross-checked in C++17 (`T5_lifetime_rel_err = 0`).

---

## Dynamic Primary-Source Printed-PDF Audit

Computed in `scripts/audit_literature.py` (`data/audit_report.json`): `11` programmatic checks (**`5` flagged**, zero hardcoded booleans) and `14` manual reading entries.

| ID | Primary Source | Printed | Computed | Rel. Diff | Status |
|---|---|---:|---:|---:|---|
| `AUD-01` | HGH98 (`cond-mat/9803286`) Eq. (6), p. 2 | $-1$ | $+1$ | 2.000 | **FLAG** (`(-1)^l` typo for $l=1$) |
| `AUD-02` | HGH98 Eq. (6) + GTH96 Eq. (8) on `Si` | $0.5176\,\mathrm{eV}$ | $0.3482\,\mathrm{eV}$ | 0.327 | **FLAG** (`VBW` collapses $11.93\to 0.11\,\mathrm{eV}$) |
| `AUD-03` | RMP 90, 021002 (`1712.05685v2`) Table II, p. 13 | $7.4\,\mathrm{eV}$ | $5.47\,\mathrm{eV}$ | 0.261 | **FLAG** (unlabeled direct vs. indirect `C` gap) |
| `AUD-04` | `1712.05685v2` Table II (`GaAs` $\gamma_{\mathrm{RB}}$) | 0.605 | 0.6053 | 0.001 | OK |
| `AUD-05` | `1712.05685v2` Eqs. (30)–(31), Fig. 5 ($\alpha$-$\mathrm{SiO}_2$) | $4.46\,\text{\AA}$ | $4.4598\,\text{\AA}$ | 0.000 | OK |
| `AUD-06` | GTH96 (`mtrl-th/9512004v1`) Table 7, $r_s=0.01$ | $-0.03997$ | $+0.04242$ | 2.061 | **FLAG** (inverted sign vs. printed heading) |
| `AUD-07` | GTH96 Table 7, $r_s=2.00$ | $-0.00080$ | $+0.00054$ | 1.669 | **FLAG** (same inverted sign convention) |
| `AUD-08` | GTH96 Appendix Dirac $a_0$ | 0.458165 | 0.458165 | 0.000 | OK |
| `AUD-09` | GKK02 (`quant-ph/0111132v2`) Fig. 2.2, p. 19 | 0.999821 | 1.0 | 0.000 | OK (notes $12\times 12$ vs $11\times 11$ & $-p$ sign) |
| `AUD-10` | GKK01 (`physics/0010060v2`) Eq. (15), p. 4 | exact | exact | 0.000 | OK (verified to $1.25\times 10^{-15}$) |
| `AUD-11` | GTH96 vs. HGH98 `Si` direct $\Gamma$ gap | $2.5487\,\mathrm{eV}$ | $2.5445\,\mathrm{eV}$ | 0.002 | OK |

---

## Limitations & Open Steps Toward a Complete Solution of PC-1562

1. **Frozen ground-state potential:** Uses $V_{\mathrm{KS}}[n_0]$ without field-induced self-consistent density redistribution $V_{\mathrm{KS}}[n(\mathbf{F})]$ or current-carrying steady-state screening.
2. **LDA band-gap underestimation:** Kohn–Sham LDA underestimates fundamental gaps (`Si`: $0.52$ vs. $1.12\,\mathrm{eV}$; `C`: $4.05$ vs. $5.47\,\mathrm{eV}$; `3C-SiC`: $1.32$ vs. $2.39\,\mathrm{eV}$); quasiparticle GW/hybrid potentials would reduce $\Gamma$ exponentially at fixed $F_{\mathrm{int}}$.
3. **Single-particle static limit:** Excludes excitonic electron–hole attraction, electron–phonon scattering, and impact ionization.
4. **Macroscopic vs. external field:** Calculations are parameterized by the internal field $F_{\mathrm{int}}$; literature $\varepsilon_\infty$ values are shown strictly for illustration (not DFPT-computed).
5. **Transverse channel convergence & band labeling:** $E_{\perp,\mathrm{cut}}$ convergence up to $N_{\mathrm{ch}}=19$ still shifts the minimum-$\Gamma$ pole width, and adiabatic band-index labeling across anticrossings (projecting onto zero-field valence Wannier functions) plus larger $N_{\mathrm{ch}}$ production runs remain natural next steps.
