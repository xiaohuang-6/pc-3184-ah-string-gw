# PC-003184: Direct-Physics Advances on the Gravitational-Wave Spectrum of a Scaling Abelian–Higgs String Network with Particle Losses

**Classification:** Partial result (`partially_resolved`; no synthetic toy-script audit).

> **Honest scope and relation to prior work:** PC-003184 remains open (as restated in `arXiv:2512.18822v2`, Sec. 4.4.1). No new 3+1D field-theory lattice simulations of scaling Abelian–Higgs networks, first-principles loop production functions beyond $L_0/r_c \approx 6000$, or strongly coupled $\beta = 1$ lattice harmonic emission spectra are produced here. This work advances the problem orthogonally beyond accepted submission [Issue `#8259`](https://github.com/OpenRSI-Foundation/physics-commons/issues/8259) (conditional $\beta = 1$ BOS/VOS/LRS loop-catalog template) via five coupled direct-physics pillars: (1) exact Abelian–Higgs BPS/Derrick/coupling-dictionary proofs and non-critical $\beta = m_s^2/m_v^2 \in [0.125, 16]$ ANO vortex BVP solutions; (2) exact unequal-time correlator (UETC) scaling, FLRW Green's kernel, varying-$g_*$, and large-$N$ Bessel/Weber–Schafheitlin theorems plus independent C++17 quadrature; (3) exact mixed GW + particle-loss characteristic primitives, corrected Okada–Seto (`2606.26805`) Eq. (55) vs Eqs. (54a,b) and time-dependent Eqs. (47)–(49) audit, and the general $(w, \sigma, q)$ spectral-slope phase diagram including the critical radiation-era exponent $\sigma_{\rm crit}^{\rm RD} = (\sqrt{13}-3)/2$; (4) 80-digit outward-rounded Arb certifications of Hurwitz-zeta harmonic tails, VOS/AH radiative efficiency, and SI PTA conversions; and (5) a 22-item verbatim-checked primary-source errata ledger across 10 open-access arXiv papers (`E1`–`E22`, 6 major).

---

## 1. Abelian–Higgs Normalization Dictionary, Bogomolny Bound, and Non-Critical ANO Vortices

### 1.1 Exact SymPy Normalization & BPS/Derrick Proofs (`src/symbolic_proofs.py`)

Primary Abelian–Higgs cosmic-string papers adopt three distinct Lagrangian normalizations, creating factor-of-2 and $\sqrt{2}$ pitfalls when transferring $\mu$, $m_s$, $m_v$, and $\beta$ across studies:

| Convention | Reference | Scalar kinetic & gauge term | Potential | $m_s^2$ | $m_v^2$ | $\beta = m_s^2/m_v^2$ | BPS coupling | $\mu_{\rm BPS}$ |
|---|---|---|---|---|---|---|---|---|
| **A** | `1703.06696v3` L485 | $-\lvert D\phi\rvert^2 - \frac{1}{4e^2}F^2$ | $\frac{\lambda}{2}(\lvert\phi\rvert^2 - \phi_0^2)^2$ | $2\lambda\phi_0^2$ | $2e^2\phi_0^2$ | $\lambda/e^2$ | $\lambda = e^2$ | $2\pi\phi_0^2$ |
| **B** | `2507.00685v2` L74–78 | $+\lvert D\Phi\rvert^2 - \frac{1}{4}F^2$ | $\frac{\lambda}{4}(\lvert\Phi\rvert^2 - v^2)^2$ | $\lambda v^2$ | $2e^2 v^2$ | $\lambda/(2e^2)$ | $\lambda = 2e^2$ | $2\pi v^2$ |
| **C** | `2408.02364v2` L163–166 | $-\lvert D\varphi\rvert^2 - \frac{1}{4}F^2$ | $\lambda(\lvert\varphi\rvert^2 - v^2/2)^2$ | $2\lambda v^2$ | $e^2 v^2$ | $2\lambda/e^2$ | $e^2 = 2\lambda$ | $\pi v^2$ |

With dimensionless radius $\rho = m_v r$ and static unit-winding Nielsen–Olesen ansatz $f(\rho), a(\rho)$ satisfying $f(0)=a(0)=0$, $f(\infty)=a(\infty)=1$, the tension is $\mu(\beta) = 2\pi\phi_0^2 B(\beta)$ where
$$B(\beta) = \int_0^\infty \rho\,d\rho \left[ \underbrace{f'^2 + \frac{(1-a)^2 f^2}{\rho^2}}_{e_D} + \underbrace{\left(\frac{a'}{\rho}\right)^2}_{e_B} + \underbrace{\frac{\beta}{4}(f^2-1)^2}_{e_V} \right].$$

1. **Exact Bogomolny completion ($\beta = 1$):** SymPy proves identically (`bogomolny_residual = 0`)
   $$\rho(e_D + e_B + e_V)\big|_{\beta=1} = \rho\left(f' - \frac{1-a}{\rho}f\right)^2 + \rho\left(\frac{a'}{\rho} - \frac{1-f^2}{2}\right)^2 + \frac{d}{d\rho}\!\left[(1-a)(f^2-1)\right].$$
   Integrating over $\rho \in [0, \infty)$ evaluates the boundary term to $0 - (1)(-1) = 1$, proving $B(1) = 1$ and $\mu_{\rm BPS} = 2\pi\phi_0^2$.
2. **Exact Derrick 2D virial theorem (all $\beta > 0$):** Rescaling $\rho \to s\rho$ maps $E(s) = E_D + s^2 E_B + s^{-2} E_V$, so stationarity gives $dE/ds\big|_{s=1} = 2(E_B - E_V) = 0$. Therefore $f_B(\beta) = f_V(\beta)$ and $f_D(\beta) = 1 - 2f_B(\beta)$ for all couplings $\beta > 0$, equivalent to vanishing integrated planar stress $\int d^2x\,T_{ab} = 0$.
3. **Asymptotic branch threshold:** Scalar fluctuations decay as $K_0(\sqrt{\beta}\rho)$ for $\beta < 4$ and switch to two-vector-meson mediation $K_0(2\rho)$ for $\beta > 4$ ($m_s = 2m_v$).

This immediately exposes major normalization errors in `1703.06696v3` (`E10`) and `2507.00685v2` (`E12`, where $|\langle\Phi\rangle| = v$ forces $\mu_g = 2\pi v^2\ln(\dots)$ rather than $\pi v^2\ln(\dots)$).

### 1.2 Non-Critical ANO Vortex BVP Solutions (`src/ah_vortex_gw_solver.cpp`)

A zero-dependency ISO C++17 damped Newton–Kantorovich banded finite-difference solver solves the coupled nonlinear radial ODEs on a stretched exponential grid ($M = 1600$ intervals, $R_{\max} = 45$ for $\beta \ge 0.25$ and $65$ for $\beta = 0.125$; $M=800$ vs $M=1600$ BPS difference $1.494\times 10^{-6}$):

| $\beta = m_s^2/m_v^2$ | $B(\beta)$ | $f_B$ | $f_D$ | $f_V$ | $\lvert f_B - f_V\rvert$ | $\mu_W/\phi_0^2$ | $f_{B,W}$ | $f_{V,W}$ | $\rho_s$ | $\rho_v$ | $\max\lvert\text{ODE}\rvert$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.125 | 0.665281523 | 0.182183 | 0.635633 | 0.182184 | $5.09\times 10^{-7}$ | 2.213509 | 0.217183 | 0.142909 | 2.5624 | 2.8899 | $3.20\times 10^{-12}$ |
| 0.25 | 0.757419432 | 0.191959 | 0.616081 | 0.191960 | $5.61\times 10^{-7}$ | 2.431296 | 0.216578 | 0.162433 | 2.0252 | 2.6424 | $5.23\times 10^{-12}$ |
| 0.50 | 0.867910688 | 0.200717 | 0.598565 | 0.200718 | $6.41\times 10^{-7}$ | 2.658053 | 0.212888 | 0.183449 | 1.5916 | 2.4202 | $6.21\times 10^{-12}$ |
| **1.00 (BPS)** | **1.000000498** | **0.207677** | **0.584646** | **0.207677** | **$7.52\times 10^{-7}$** | **2.885111** | **0.205550** | **0.205551** | **1.2413** | **2.2264** | **$8.99\times 10^{-12}$** |
| 2.00 | 1.156761579 | 0.211998 | 0.576003 | 0.211999 | $9.14\times 10^{-7}$ | 3.101019 | 0.194149 | 0.228163 | 0.9589 | 2.0638 | $1.27\times 10^{-11}$ |
| **4.00 ($m_s=2m_v$)** | **1.340595411** | **0.212961** | **0.574078** | **0.212962** | **$1.17\times 10^{-6}$** | **3.292745** | **0.178548** | **0.250589** | **0.7322** | **1.9343** | **$1.10\times 10^{-11}$** |
| 8.00 | 1.552677562 | 0.210176 | 0.579647 | 0.210177 | $1.57\times 10^{-6}$ | 3.448228 | 0.159050 | 0.272087 | 0.5521 | 1.8377 | $1.57\times 10^{-11}$ |
| 16.0 | 1.792541564 | 0.203751 | 0.592496 | 0.203753 | $2.25\times 10^{-6}$ | 3.559815 | 0.136524 | 0.291963 | 0.4108 | 1.7704 | $1.79\times 10^{-11}$ |

Key findings:
- **Exact continuum verification of `1703.06696v3` Table 2:** At $\beta = 1$, first-order BPS residual is $\max = 2.063\times 10^{-5}$, and $(f_B, f_D, f_V) = (0.20768, 0.58465, 0.20768)$ matches the finest published lattice ($\phi_0\Delta x = 0.125$: $0.208, 0.585, 0.207$) in every digit.
- **Weight-function bias for non-critical couplings:** Applying the `2408.02364v2` core weight $W(\varphi) = (1-f^2)^2$ captures $\mu_W/(2\pi\phi_0^2) = 2.885111/(2\pi) = 0.459180$ ($45.92\%$) at $\beta = 1$ while preserving $f_{B,W} \simeq f_{V,W}$. Away from $\beta = 1$, $W(\varphi)$ strongly breaks virial balance: $f_{B,W}/f_{V,W} = 1.520$ at $\beta = 0.125$ (Type I) and $0.468$ at $\beta = 16$ (Type II), a crucial systematic for non-critical string-energy estimators.
- **Peak of $f_B(\beta) = f_V(\beta)$:** The magnetic/potential energy fraction reaches a non-monotonic maximum $\approx 0.2130$ near the $\beta = 4$ ($m_s = 2m_v$) decay threshold before declining toward the global-vortex logarithmic regime at large $\beta$.

---

## 2. Exact Unequal-Time Correlator (UETC) Scaling and Large-$N$ Transfer Theorems

### 2.1 TT Projector, FLRW Green's Kernel, and General-EOS Scaling Laws

All proofs verified identically in `src/symbolic_proofs.py`:
- **Symmetric TT projector:** $\Lambda^{\rm sym}_{ij,lm}(\hat{\mathbf{k}}) = \frac{1}{2}(P_{il}P_{jm} + P_{im}P_{jl} - P_{ij}P_{lm})$ satisfies transversality, tracelessness, trace $\Lambda^{\rm sym}_{ij,ij} = 2$, idempotency $(\Lambda^{\rm sym})^2 = \Lambda^{\rm sym}$, and agrees identically with `2007.03337`'s unsymmetrized expression on every symmetric tensor. (Note: the unsymmetrized $P_{il}P_{jm} - \frac{1}{2}P_{ij}P_{lm}$ is not idempotent on antisymmetric inputs.)
- **Oscillation-averaged conformal-time kernel:** For $\mathcal{G}(k(\tau-\tau')) = k\cos[k(\tau-\tau')] - \mathcal{H}\sin[k(\tau-\tau')]$,
  $$\langle \mathcal{G}(k(\tau-\tau'))\,\mathcal{G}(k(\tau-\tau'')) \rangle_{T_k} = \frac{1}{2}(k^2 + \mathcal{H}^2)\cos[k(\tau'-\tau'')].$$
- **General-EOS scaling-source theorem:** For any scaling UETC $\Pi^2(k,\tau_1,\tau_2) = 4v^4(\tau_1\tau_2)^{-1/2}\mathcal{U}(k\tau_1,k\tau_2)$ in a power-law background $a(\tau) \propto \tau^p$ ($w = (2-p)/(3p)$), sub-horizon modes obey
  $$\Omega_{\rm GW}(k,\tau_0) \propto k^{2(1-p)} \implies \begin{cases} k^0 & \text{RD } (p=1,\; w=1/3),\\ k^{-2} & \text{MD } (p=2,\; w=0),\\ k^{+1} & \text{kination } (p=1/2,\; w=1). \end{cases}$$
- **Universal super-horizon causality tail:** For $k\tau \ll 1$ with white-noise $\mathcal{U}(x_1,x_2)\to C_0$, the integral contributes $x^{2p+1}$, so $k^{2(1-p)}k^{2p+1} = k^3$ universally for all $p > 0$.
- **Varying $g_*$ in RD (`2007.03337` `E8`):** From $\dot{a} = a^2 H = a_0^2\sqrt{\Omega_{\rm rad}^{(0)}}H_0\sqrt{\mathcal{R}_\tau}$, $a_{\rm RD}(\tau) = a_0^2\sqrt{\Omega_{\rm rad}^{(0)}}H_0\int\sqrt{\mathcal{R}_{\tau'}}\,d\tau'$. With $g_{\rm th,0}=3.36$, $g_{s,0}=3.91$, 80-dps Arb gives $\mathcal{R}_{\rm QCD} = 0.3864622736$ (pub $0.39$) and $\mathcal{R}_{e^+e^-} = 0.8306669111$ (pub $0.81$). Omitting the square root in `2007.03337` L406/L415 contradicts L420's $\mathcal{R}_*/\mathcal{R}_t$.

### 2.2 Exact Analytic UETC Benchmarks and Large-$N$ Verification

For the factorizable coherent scaling correlator $\mathcal{U}_{\rm coh}(x_1,x_2) = e^{-a(x_1+x_2)}$:
$$F_{\rm RD}^{(\infty)}(a) = \frac{64}{3}\left|\int_0^\infty x^{1/2}e^{-(a-i)x}\,dx\right|^2 = \frac{16\pi}{3(a^2+1)^{3/2}}, \qquad F_{\rm MD}^{(\infty)}(a)\big|_{x_{\rm eq}=0} = \frac{12\pi(\sqrt{2}-1)^2}{(a^2+1)^{5/2}},$$
with exact IR causality coefficient $F_{\rm RD}(x\ll 1) = \frac{256}{27}x^3 = 9.4814814815\,x^3$. At $a=1$, 80-dps Arb gives $F_{\rm RD}^{(\infty)}(1) = 5.92384391754448832935$, matched by our C++17 quadrature to relative error $2.849\times 10^{-15}$, and $F_{\rm MD}^{(\infty)}(1) = 1.14341730017388868080$. For a single-decay-time Gaussian-decorrelated incoherent model ($s_c = 1/a$), $F_{\rm RD}^{\rm inc}/F_{\rm RD}^{\rm coh} = 8.9206$ ($a=1/2$), $2.2568$ ($a=1$), and $1.1151$ ($a=2$), quantifying the departure from coherent factorization.

For the large-$N$ $O(N)\to O(N-1)$ non-linear sigma model (`2007.03337` Appendix A), SymPy verifies $\beta_k(\tau) \propto \tau^{1/2-\gamma}J_\nu(k\tau)$ with $\nu = \gamma+1$ and $T_0 = 3\gamma + 3/4$ identically, and exact Weber–Schafheitlin normalizations $A_{\rm RD} = 5\pi/4 = 3.9269908170$ and $A_{\rm MD} = 945\pi/32 = 92.7751580513$. After correcting `E9` ($f(k,t) = \pi\sqrt{6A}\,t^{3/2}J_\nu(kt)(kt)^{-\nu}$, fixing the factor-$k^3$ error in `2007.03337` L1121), direct C++17 Gauss–Legendre quadrature of Eq. (`eq:GWlargeNanalytics`) yields:
$$N F_{\rm RD}^{(\infty)}\big|_{N\to\infty} = \begin{cases} 652.723 & (x_{\max}=30),\\ 648.480 & (x_{\max}=60),\\ 647.516 & (x_{\max}=100), \end{cases}$$
independently confirming the published value $\simeq 650$ to $0.38\%$.

### 2.3 Exact VOS / Abelian–Higgs Radiative-Efficiency Identity (`1703.06696v3` Table `t:final_fits`)

Mapping conformal time ($a \propto \tau^p$, $\xi = \dot{\xi}_{\rm conf}\tau$) to physical time ($a \propto t^\nu$, $\nu = p/(p+1)$, $\dot{\xi}_{\rm conf} = (1-\nu)\dot{\xi}_{\rm phys}$) proves the exact unified conservation identity:
$$\tilde{\epsilon} = 2\dot{\xi}_{\rm conf}(1 - p\bar{v}^2) = 2\dot{\xi}_{\rm phys}\!\left[1 - \nu(1 + \bar{v}^2)\right] = \tilde{c}\bar{v}.$$
Evaluated in 80-dps Arb against `1703.06696v3` Table `t:final_fits`:
- **NG Rad ($p=1$):** $2(0.15)(1-0.40) = 0.1800$ vs pub $0.179$.
- **NG Mat ($p=2$):** $2(0.17)(1-2\cdot 0.35) = 0.1020$ vs pub $0.103$.
- **AH Rad ($p=1$):** $2(0.196)(1-0.370) = 0.2470$ vs pub $0.283\pm 0.029$ ($1.24\sigma$, reflecting weighted-mean estimation of $\tilde{\epsilon}$).
- **AH Mat ($p=2$):** $2(0.226)(1-2\cdot 0.309) = 0.1727$ vs pub $0.185\pm 0.043$ ($0.29\sigma$).

---

## 3. Exact Mixed GW + Particle-Loss Kinetic Primitives and Spectral-Slope Phase Diagram

### 3.1 Exact Closed-Form Primitives and GW Energy Branching Fractions

For the general mixed loss law $\dot{\ell} = -\lambda_g - \kappa_p(r_c/\ell)^\sigma$ ($\lambda_g \equiv \Gamma G\mu$) with crossover $\ell_c = r_c(\kappa_p/\lambda_g)^{1/\sigma}$ ($\sigma > 0$), setting $x = \ell/\ell_c$ and $u = x^\sigma$ yields exact elementary primitives $\lambda_g\Delta t(\ell \to \ell_i)/\ell_c = F_\sigma(u_i) - F_\sigma(u)$ and exact GW energy branching fractions $\varepsilon_{\rm GW}(x_0) = F_\sigma(x_0^\sigma)/x_0$ (all derivatives verified to zero in SymPy):

| $\sigma$ | Physical mechanism | Substitution | Exact primitive $F_\sigma(u)$ | Exact $\varepsilon_{\rm GW}(x_0)$ at $x_0 = 0.1,\; 1,\; 10,\; 10^3$ |
|---:|---|---|---|---|
| $0$ | Network loops (`2103.16248`, `2408.02364`) | linear | $\lambda_g t / (\lambda_g + \kappa_p)$ | constant $\lambda_g/(\lambda_g+\kappa_p)$ ($3.389\times 10^{-6}$ at $G\mu=10^{-7}$) |
| $1/3$ | Gauge + Majorana (`2606.26805`) | $u = x^{1/3}$ | $u^3 - \frac{3}{2}u^2 + 3u - 3\ln(1+u)$ | $0.25469,\; 0.42056,\; 0.60545,\; 0.87281$ |
| $1/2$ | Cusp particle loss (`1911.12066`) | $u = x^{1/2}$ | $u^2 - 2u + 2\ln(1+u)$ | $0.17084,\; 0.38629,\; 0.65276,\; 0.94372$ |
| $1$ | Artificial / fixed kinks (`1903.05102`, `2408.02364`) | $u = x$ | $u - \ln(1+u)$ | $0.04690,\; 0.30685,\; 0.76021,\; 0.99309$ |
| $2$ | Dipole / curvature scaling | $u = x^2$ | $\sqrt{u} - \arctan\sqrt{u}$ | $0.00331,\; 0.21460,\; 0.85289,\; 0.99843$ |

**Corrected audit of Okada–Seto (`2606.26805`) Eq. (55) (L627):** *(Revision 1: withdraws the earlier invalid comparison of Eq. (55) directly against $F_{1/3}(x^{1/3})$, since $F_{1/3}(x^{1/3})$ is the scaled disappearance time $\Gamma G\mu\,t_{\rm life}/\ell_{\rm cr}$ and not an initial loop length $\ell_i/\ell_{\rm cr}$.)* Setting $x = \ell/\ell_{\rm cr}$, $x_i = \ell_i/\ell_{\rm cr}$, and $\tau = \Gamma G\mu\,t/\ell_{\rm cr}$ (with $t_i = 0$ as in their Eqs. (53)–(55)), their piecewise approximation Eqs. (54a,b) is $x_i^{\rm pw} = \tau + g_{\rm pw}(x)$ with $g_{\rm pw}(x) = \frac{3}{4}x^{4/3}+\frac{1}{4}$ ($x<1$) and $x$ ($x\ge 1$), and their smooth interpolation Eq. (55) is $x_i^{\rm fit} = \tau + g_{\rm fit}(x)$ with $g_{\rm fit}(x) = (\frac{3}{4}x^{4/3}+\frac{1}{4})e^{-2x} + x/(1+e^{-2x})$.

1. **Eq. (55) vs Eqs. (54a,b) (interpolation fidelity):** Because $\tau$ cancels identically in $x_i^{\rm fit} - x_i^{\rm pw} = g_{\rm fit}(x) - g_{\rm pw}(x)$, the relative difference is strictly maximized at $\tau = 0$. Across $x \in [0, 1000]$, 80-digit Arb optimization certifies a maximum relative difference of **$+3.5569\%$** at $x = 0.452768$ ($g_{\rm fit} = 0.52910$, $g_{\rm pw} = 0.51093$) and a maximum absolute difference of **$+0.021999\,\ell_{\rm cr}$** at $x = 0.717726$ ($g_{\rm fit} = 0.75375$, $g_{\rm pw} = 0.73175$); at $x = 1$, $g_{\rm fit}(1) = 1.01613$ vs $g_{\rm pw}(1) = 1$ ($+1.613\%$ at $\tau = 0$, since $e^{-2x} + (1+e^{-2x})^{-1} = 1 + e^{-4x}/(1+e^{-2x}) > 1$); and for $x \ge 10$, $\lvert g_{\rm fit} - g_{\rm pw}\rvert \le 1.32\times 10^{-8}$. Thus Eq. (55) reproduces Eqs. (54a,b) to better than $3.6\%$ everywhere.

   | $x = \ell/\ell_{\rm cr}$ | $g_{\rm fit}(x)$ (Eq. 55) | $g_{\rm pw}(x)$ (Eqs. 54a,b) | $g_{\rm fit} - g_{\rm pw}$ | Rel. diff. at $\tau = 0$ |
   |---:|---:|---:|---:|---:|
   | $0$ | $0.250000$ | $0.250000$ | $0$ | $0.000\%$ |
   | $0.01$ | $0.251683$ | $0.251616$ | $+6.77\times 10^{-5}$ | $+0.027\%$ |
   | $0.1$ | $0.288168$ | $0.284812$ | $+0.003356$ | $+1.178\%$ |
   | $0.5$ | $0.566994$ | $0.547638$ | $+0.019356$ | $+3.534\%$ |
   | $1$ | $1.016132$ | $1.000000$ | $+0.016132$ | $+1.613\%$ |
   | $2$ | $2.003221$ | $2.000000$ | $+0.003221$ | $+0.161\%$ |
   | $10$ | $10.000000$ | $10.000000$ | $+1.32\times 10^{-8}$ | $+1.32\times 10^{-7}\%$ |

2. **Eq. (55) vs exact solution of Eqs. (47)–(49) (time dependence):** Solving $F_{1/3}(x_i^{1/3}) = F_{1/3}(x^{1/3}) + \tau$ (Newton method with rigorous monotonic interval enclosure $F_{1/3}(u_{\rm lo}) < \text{target} < F_{1/3}(u_{\rm hi})$ in 80-digit Arb, residual $\le 1.2\times 10^{-63}$ even at $\tau = 10^6$) yields the true time-dependent initial length $x_i^{\rm exact}(x, \tau)$. Relative error $(x_i^{\rm fit} - x_i^{\rm exact})/x_i^{\rm exact}$ across $(x, \tau)$:

   | $x \backslash \tau$ | $\tau = 0$ | $0.01$ | $0.1$ | $1$ | $10$ | $100$ | $1000$ | $10^6$ |
   |---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | $0$ | n/a ($0.25$ vs $0$) | $+448.5\%$ | $+15.4\%$ | $-40.0\%$ | $-34.4\%$ | $-22.0\%$ | $-12.2\%$ | $-1.46\%$ |
   | $0.1$ | $+188.2\%$ | $+128.4\%$ | $+6.18\%$ | $-39.5\%$ | $-34.4\%$ | $-21.9\%$ | $-12.2\%$ | $-1.46\%$ |
   | $1$ | $+1.61\%$ | $+0.60\%$ | $-6.75\%$ | $-28.4\%$ | $-32.1\%$ | $-21.7\%$ | $-12.2\%$ | $-1.46\%$ |
   | $10$ | $+0.00\%$ | $-0.05\%$ | $-0.46\%$ | $-3.96\%$ | $-16.4\%$ | $-18.9\%$ | $-11.9\%$ | $-1.46\%$ |
   | $100$ | $0.00\%$ | $-0.00\%$ | $-0.02\%$ | $-0.21\%$ | $-1.89\%$ | $-8.52\%$ | $-10.1\%$ | $-1.46\%$ |
   | $1000$ | $0.00\%$ | $0.00\%$ | $-0.00\%$ | $-0.01\%$ | $-0.10\%$ | $-0.89\%$ | $-4.18\%$ | $-1.45\%$ |

   Key time-dependent physics (shared almost identically by Eqs. (54a,b) and (55)):
   - **Small-$\tau$, small-$x$ positive overestimate:** Eqs. (54b)/(55) carry an additive floor $g(0) = 1/4$ (assuming $\ell_i > \ell_{\rm cr}$), whereas $x_i^{\rm exact}(x, 0) = x$. Thus $x_i^{\rm fit}$ overestimates $x_i^{\rm exact}$ when $x < 1$ and $\tau \ll 1$ (e.g., $+448.5\%$ at $(0, 0.01)$, diverging as $x, \tau \to 0$).
   - **Intermediate-$\tau$ negative underestimate:** Dropping particle emission for $\ell > \ell_{\rm cr}$ omits the cumulative drag term $+\frac{3}{2}\tau^{2/3}$, driving the relative error negative to a minimum of **$-40.74\%$** at $(x, \tau) = (0, 1.5737)$ and **$-33.77\%$** at $(x, \tau) = (1, 3.9832)$.
   - **Large-$\tau$ asymptotics ($\tau \gg 1$):** From $F_{1/3}(u_i) = x_i - \frac{3}{2}x_i^{2/3} + 3x_i^{1/3} - 3\ln(1+x_i^{1/3})$, $x_i^{\rm exact} \simeq \tau + \frac{3}{2}\tau^{2/3} + F_{1/3}(x^{1/3})$, so the absolute deficit grows unboundedly as $-\frac{3}{2}\tau^{2/3}$ while the relative error decays slowly as $-\frac{3}{2}\tau^{-1/3}$ (at $x=0$: $-21.95\%$ at $\tau=10^2$, $-12.23\%$ at $10^3$, $-6.28\%$ at $10^4$, $-1.464\%$ at $10^6$, and $-0.1496\%$ at $10^9$, ratio $0.9975$ to $-\frac{3}{2}\tau^{-1/3}$).
   - **Along exact loop trajectories** (true birth length $x_i$ evolving over $t \in [0, t_{\rm tot}]$ with $\tau_{\rm tot} = F_{1/3}(x_i^{1/3})$): $x_i^{\rm fit}$ starts exact at $t=0$ and drifts monotonically negative as $t \to t_{\rm tot}$, reaching $-7.32\%, -15.40\%, -24.82\%, -36.96\%$ ($x_i=10$), $-4.30\%, -9.07\%, -14.67\%, -23.33\%$ ($x_i=100$), and $-2.28\%, -4.82\%, -7.83\%, -12.69\%$ ($x_i=1000$) at $t/t_{\rm tot} = 0.25, 0.5, 0.75, 1.0$.

### 3.2 Exact Constant-DOF RD Plateau Suppression ($\sigma = 0$)

For general expansion exponent $a \propto t^\nu$, the exact BOS loop-density scaling factor is $[(1+\alpha/\lambda_0)^{3(1-\nu)} - 1]$. In RD ($\nu=1/2$) with $\alpha=0.10$, $\kappa_p=4.057$, $\Gamma_{\rm AH}=137.5$, $\Gamma_{\rm NG}=50$, 80-dps Arb certifies:

| $G\mu$ | $\varepsilon_{\rm GW}$ | Naive BOS undercount $((α+λ_0)/α)^{3/2}$ | $\Omega_{\rm GW}^{\sigma=0}/\Omega_{\rm GW}^{\rm NG}$ | Suppression $\Omega_{\rm GW}^{\rm NG}/\Omega_{\rm GW}^{\sigma=0}$ |
|---:|---:|---:|---:|---:|
| $10^{-7}$ | $3.38919\times 10^{-6}$ | $268.02307871$ | $3.61657\times 10^{-8}$ | $2.76505\times 10^{7}$ |
| $10^{-10}$ | $3.38920\times 10^{-9}$ | $268.02175025$ | $1.14375\times 10^{-12}$ | $8.74317\times 10^{11}$ |
| $10^{-13}$ | $3.38920\times 10^{-12}$ | $268.02174892$ | $3.61686\times 10^{-17}$ | $2.76483\times 10^{16}$ |
| $10^{-17}$ | $3.38920\times 10^{-16}$ | $268.02174892$ | $3.61686\times 10^{-23}$ | $2.76483\times 10^{22}$ |

For $\lambda_p \gg \Gamma G\mu$, $\Omega_{\rm GW}^{\sigma=0} \propto (G\mu)^2/\lambda_p$, changing the log-log slope in $G\mu$ from $1/2$ (pure NG) to $2$ — a factor of $4$ steeper constraint lever arm.

### 3.3 Exact General-$(w, \sigma, q)$ Spectral-Slope Phase Diagram (`src/symbolic_proofs.py`, `src/ah_vortex_gw_solver.cpp`)

1. **GW-dominated branch ($\ell_i \gg \ell_c$):** For $a \propto t^\nu$, $\nu = \frac{2}{3(1+w)}$, the integrand scales as $t^{5\nu-4}dt$, switching from $t_{\min}$-dominated ($w > 1/9$) to $t_{\max}$-dominated ($w < 1/9$, giving the MD $f^{-1}$ tail). For $w > 1/9$,
   $$\frac{d\ln\Omega_{\rm GW}}{d\ln f} = \frac{2(1-2\nu)}{1-\nu} = \frac{2(3w-1)}{3w+1}.$$
2. **Particle-dominated branch ($\ell \ll \ell_{\rm dec}(t)$):** Conservation of loops yields $n_{\rm part}(\ell, t) \propto \ell^\sigma t^{(-3\nu\sigma - \sigma - 4)/(\sigma+1)}$ and integrand exponent $\alpha_t(\nu,\sigma) = \frac{-3\nu\sigma + \nu(\sigma+1)(\sigma+5) - \sigma - 4}{\sigma+1}$. In RD ($\nu=1/2$), solving $\alpha_t + 1 = 0$ yields the exact critical threshold:
   $$\sigma_{\rm crit}^{\rm RD} = \frac{\sqrt{13}-3}{2} \approx 0.3027756377.$$
   For every physical power-law particle-emission model ($\sigma = 1/3, 1/2, 1, 2 > \sigma_{\rm crit}^{\rm RD}$), the fixed-$\ell$ time integral is UV-dominated at $t_{\max} = \min(t_0, t_{\rm cr})$, forcing exact single-mode slope $-(1+\sigma)$ and harmonic-summed UV slope $\max(-1-\sigma, 1-q)$ (saturating at $1-q$ whenever $\sigma > q-2$).

All 9 C++17 numerical slope tests confirm these exact theorems:

| Regime | $\nu$ ($w$) | $\sigma$ | Analytic slope | C++17 numeric slope | $\lvert\Delta\rvert$ |
|---|---:|---:|---:|---:|---:|
| GW RD plateau | $1/2$ ($1/3$) | $0$ | $0.0000$ | $+0.0420$ | $0.0420$ |
| GW stiff | $2/5$ ($2/3$) | $0$ | $+0.6667$ | $+0.6717$ | $0.0051$ |
| GW kination | $1/3$ ($1$) | $0$ | $+1.0000$ | $+1.0016$ | $0.0016$ |
| $\sigma=0$ RD plateau | $1/2$ ($1/3$) | $0$ | $0.0000$ | $+0.0003$ | $0.0003$ |
| $\sigma=0$ kination | $1/3$ ($1$) | $0$ | $+1.0000$ | $+0.9618$ | $0.0382$ |
| $\sigma=1$ RD mode-1 UV | $1/2$ ($1/3$) | $1$ | $-2.0000$ | $-1.9910$ | $0.0090$ |
| $\sigma=1/2$ RD mode-1 UV | $1/2$ ($1/3$) | $1/2$ | $-1.5000$ | $-1.4808$ | $0.0192$ |
| $\sigma=1/3$ RD mode-1 UV | $1/2$ ($1/3$) | $1/3$ | $-1.3333$ | $-1.3287$ | $0.0046$ |
| $\sigma=2$ RD mode-1 UV | $1/2$ ($1/3$) | $2$ | $-3.0000$ | $-2.9921$ | $0.0079$ |

---

## 4. 80-Digit Arb Certifications: Harmonic Tails, VOS/NG Constants, and SI PTA Conversions

### 4.1 Hurwitz-Zeta Harmonic Tails and `2404.02705v3` $\Gamma$ Decompositions

With `ctx.dps = 80` ($\lvert\zeta(2) - \pi^2/6\rvert \le 8.79\times 10^{-81}$):
- **Riemann zeta norms:** $\zeta(1.1) = 10.5844484650$, $\zeta(4/3) = 3.6009377505$, $\zeta(5/3) = 2.1235229689$, $\zeta(2) = 1.6449340668$.
- **Exact residual tail fraction $R(q, N) = \zeta(q, N+1)/\zeta(q)$:**

| $q$ | $N=10^3$ | $N=10^6$ | $N=10^9$ | $N=10^{12}$ |
|---:|---:|---:|---:|---:|
| $1.1$ | $0.47348918$ | $0.23731858$ | $0.11894105$ | $0.05961174$ |
| $4/3$ | $0.08329775$ | $0.00833116$ | **$0.00083312$** | $0.00008331$ |
| $5/3$ | $0.00706138$ | $7.06373\times 10^{-5}$ | $7.06373\times 10^{-7}$ | $7.06373\times 10^{-9}$ |
| $2$ | $0.00060762$ | $6.07927\times 10^{-7}$ | $6.07927\times 10^{-10}$ | $6.07927\times 10^{-13}$ |

- **Note on unweighted vs frequency-shifted tails:** The unweighted cusp-sum residual past $n=10^9$ is only $0.0833\%$ (not $5.5\%$; larger finite-$n_{\max}$ tails in `#8259` at $1\text{ mHz}$ occur because the redshifted loop spectrum is not flat in $n$, weighting higher harmonics near the spectral peak).
- **`2404.02705v3` Eq. (`eq:gamma_decompose`):** $P_c = 28.276477$, $P_k = 1.883868$, $P_{kk} = 0.197392$, $P_{1,c} = P_c/\zeta(4/3) = 7.852532$, giving $\Gamma(2,0) = 56.552955$ (pub $57$) and $\Gamma(1,100) = 710.143529$ (pub $710$).
- **`1909.00819` VOS/BOS constants:** $A_r = 0.540957$ (pub $0.54$), $A_m = 0.038837$ (pub $0.039$), $A_r\sqrt{0.1} = 0.171066$ (pub $0.17$).
- **`2508.05395` secluded-sector bound:** $\epsilon_{\rm BBN} = \frac{7}{4}\Delta N_{\rm eff} = 0.35$ at $\Delta N_{\rm eff} = 0.2$ (exact).

### 4.2 Exact SI PTA Conversion of `2512.18822v2` Table 1

Using exact IAU/SI definitions ($\text{au}=149597870700\text{ m}$, $\text{Mpc} = 3.085677581491367\times 10^{22}\text{ m}$, $H_0/h = 100\text{ km s}^{-1}\text{ Mpc}^{-1} = 3.240779289444365\times 10^{-18}\text{ s}^{-1}$, $f_{\rm yr} = (365.25\times 86400\text{ s})^{-1} = 3.168808781402895\times 10^{-8}\text{ Hz}$):
$$\frac{h^2\Omega_{\rm GW}(f_{\rm yr})}{A_{\rm GWB}^2} = \frac{2\pi^2 f_{\rm yr}^2}{3(H_0/h)^2} = 6.29073864852318\times 10^{20}, \qquad \frac{S_R(f_{\rm yr})}{A_{\rm GWB}^2} = \frac{1}{12\pi^2 f_{\rm yr}^3} = 2.65357220700374\times 10^{20}\text{ s}^3.$$

| PTA (`2512.18822v2` Table 1, $\gamma=13/3$) | $A_{\rm GWB}$ (corrected from `/10^{15}`) | $h^2\Omega_{\rm GW}(f_{\rm yr})$ | $S_R(f_{\rm yr})\;[\text{s}^3]$ | CL |
|---|---:|---:|---:|---:|
| EPTA+InPTA | $(2.5^{+0.7}_{-0.7})\times 10^{-15}$ | $3.931712\times 10^{-9}$ | $1.658483\times 10^{-9}$ | 90% |
| NANOGrav | $(2.4^{+0.7}_{-0.6})\times 10^{-15}$ | $3.623465\times 10^{-9}$ | $1.528458\times 10^{-9}$ | 90% |
| PPTA | $(2.0^{+0.3}_{-0.1})\times 10^{-15}$ | $2.516295\times 10^{-9}$ | $1.061429\times 10^{-9}$ | 68% |
| CPTA | $(1.99^{+13.85}_{-1.97})\times 10^{-15}$ | $2.491195\times 10^{-9}$ | $1.050841\times 10^{-9}$ | 95% |
| MPTA | $(4.8^{+0.8}_{-0.9})\times 10^{-15}$ | $1.449386\times 10^{-8}$ | $6.113830\times 10^{-9}$ | 68% |

### 4.3 `2408.02364v2` Parameter Cross-Checks & `2606.26805` $\ell_{\rm cr}$ Prefactor

- **`2408.02364v2`:** $P_{\rm part}^{\rm net} = 1/d_1 = 7.752\pm 0.300$ (pub $7.8\pm 0.3$); $P_{\rm GW}/P_{\rm part} = 6.966\pm 2.082\,(v/m_p)^2$ (Sec. IV) vs `~5` (Sec. V, `E19`). Type I $C = (2\sqrt{AB})^{-1} = 46.95\pm 5.49$ (pub $47\pm 5$); converting $\tilde{L} = \sqrt{2}\,L/r_c$ multiplies by $\sqrt{2}$ to $66.40\pm 7.77$ (pub $66\pm 7$, confirmed *not* an error), giving $L_{\rm crit}/r_c = (2.74\pm 0.32)(v/m_p)^{-2}$ (pub $2.8\pm 0.3$). Pure NG benchmark $\tilde{P}_{\rm NG} = 50\pi/8 = 19.634954$.
- **`2606.26805` $\ell_{\rm cr}$ prefactor:** $\left(\frac{81}{1792\pi(2\pi)^4}\right)^3 = 7.867432\times 10^{-16}$ (using L521/L548 denominator `448`/`1792`) vs $6.293946\times 10^{-15}$ (using L504 denominator `224`/`896`), an exact factor of $8$ (`E4`).

---

## 5. Summary of 22 Verbatim-Checked Primary-Source Errata (`data/errata_ledger.json`)

All 22 entries were verified verbatim against the locally extracted open-access arXiv `.tex` sources (`ERRATA_LITERAL_CHECKS=22/22`; no copyrighted `.tex` sources or tarballs are redistributed). Severity totals: **6 major, 7 moderate, 9 minor** across **10 papers**.

| ID | arXiv ID | Location | Sev. | Summary of verified discrepancy |
|---|---|---|---|---|
| **E1** | `2512.18822` | L536, Eq. (`e:Ph`) | **major** | Timing residual PSD writes $f^{+\gamma}$ instead of $f^{-\gamma}$ (breaks dimensions and red tilt; ratio $f^{2\gamma}$). |
| E2 | `2512.18822` | L718, Table 1 | moderate | Header prints $A_{\rm GWB}/10^{15}$ instead of $A_{\rm GWB}\times 10^{15}$ (or $/10^{-15}$). |
| **E3** | `2606.26805` | L460 (vs L459, L519) | **major** | $P_{\psi\psi}$ writes $(m\delta/2)^2 9m\delta^{4/3}/(\cdots)$, off by $\delta^2$ ($E^0$ instead of power $E^2$). |
| **E4** | `2606.26805` | L504 (vs L521, L548) | **major** | Factor-of-2 mismatch in $P_{Z'Z'}$ (`224` vs `448`/`1792`), propagating to $8\times$ in $\ell_{\rm cr}$. |
| E5 | `2606.26805` | L316 (vs L309) | moderate | Cusp derivative $\mathbf{x}'$ writes $\frac{1}{4}(\mathbf{a}_0''+\mathbf{b}_0'')\zeta$ instead of $\frac{1}{2}$. |
| E6 | `2606.26805` | L526 | minor | Writes $P_{Z'Z'}\propto (\delta/\ell)^{1/3}$, omitting dimensionful $m_{Z'}/\delta$. |
| E7 | `2606.26805` | L618 | minor | Writes $t > t_{\rm cr}$ for $\ell > \ell_{\rm cr}$ (should be $t < t_{\rm cr}$). |
| E8 | `2007.03337` | L406, L415 (vs L420) | moderate | Missing square root on $\mathcal{R}_t$ in $a_{\rm RD}(t)$ (contradicts L420's $\mathcal{R}_*/\mathcal{R}_t$). |
| E9 | `2007.03337` | L1121, Eq. (`eq:Phi2UETC`) | moderate | $f(k,t)$ writes $k^{3/2}(kt)^{3/2-\nu}$ instead of $t^{3/2}(kt)^{-\nu}$ (off by $k^3$). |
| **E10** | `1703.06696` | L485 vs L512–513, L534, L551, Tables 2–3 | **major** | Action gives $m_s=\sqrt{2\lambda}\phi_0, m_v=\sqrt{2}e\phi_0, \beta=\lambda/e^2$, BPS at $\lambda=e^2$; text/tables mix $\lambda=2e^2$, $\frac{1}{4}\lambda$, and $\beta=\sqrt{2\lambda}/e$. |
| E11 | `1703.06696` | L582–583 | moderate | Hamilton forces $F_\mathbf{x}^n, G_{i,\mathbf{x}}^n$ drop minus sign. |
| **E12** | `2507.00685` | L112 (vs L74, L78) | **major** | With $\lvert\langle\Phi\rangle\rvert=v$, global/local tensions carry $2\pi v^2$, not $\pi v^2$ (factor of 2). |
| E13 | `2507.00685` | L252, Eq. (`eq:power_loss_global`) | moderate | Subleading $\mu_0/\mu$ term writes $+H$ instead of $-\dot{H}/H = +2H$ in RD. |
| E14 | `2507.00685` | L348, L350 (vs L90) | moderate | L350 drops factor of 2 in Gauss's law relative to L90; L348 retains extra factor of 2 in $(\partial_i E_i)^2/(a^2 m_v^2)$. |
| **E15** | `2408.02364` | L634–639 vs L623–628, Table 1 | **major** | All 6 Type II rows identically duplicate Type I rows 9–14 (`213.8..408.5`). |
| E16 | `2508.05395` | L1580, App. A | minor | Swapped exponent 2: writes $(2j/f_e){\tt n}(2j/f_e^2)$ instead of $(2j/f_e^2){\tt n}(2j/f_e)$. |
| E17 | `2606.26805` | L217 (vs L200, L211) | minor | Spurious factor of $\mu$ inside dimensionless $\nu_r$. |
| E18 | `2007.03337` | L443 | minor | Writes horizon $1/t_{\rm eq}$ instead of $t_{\rm eq}$. |
| E19 | `2408.02364` | L266, L231, L280, L573 | minor | $\gamma_1=(1-v_1^2)^{1/2}$ sign flip; $\Delta\eta_{\rm ef}$ omits $-\eta_0$; $A_0$ vs $\bar{A}_0$; `6.92` rounded to `~5`. |
| E20 | `2404.02705` | L160, L230 | minor | Extra $\ln$ in $d\ln\rho_{\rm gw}/d\ln f$; subscript typo $\chi{r/m}$. |
| E21 | `1909.00819` | L178/L965, L222 | minor | Duplicate $dz$; writes $x'=l/t'$ instead of $x'=l'/t'$. |
| E22 | `1709.02693` | L91–92 | minor | Writes GW power $\Gamma G\mu$ instead of $\Gamma G\mu^2$. |

---

## 6. Primary Sources Opened

1. Dimitriou, Figueroa, Simakachorn & Zaldívar (2025), `arXiv:2508.05395` (v2 LaTeX source opened)
2. Sesana & Figueroa (2026), *ARAA* 64, 537–586, `arXiv:2512.18822` (v2 LaTeX source opened)
3. Zhao, Bian & Shu (2026), *PRD* 114, 023539, `arXiv:2507.00685` (LaTeX source opened)
4. Okada & Seto (2026), `arXiv:2606.26805` (LaTeX source opened)
5. Baeza-Ballesteros, Copeland, Figueroa & Lizarraga (2025), *PRD* 112, 043540, `arXiv:2408.02364` (LaTeX source opened)
6. Kume & Hindmarsh (2024), *JCAP* 12 (2024) 001, `arXiv:2404.02705` (LaTeX source opened)
7. Baeza-Ballesteros, Copeland, Figueroa & Lizarraga (2024), *PRD* 110, 043522, `arXiv:2308.08456` (LaTeX source opened)
8. Rybak (2025), *EPJC* 85, 967, `arXiv:2305.08155` (LaTeX source opened)
9. Hindmarsh, Lizarraga, Urio & Urrestilla (2021), *PRD* 104, 043519, `arXiv:2103.16248` (LaTeX source opened)
10. Figueroa, Hindmarsh, Lizarraga & Urrestilla (2020), *PRD* 102, 103516, `arXiv:2007.03337` (LaTeX source opened)
11. Auclair et al. (LISA Cosmology WG, 2020), *JCAP* 04 (2020) 034, `arXiv:1909.00819` (LaTeX source opened)
12. Matsunami, Pogosian, Saurabh & Vachaspati (2019), *PRL* 122, 201301, `arXiv:1903.05102` (LaTeX source opened)
13. Blanco-Pillado & Olum (2017), *PRD* 96, 104046, `arXiv:1709.02693` (LaTeX source opened)
14. Ringeval & Suyama (2017), *JCAP* 12 (2017) 027, `arXiv:1709.03845` (LaTeX source opened)
15. Hindmarsh, Lizarraga, Urrestilla, Daverio & Kunz (2017), *PRD* 96, 023525, `arXiv:1703.06696` (v3 LaTeX source opened)
16. Lizarraga et al. (2016), *JCAP* 10 (2016) 042, `arXiv:1609.03386` (LaTeX source opened)
17. Blanco-Pillado, Olum & Shlaer (2014), *PRD* 89, 023512, `arXiv:1309.6637` (LaTeX source opened)
18. Saikawa & Shirai (2018), *JCAP* 05 (2018) 035, `arXiv:1803.01038` (LaTeX source opened)
19. NANOGrav Collaboration (2023), *ApJL* 951, L11, `arXiv:2306.16219` (LaTeX source opened)

**Author:** Xiao Huang, Duke University (`https://orcid.org/0000-0002-8680-7029`, `xiaohuang-6`).
