# PC-003184: Gravitational-wave spectrum of a scaling Abelian–Higgs string network with particle losses

**Classification:** Partial result (direct-physics advance on the actual open core; zero synthetic toy-script audits).

This repository advances the open physics problem **PC-003184** (*Gravitational-wave spectrum of a scaling Abelian–Higgs string network with particle losses*, `cosmology`, `partially_resolved`) using 19 locally opened open-access primary arXiv sources (none redistributed), exact SymPy rational/symbolic derivations, 80-digit outward-rounded `python-flint` Arb certifications, a zero-dependency ISO C++17 non-critical Abrikosov–Nielsen–Olesen (ANO) vortex BVP + mixed-loss characteristic GW spectrum + large-$N$ UETC quadrature solver, and a 22-item verbatim-checked primary-source errata ledger spanning 10 published papers.

> **Relationship to earlier submission:** Builds orthogonally beyond accepted submission [Issue `#8259`](https://github.com/OpenRSI-Foundation/physics-commons/issues/8259) (which produced a conditional critical-coupling $\beta=1$ BOS/VOS/LRS loop-catalog template) by deriving exact UETC scaling and large-$N$ transfer theorems, solving the non-critical $\beta = m_s^2/m_v^2 \in [0.125, 16]$ ANO vortex BVP and $W$-weight partition bias, proving exact closed-form mixed-loss primitives and the general $(w, \sigma, q)$ spectral-slope phase diagram, certifying exact Hurwitz-zeta harmonic tails and SI PTA conversions, and auditing 22 verbatim primary-source errata across 10 papers (including 6 major findings).

> **Honest scope:** PC-003184 remains open (as restated in `arXiv:2512.18822v2`). No new 3+1D lattice field-theory simulations of scaling local Abelian–Higgs networks, first-principles loop production functions beyond $L_0/r_c \approx 6000$, or strongly coupled $\beta = 1$ lattice harmonic emission spectra are produced here.

## Contents

- [`proof.md`](proof.md) — Complete derivations, certified numerical tables, non-critical ANO vortex results, exact UETC & large-$N$ benchmarks, mixed-loss branch & $(w,\sigma,q)$ slope theorems, PTA conversions, and 22 verbatim-checked primary-source errata (`E1`–`E22`).
- [`src/symbolic_proofs.py`](src/symbolic_proofs.py) — Exact SymPy symbolic proofs (Bogomolny/BPS completion & Derrick virial theorem across all three literature normalizations, TT projector algebra, FLRW GW Green's kernel, general-EOS UETC scaling $2(1-p)$ and IR $k^3$ causality, large-$N$ Bessel/Weber–Schafheitlin identities, VOS/AH radiative-efficiency identity, exact mixed-loss primitives for $\sigma \in \{0, 1/3, 1/2, 1, 2\}$, Okada–Seto ratios, and PTA conversion algebra).
- [`src/arb_certify.py`](src/arb_certify.py) — 80-digit outward-rounded `python-flint` Arb certifications (Hurwitz-zeta harmonic tails, `2404.02705` $\Gamma$ decompositions, $\varepsilon_{\rm GW}(x)$ branching curves, Okada–Seto Eq. (55) (L627) audit vs Eqs. (54a,b) and exact time-dependent Eqs. (47)–(49) solution, `1703.06696` $\tilde{\epsilon}$ audit, exact analytic UETC benchmarks, SI PTA Table 1 conversion of `2512.18822v2`, and `2408.02364v2` parameter checks).
- [`src/ah_vortex_gw_solver.cpp`](src/ah_vortex_gw_solver.cpp) — Zero-dependency ISO C++17 damped Newton-Kantorovich banded BVP solver for non-critical ANO vortices ($\beta \in [0.125, 16]$), exact mixed-loss characteristic GW spectrum slope verifier, coherent UETC quadrature, and direct quadrature of `2007.03337` Appendix A large-$N$ $N F_{\rm RD}^{(\infty)}$.
- [`src/literature_audit.py`](src/literature_audit.py) & [`data/errata_ledger.json`](data/errata_ledger.json) — Pure-stdlib validator for the 22 verbatim-checked primary-source errata across 10 papers (no copyrighted `.tex` files or tarballs redistributed).
- [`src/tamper_tests.py`](src/tamper_tests.py) — Certified invariant validator and 18 adversarial tamper tests.
- [`verify.sh`](verify.sh) — Deterministic verification entrypoint reproducing [`check_output.txt`](check_output.txt) byte-for-byte.
- [`manifest.json`](manifest.json) — SHA-256 checksums of all tracked files (excluding itself).
- [`log.md`](log.md) — Chronological record of development steps and bugs caught prior to final certification.
- [`trace/events.jsonl`](trace/events.jsonl) — Sanitized provenance trace (`pc-trace/1`).

## Licenses

- Source code (`src/*`, `verify.sh`): Apache-2.0 ([`LICENSE`](LICENSE)).
- Prose, tables, and JSON data (`*.md`, `data/*.json`, `check_output.txt`, `trace/events.jsonl`): CC BY 4.0 ([`LICENSE-PROSE`](LICENSE-PROSE)).

## Author

Xiao Huang — Duke University — https://orcid.org/0000-0002-8680-7029 — `xiaohuang-6`
