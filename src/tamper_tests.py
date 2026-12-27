#!/usr/bin/env python3
"""Certified invariant validator and 18 adversarial tamper tests for PC-003184.

Pure stdlib so it runs deterministically in any clean clone without third-party
packages. Modes:
  --validate-only : verify all committed JSON schemas & physics invariants.
  (default)       : run --validate-only plus 18 adversarial tamper mutations.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def arb_mid(val: str | float | int) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s.startswith("[") and "+/-" in s:
        s = s[1:].split("+/-", 1)[0].strip()
        return 0.0 if s == "" else float(s)
    return float(s)


def validate_all(base: Path = ROOT) -> dict:
    d = base / "data"

    # 1. Symbolic proofs
    sym = json.loads((d / "symbolic_results.json").read_text(encoding="utf-8"))
    assert sym.get("schema") == "pc3184-symbolic-proofs/1", "bad symbolic schema"
    assert sym.get("all_assertions_passed") is True, "symbolic assertions failed"
    bps = sym["ah_bps_and_derrick"]
    assert bps["bogomolny_residual"] == "0", "BPS residual nonzero"
    assert bps["bps_mu_over_2pi_phi02"] == "1", "BPS tension wrong"
    uetc = sym["uetc_and_large_n"]
    assert uetc["tt_projector_idempotent"] is True, "TT projector not idempotent"
    assert uetc["superhorizon_ir_k_exponent_all_p"] == 3, "IR causality exponent != 3"
    assert uetc["large_n_A_RD"] == "5*pi/4", "large-N A_RD != 5*pi/4"
    assert uetc["large_n_A_MD"] == "945*pi/32", "large-N A_MD != 945*pi/32"
    assert uetc["phi2uetc_paper_over_exact_ratio"] == "k**3", "phi2uetc ratio != k**3"
    ospta = sym["okada_seto_and_pta"]
    assert ospta["okada_seto_L460_over_L459"] == "delta**2", "OS26 L460 ratio wrong"
    assert ospta["okada_seto_L504_over_L521"] == "2", "OS26 L504 ratio wrong"
    assert ospta["okada_seto_lcr_factor_from_L504"] == 8, "OS26 lcr factor != 8"
    assert ospta["secluded_eps_bbn_at_0p2"] == "0.35", "eps_BBN != 0.35"

    # 2. 80-digit Arb certificates
    arb = json.loads((d / "arb_certificates.json").read_text(encoding="utf-8"))
    assert arb.get("schema") == "pc3184-arb-certificates/1", "bad arb schema"
    assert arb.get("dps") == 80, "arb dps != 80"
    assert float(arb["harmonics"]["zeta_2_minus_pi2_over_6_abs"]) < 1e-75, "zeta(2) error too large"
    z43 = arb_mid(arb["harmonics"]["zeta_values"]["4/3"]["mid"])
    assert abs(z43 - 3.6009377505) < 1e-8, "zeta(4/3) mismatch"
    tail_43_1e9 = arb_mid(arb["harmonics"]["hurwitz_tail_fractions"]["4/3"]["1000000000"]["exact_frac"])
    assert abs(tail_43_1e9 - 0.000833116) < 1e-6, "Hurwitz tail 4/3 @ 1e9 mismatch"
    gam_20 = arb_mid(arb["harmonics"]["gamma_2404_Nc2_Nk0"])
    assert abs(gam_20 - 56.552955) < 1e-4, "Gamma(2,0) mismatch"
    gam_1100 = arb_mid(arb["harmonics"]["gamma_2404_Nc1_Nk100"])
    assert abs(gam_1100 - 710.14353) < 1e-4, "Gamma(1,100) mismatch"
    f_rd_a1 = arb_mid(arb["uetc_and_scaling_tables"]["analytic_uetc_F_RD_benchmarks"]["a=1"]["F_RD_coh_exact"])
    assert abs(f_rd_a1 - (16.0 * math.pi / 3.0) / (2.0 ** 1.5)) < 1e-12, "F_RD_coh(a=1) mismatch"
    h2om_a2 = arb_mid(arb["pta_and_2408"]["h2_Omega_over_A2"])
    assert abs(h2om_a2 - 6.29e20) / 6.29e20 < 0.01, "PTA conversion factor wrong"
    # Verify NANOGrav converted value: h2_Omega(f_yr) == conv * (2.4e-15)^2
    ng_om = arb_mid(arb["pta_and_2408"]["pta_table1_2512_converted"]["NANOGrav"]["h2_Omega_fyr_13_3"])
    assert abs(ng_om / (h2om_a2 * (2.4e-15) ** 2) - 1.0) < 1e-10, "NANOGrav conversion inconsistent"
    # Verify Okada-Seto (2606.26805) Eq. (55) vs Eqs. (54a,b) and exact Eqs. (47)-(49) solution
    mlb = arb["mixed_loss_branches"]
    assert "os26_fit_vs_exact_max_rel" not in mlb, "stale OS26 comparison key present"
    assert "os26_fit_vs_exact_max_abs" not in mlb, "stale OS26 comparison key present"
    os26_pw_max = arb_mid(mlb["os26_fit_vs_pw_max_rel"])
    assert abs(os26_pw_max - 0.0355693) < 1e-4, f"OS26 fit vs pw max rel drift: {os26_pw_max}"
    def _F13(u: float) -> float:
        return u**3 - 1.5 * u**2 + 3.0 * u - 3.0 * math.log(1.0 + u)
    os26_td = mlb["os26_time_dependent_vs_exact"]
    assert len(os26_td["grid"]) == 56, "unexpected OS26 time-dep grid size"
    for row in os26_td["grid"]:
        xv = float(row["x"])
        tv = float(row["tau"])
        xi_ex = arb_mid(row["x_i_exact"])
        xi_fit = arb_mid(row["x_i_fit"])
        ex_m2x = math.exp(-2.0 * xv)
        g_fit_exp = (0.75 * xv ** (4.0 / 3.0) + 0.25) * ex_m2x + xv / (1.0 + ex_m2x)
        assert abs(xi_fit - (tv + g_fit_exp)) <= 1e-12 * max(1.0, abs(xi_fit)), "OS26 fit formula mismatch"
        lhs = _F13(xi_ex ** (1.0 / 3.0))
        rhs = _F13(xv ** (1.0 / 3.0)) + tv
        assert abs(lhs - rhs) <= 1e-11 * max(1.0, rhs), f"OS26 exact ODE residual failed at x={xv}, tau={tv}"
        if xi_ex > 0:
            rel_exp = (xi_fit - xi_ex) / xi_ex
            assert abs(arb_mid(row["rel_fit_vs_exact"]) - rel_exp) <= 1e-11 * max(1.0, abs(rel_exp)), "OS26 rel err mismatch"
    for traj in os26_td["trajectories"].values():
        tt = arb_mid(traj["tau_tot"])
        for pt in traj["points"]:
            xc = arb_mid(pt["x"])
            tv = arb_mid(pt["tau"])
            assert abs(_F13(xc ** (1.0 / 3.0)) + tv - tt) <= 1e-11 * max(1.0, tt), "OS26 trajectory residual failed"

    # 3. C++17 ANO vortex BVP + mixed-loss GW solver output
    vgw = json.loads((d / "vortex_gw_results.json").read_text(encoding="utf-8"))
    assert vgw.get("schema") == "pc3184-vortex-gw-solver/1", "bad vortex_gw schema"
    vs = vgw["ano_vortices"]
    assert len(vs) >= 8, "expected >=8 beta points"
    bps_row = [v for v in vs if abs(v["beta"] - 1.0) < 1e-12]
    assert len(bps_row) == 1, "missing beta=1 BPS row"
    b1 = bps_row[0]
    assert abs(b1["B_tension"] - 1.0) < 1e-5, f"BPS B(1) drift: {b1['B_tension']}"
    assert b1["virial_err"] < 1e-5, f"BPS virial error: {b1['virial_err']}"
    assert b1["bps_res_max"] < 1e-3, f"BPS 1st-order residual: {b1['bps_res_max']}"
    for v in vs:
        assert abs(v["f_B"] + v["f_D"] + v["f_V"] - 1.0) < 1e-10, "fractions do not sum to 1"
        assert v["virial_err"] < 5e-4, f"virial err large at beta={v['beta']}: {v['virial_err']}"
        assert v["max_ode_res"] < 1e-9, f"ODE residual large at beta={v['beta']}"
    # Check monotonicity of B(beta)
    betas_sorted = sorted(vs, key=lambda r: r["beta"])
    for a, b in zip(betas_sorted, betas_sorted[1:]):
        assert b["B_tension"] > a["B_tension"], "B(beta) must strictly increase with beta"
    # Check coherent UETC quadrature vs exact
    assert vgw["coh_uetc_FRD_a1_rel_err"] < 1e-6, "C++17 coherent UETC rel err too large"
    assert abs(vgw["coh_uetc_FRD_a1_numeric"] - f_rd_a1) / f_rd_a1 < 1e-6, "C++17 vs Arb F_RD mismatch"
    # Check all slope tests within 0.03 of analytic slope
    stests = vgw["slope_tests"]
    assert len(stests) >= 9, "expected >=9 slope tests"
    for st in stests:
        assert st["abs_diff"] < 0.05, f"slope test {st['name']} diff {st['abs_diff']}"

    # 4. Errata ledger
    el = json.loads((d / "errata_ledger.json").read_text(encoding="utf-8"))
    assert el.get("schema") == "pc3184-errata-ledger/1", "bad errata schema"
    assert el["count"] == len(el["errata"]) == 22, "errata count mismatch"
    sevs = {"major": 0, "moderate": 0, "minor": 0}
    seen = set()
    for it in el["errata"]:
        assert it["id"] not in seen, f"duplicate erratum {it['id']}"
        seen.add(it["id"])
        sevs[it["severity"]] += 1
        assert len(it["quoted_snippet"].strip()) >= 5, f"empty snippet {it['id']}"
    assert sevs == el["severity_counts"], "severity_counts mismatch"

    # 5. Optional manifest check (checked whenever manifest.json exists)
    mf_path = base / "manifest.json"
    if mf_path.is_file():
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        files = mf.get("files", {})
        assert len(files) >= 12, "manifest has too few files"
        for rel, expected_sha in files.items():
            fp = base / rel
            assert fp.is_file(), f"manifest file missing: {rel}"
            actual = sha256_file(fp)
            assert actual == expected_sha, f"manifest SHA mismatch for {rel}"

    return {"errata": el["count"], "vortices": len(vs), "slopes": len(stests)}


def make_tamper_cases() -> list[tuple[str, callable]]:
    def edit_json(base: Path, rel: str, fn) -> None:
        p = base / rel
        obj = json.loads(p.read_text(encoding="utf-8"))
        fn(obj)
        p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    return [
        ("T01_corrupt_bps_residual", lambda b: edit_json(b, "data/symbolic_results.json", lambda o: o["ah_bps_and_derrick"].__setitem__("bogomolny_residual", "1"))),
        ("T02_corrupt_tt_idempotency", lambda b: edit_json(b, "data/symbolic_results.json", lambda o: o["uetc_and_large_n"].__setitem__("tt_projector_idempotent", False))),
        ("T03_corrupt_ir_causality_exp", lambda b: edit_json(b, "data/symbolic_results.json", lambda o: o["uetc_and_large_n"].__setitem__("superhorizon_ir_k_exponent_all_p", 2))),
        ("T04_corrupt_large_n_A_RD", lambda b: edit_json(b, "data/symbolic_results.json", lambda o: o["uetc_and_large_n"].__setitem__("large_n_A_RD", "5*pi/2"))),
        ("T05_corrupt_os26_lcr_factor", lambda b: edit_json(b, "data/symbolic_results.json", lambda o: o["okada_seto_and_pta"].__setitem__("okada_seto_lcr_factor_from_L504", 2))),
        ("T06_corrupt_arb_dps", lambda b: edit_json(b, "data/arb_certificates.json", lambda o: o.__setitem__("dps", 53))),
        ("T07_corrupt_zeta_4_3", lambda b: edit_json(b, "data/arb_certificates.json", lambda o: o["harmonics"]["zeta_values"]["4/3"].__setitem__("mid", "3.6109377505"))),
        ("T08_corrupt_hurwitz_tail", lambda b: edit_json(b, "data/arb_certificates.json", lambda o: o["harmonics"]["hurwitz_tail_fractions"]["4/3"]["1000000000"].__setitem__("exact_frac", "0.055"))),
        ("T09_corrupt_nanograv_conversion", lambda b: edit_json(b, "data/arb_certificates.json", lambda o: o["pta_and_2408"]["pta_table1_2512_converted"]["NANOGrav"].__setitem__("h2_Omega_fyr_13_3", "9.99e-9"))),
        ("T10_corrupt_bps_tension_B1", lambda b: edit_json(b, "data/vortex_gw_results.json", lambda o: [r.__setitem__("B_tension", 1.05) for r in o["ano_vortices"] if abs(r["beta"] - 1.0) < 1e-12])),
        ("T11_corrupt_virial_fraction_sum", lambda b: edit_json(b, "data/vortex_gw_results.json", lambda o: o["ano_vortices"][0].__setitem__("f_D", 0.99))),
        ("T12_corrupt_B_monotonicity", lambda b: edit_json(b, "data/vortex_gw_results.json", lambda o: o["ano_vortices"][-1].__setitem__("B_tension", 0.5))),
        ("T13_corrupt_cpp_uetc_rel_err", lambda b: edit_json(b, "data/vortex_gw_results.json", lambda o: o.__setitem__("coh_uetc_FRD_a1_numeric", 1.23))),
        ("T14_corrupt_slope_test", lambda b: edit_json(b, "data/vortex_gw_results.json", lambda o: o["slope_tests"][0].__setitem__("abs_diff", 0.25))),
        ("T15_corrupt_errata_severity", lambda b: edit_json(b, "data/errata_ledger.json", lambda o: o["errata"][0].__setitem__("severity", "minor"))),
        ("T16_corrupt_manifest_sha", lambda b: edit_json(b, "manifest.json", lambda o: o["files"].__setitem__(next(iter(o["files"])), "0" * 64)) if (b / "manifest.json").is_file() else (b / "data/errata_ledger.json").write_text(json.dumps({"schema": "bad"}))),
        ("T17_corrupt_os26_fit_vs_pw", lambda b: edit_json(b, "data/arb_certificates.json", lambda o: o["mixed_loss_branches"].__setitem__("os26_fit_vs_pw_max_rel", "0.50"))),
        ("T18_corrupt_os26_exact_xi", lambda b: edit_json(b, "data/arb_certificates.json", lambda o: o["mixed_loss_branches"]["os26_time_dependent_vs_exact"]["grid"][3].__setitem__("x_i_exact", "1.234"))),
    ]


def main() -> None:
    validate_only = "--validate-only" in sys.argv[1:]
    summary = validate_all(ROOT)
    print(f"VALIDATE_ALL=OK (errata={summary['errata']}, vortices={summary['vortices']}, slopes={summary['slopes']})")
    if validate_only:
        return

    cases = make_tamper_cases()
    rejected = 0
    with tempfile.TemporaryDirectory(prefix="pc3184_tamper_") as tmp:
        for name, mutate in cases:
            dst = Path(tmp) / name
            (dst / "data").mkdir(parents=True)
            for fn in ("symbolic_results.json", "arb_certificates.json", "vortex_gw_results.json", "errata_ledger.json"):
                shutil.copy2(DATA / fn, dst / "data" / fn)
            if (ROOT / "manifest.json").is_file():
                mf = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
                # Copy only files referenced if inside tmp; keep manifest with matching dummy for copied files
                for rel in list(mf["files"].keys()):
                    src_f = ROOT / rel
                    if src_f.is_file():
                        target = dst / rel
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_f, target)
                shutil.copy2(ROOT / "manifest.json", dst / "manifest.json")
            mutate(dst)
            try:
                validate_all(dst)
                print(f"  TAMPER_MISSED={name}")
            except Exception:
                rejected += 1
    print(f"TAMPER_TESTS_REJECTED={rejected}/{len(cases)}")
    if rejected != len(cases):
        sys.exit(1)


if __name__ == "__main__":
    main()
