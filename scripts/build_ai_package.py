#!/usr/bin/env python
"""Build the machine-readable AI data package for the AutoQuantumDynamics manuscript.

Reads the archived He*+Li result files and the NN-layer validation log on the server and
writes metrics.json, results.csv, and structured JSON files into --out.

Usage (server, pyenv):
  python build_ai_package.py \
      --results   /scratch/lih/He_H2/AQD/AutoQuantumDynamics/results \
      --validation /scratch/lih/He_H2/AQD/AutoQuantumDynamics/validation \
      --aqpes-validation /scratch/lih/He_H2/AQD/AutoQuantumPES/validation \
      --out /scratch/lih/He_H2/AQD/paper/ai_package
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re

import numpy as np

# ---------------------------------------------------------------------------
# Tables 2 and 4 of the manuscript (validation summaries; strings as printed in the paper)
TABLE2 = [
    ("Determinant Hamiltonian", "Slater-Condon kernel vs independent FCI", "16/16; ERIs 2.6e-15; eigenvalues <= 3e-11 Ha"),
    ("Mean field", "RHF/cc-pVDZ vs literature (H2O, N2, H2)", "+0.019, +0.117, -0.005 mHa"),
    ("Correlation", "CCSD vs FCI (2-electron identity)", "H2 0.0000 mHa; LiH 0.0108 mHa"),
    ("Gradients", "analytic vs central differences (RHF, MP2, CCSD, CCSD(T))", "4.1, 3.0, 3.5, 3.5 x1e-7 Ha/Bohr"),
    ("Active space", "AVAS closed-shell identity (CAS(3,6), CI dim. 1)", "E = E_RHF to 8.5e-14 Ha"),
    ("Active space", "AVAS + CASSCF on H2O", "-76.0652 -> -76.0797 Ha"),
    ("Selected CI", "sci vs dense FCI (tight thresholds)", "< 1e-6 Ha"),
    ("Large CI", "CASCI(14,14)/cc-pVDZ, dense dim. 1.18e7", "9 s"),
    ("SA-CASSCF", "SA(2) vs FCI singlets (complete space)", "8.9e-16 / 3.3e-16 Ha"),
    ("SA-CASSCF", "LiH avoided-crossing scan", "gap 1.5835 eV at 5.60 Bohr; min. CI overlap 0.999895"),
    ("NEVPT2", "error vs FCI (H2, LiH)", "16.49->5.81; 0.36->0.10; 14.64->5.79; 8.52->3.16 mHa"),
    ("Composite CBS", "formula reconstruction; vs cc-pV5Z (H2O)", "0 / 2.2e-16; HF 9.4e-4, corr. 6.9e-3 Ha"),
    ("Composite CBS", "H2 bond length", "0.7414 A (0.003%)"),
    ("TD-DFT", "H2O lowest excitation; H2 B state", "7.605 eV (2.8%); 12.63 eV (1.0%)"),
    ("EOM-CCSD", "H2/aug-cc-pVDZ excitation vs FCI", "0.000 eV"),
    ("Spin-orbit", "hydrogenic zeta ratio; 2P splitting", "0.99997; 5.84348 vs 5.84366 cm-1"),
    ("Spin-orbit", "atomic 2P vs experiment (F, Cl, Br)", "1.457, 1.117, 0.996"),
    ("Solvation", "eps->1 limit; PCM analytic gradient vs FD", "0.000000; 4.4e-7"),
    ("Solvation", "Li+ Born scaling; SMD CH4/water", "radius 2.184 A; +2.19 vs +1.95 kcal/mol"),
    ("Optimisation", "H2/CCSD(T)/cc-pVQZ", "0.7417 A (lit. 0.7417)"),
    ("Frequencies", "H2O/MP2/cc-pVDZ vs experiment", "1.86% (0 imaginary)"),
    ("CI-NEB", "LEPS analytic barrier; H3/CCSD", "2.9961 eV (0.00%); 10.241 kcal/mol"),
    ("CI-NEB", "saddle-point criterion (H3)", "exactly one imaginary frequency, -1464.6 cm-1"),
    ("IRC", "LEPS both directions", "dE = -0.0900 Ha, monotone, mirror-symmetric"),
    ("X2C", "vs exact Dirac (H, He+)", "0.4%, 1.0%"),
    ("Metastable states", "He*(2^3S) excitation energy; Li ionisation energy", "+0.27%; -0.40%"),
    ("Metastable states", "HeLi+ well depth", "78.3+-0.6 vs 76-78 meV"),
]

TABLE4 = [
    ("1D Eckart barrier: wavepacket vs analytic transmission (3 energies x 3 grids)", "error < 4e-4"),
    ("Separable 2D Eckart vs energy-weighted 1D reference (E = 0.02, 0.04)", "difference 0.002, 0.004"),
    ("Harmonic ground state stationarity (126 steps)", "density drift < 4e-6"),
    ("Probability identity (all propagation tests)", "~1e-9"),
    ("Initial-state/CAP overlap guard", "error above 1e-4"),
    ("Wigner threshold scaling", "ratio 2.0 (exact sqrt2 energy scaling)"),
    ("S-matrix unitarity, real potential", "machine precision"),
    ("CG unitarity / selection rules / parity", "exact to tolerance"),
    ("Torch vs NumPy propagator (float64)", "~1e-6"),
]

# Table 6 of the manuscript (He2+ benchmark comparison; source: he2_ion_atom_dynamics/REPORT.md, SSOT table)
TABLE6 = [
    ("n_max (l=1)", "27", 27.07, "dimensionless", "+0.07"),
    ("D_e(X 2Sigma_u+)", "28710 K", 28752.8, "K", "+0.14%"),
    ("D_e(A 2Sigma_g+)", "~25 K", 24.62, "K", "-1.5%"),
    ("homonuclear l=4 (g) resonance", "1.53+-0.06 K", 1.49, "K", "-0.04 K"),
    ("homonuclear l=6 (g)", "3.2+-0.1 K", 3.41, "K", "+0.21 K"),
    ("homonuclear l=7 (u)", "6.1+-0.1 K", 6.12, "K", "+0.02 K"),
    ("homonuclear l=8 (g)", "16.6+-0.2 K", 16.04, "K", "-0.56 K"),
    ("homonuclear l=11 (u) rate peak", "31.5+-0.2 K", 29.93, "K", "-1.57 K (5.0%)"),
    ("heteronuclear exothermic l=2", "90+-11 mK", 0.082, "K", "-0.008 K"),
    ("heteronuclear exothermic l=5", "2.5+-0.1 K", 2.64, "K", "+0.14 K"),
    ("heteronuclear exothermic l=6", "6.5+-0.4 K", 7.10, "K", "+0.60 K"),
    ("Delta E_iso", "15.0+-0.1 K", 15.0466, "K", "0.000 K (ab initio)"),
    ("k_L/2", "4.04e-10 cm3/s", 4.042e-10, "cm3/s", "+0.05%"),
    ("de Broglie wavelength (6.1 K)", "0.9 nm", 0.886, "nm", "-1.5%"),
    ("heteronuclear incident wavelength (0.09 K)", "7.8 nm", 7.87, "nm", "+0.9%"),
    ("heteronuclear outgoing wavelength (0.09 K)", "0.6 nm", 0.606, "nm", "+1.0%"),
]


def parse_unittest_log(path: str):
    """Extract ('Ran N tests in T s', 'OK ...') from a unittest log."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"Ran (\d+) tests? in ([\d.]+)s", txt)
    n = int(m.group(1)) if m else None
    secs = float(m.group(2)) if m else None
    ok = bool(re.search(r"^OK", txt, re.M)) and "FAILED" not in txt
    skipped = None
    ms = re.search(r"OK \(skipped=(\d+)\)", txt)
    if ms:
        skipped = int(ms.group(1))
    return {"tests_total": n, "elapsed_s": secs, "status": "OK" if ok else "FAILED",
            "tests_skipped": skipped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--aqpes-validation", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sanitize-map", default=None,
                    help="optional JSON file {substring: replacement} applied to check names")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "data"), exist_ok=True)

    # ---------------- He*+Li: ab initio potentials and widths -----------------
    d = np.load(os.path.join(args.results, "feshbach_4channels.npz"), allow_pickle=True)
    fb_json = json.load(open(os.path.join(args.results, "feshbach_4channels.json")))
    R = d["r_grid"]
    he_li = {
        "system": "He*(2^3S, 2^3P, 2^1S) + Li(2s)",
        "basis": str(d["basis"]),
        "r_grid_a0": [float(x) for x in R],
        "n_points": int(len(R)),
        "quantities": {
            "v_2sigma_3s_mev": "V* for 2Sigma+ [He*(2^3S1)+Li(2s)], meV",
            "v_2pi_mev": "V* for 2Pi [He*(2^3P)+Li(2s)], meV",
            "v_2sigma_3p_mev": "V* for 2Sigma+ [He*(2^3P)+Li(2s)], meV",
            "v_2sigma_1s_mev": "V* for 2Sigma+ [He*(2^1S0)+Li(2s)], meV",
            "v_ion_mev": "V_ion (He + Li+), meV",
            "gamma_2sigma_mev": "Gamma(R) for the 2Sigma channels, meV",
            "gamma_2pi_mev": "Gamma(R) for the 2Pi channel, meV",
            "e_2sigma_3s": "total energy (Hartree) of the 2Sigma 3S channel",
            "e_2pi": "total energy (Hartree) of the 2Pi 3P channel",
            "e_2sigma_1s": "total energy (Hartree) of the 2Sigma 1S channel",
            "e_2sigma_3p": "total energy (Hartree) of the 2Sigma 3P channel",
            "e_ion": "total energy (Hartree) of the ion channel",
        },
    }
    for key in he_li["quantities"]:
        he_li[key] = [float(x) for x in d[key]]
    with open(os.path.join(args.out, "data", "heli_feshbach_4channels.json"), "w") as fh:
        json.dump(he_li, fh, indent=1)

    # ---------------- He*+Li: scattering arrays -------------------------------
    p = np.load(os.path.join(args.results, "penning_4channels_dcs_ics.npz"), allow_pickle=True)
    pj = json.load(open(os.path.join(args.results, "penning_4channels_dcs_ics.json")))
    scat = {
        "system": "He*(2^3S, 2^3P, 2^1S) + Li(2s), four-channel complex-optical-potential scattering",
        "energies_K": [float(x) for x in p["E_col_K"]],
        "product_energies_K": [float(x) for x in p["Ef_K"]],
        "theta_deg": [float(x) for x in p["theta_deg"]],
        "quantities": {
            "ics_ch1": "ICS (A^2) channel 1: 2Sigma+ [He*(2^3S1)+Li]",
            "ics_ch2": "ICS (A^2) channel 2: 2Pi [He*(2^3P)+Li]",
            "ics_ch3": "ICS (A^2) channel 3: 2Sigma+ [He*(2^1S0)+Li]",
            "ics_ch4": "ICS (A^2) channel 4: 2Sigma+ [He*(2^3P)+Li]",
            "ics_total": "spin-weighted total ICS (A^2)",
            "dcs_e_ch1..4": "product-energy DCS dsigma/dE+ (A^2/eV) at the first energy",
            "dcs_ang_ch1..4": "angular DCS dsigma/dOmega (A^2/sr) at the first energy",
        },
    }
    for key in ("ics_ch1", "ics_ch2", "ics_ch3", "ics_ch4", "ics_total",
                "dcs_e_ch1", "dcs_e_ch2", "dcs_e_ch3", "dcs_e_ch4",
                "dcs_ang_ch1", "dcs_ang_ch2", "dcs_ang_ch3", "dcs_ang_ch4"):
        scat[key] = [float(x) for x in p[key]]
    with open(os.path.join(args.out, "data", "heli_penning_dcs_ics.json"), "w") as fh:
        json.dump(scat, fh, indent=1)

    # ---------------- NN-layer independent validation -------------------------
    nn_path = os.path.join(args.validation, "nn_permutation_validation_2112729.json")
    nn = json.load(open(nn_path))

    smap = json.load(open(args.sanitize_map)) if args.sanitize_map else {}

    def sanitize(name: str) -> str:
        """Apply the optional external label map (keeps system-specific labels out of the package)."""
        for k, v in smap.items():
            name = name.replace(k, v)
        return name

    nn_checks = [dict(r, name=sanitize(r["name"])) for r in nn["results"]]
    with open(os.path.join(args.out, "data", "nn_permutation_checks.json"), "w") as fh:
        json.dump({"job": nn.get("job"), "tol_invariance": nn.get("tol_invariance"),
                   "tol_force": nn.get("tol_force"),
                   "note": "names use generic labels for the 3-atom and 4-atom test systems",
                   "checks": nn_checks}, fh, indent=1)

    def sel(pred):
        vals = [r["value"] for r in nn["results"] if r["status"] == "PASS" and pred(r["name"])]
        return max(vals) if vals else None

    nn_metrics = {
        "job_id": nn.get("job"),
        "checks_passed": sum(r["status"] == "PASS" for r in nn["results"]),
        "checks_failed": sum(r["status"] == "FAIL" for r in nn["results"]),
        "limitations_confirmed": sum(r["status"] == "CONFIRMED" for r in nn["results"]),
        "descriptor_permutation_equivariance_max_rel_dev":
            sel(lambda n: "描述符置换等变性" in n),
        "descriptor_translation_rotation_reflection_max_rel_dev":
            sel(lambda n: n.startswith(("A:", "D:")) and
                any(k in n for k in ("平移不变", "真旋转不变", "反射不变"))),
        "committee_energy_random_weights_max_rel_dev":
            sel(lambda n: "随机权重委员会" in n and "总能量置换不变" in n),
        "committee_energy_trained_max_rel_dev":
            sel(lambda n: "总能量置换不变" in n and "随机权重" not in n),
        "per_atom_permutation_max_rel_dev": sel(lambda n: "逐原子能量只被置换" in n),
        "same_atom_swap_max_rel_dev": sel(lambda n: "同种原子交换" in n and "同一个对象直接调用" in n),
        "forces_permutation_max_rel_dev": sel(lambda n: "力在全部" in n),
        "forces_rotation_equivariance_max_rel_dev": sel(lambda n: "力的旋转等变" in n),
        "forces_sum_max_rel_dev": sel(lambda n: "对原子求和为 0" in n),
        "forces_vs_central_difference_random_weights_rel":
            sel(lambda n: "解析力 vs 中心差分" in n and "随机权重" in n),
        "forces_vs_central_difference_trained_max_rel":
            sel(lambda n: "解析力 vs 中心差分" in n and "随机权重" not in n),
        "symbols_alignment_energy_max_rel_dev":
            sel(lambda n: "predict(coords, symbols=...)" in n),
        "symbols_alignment_forces_max_rel_dev":
            sel(lambda n: "forces(coords, symbols=...)" in n),
        "control_flat_mlp_change": sel(lambda n: "对照" in n),
        "misuse_without_symbols_change": sel(lambda n: "误用" in n),
    }

    # ---------------- validation jobs (test suites) ---------------------------
    main_ut = parse_unittest_log(os.path.join(args.validation, "aqd_selftest_2112728.err"))
    main_ut["job_id"] = "2112728"
    main_ut["suite"] = "AutoQuantumDynamics full regression suite"
    aq_ut = parse_unittest_log(os.path.join(args.aqpes_validation, "aqpes_unittest_2112730.err"))
    aq_ut["job_id"] = "2112730"
    aq_ut["suite"] = "AutoQuantumPES companion package"
    with open(os.path.join(args.out, "data", "validation_jobs.json"), "w") as fh:
        json.dump({"main_regression": main_ut, "companion_package": aq_ut,
                   "independent_nn_validation": nn_metrics}, fh, indent=1)

    # ---------------- He2+ benchmark table ------------------------------------
    he2 = {"source": "he2_ion_atom_dynamics/REPORT.md, section 1 (SSOT table); converged CBS values",
           "rows": [{"quantity": q, "reference": r, "this_work": v, "unit": u, "deviation": dv}
                    for q, r, v, u, dv in TABLE6]}
    with open(os.path.join(args.out, "data", "he2plus_benchmarks.json"), "w") as fh:
        json.dump(he2, fh, indent=1)

    # ---------------- metrics.json --------------------------------------------
    chans = []
    chan_keys = [("ch1_2sigma_3s", "2Sigma+ [He*(2^3S1)+Li(2s)]", 1.0 / 3.0, "2Sigma_3S"),
                 ("ch2_2pi_3p", "2Pi [He*(2^3P)+Li(2s)]", 2.0 / 3.0, "2Pi_3P"),
                 ("ch3_2sigma_1s", "2Sigma+ [He*(2^1S0)+Li(2s)]", 1.0, "2Sigma_1S"),
                 ("ch4_2sigma_3p", "2Sigma+ [He*(2^3P)+Li(2s)]", 1.0 / 3.0, "2Sigma_3P")]
    for jk, label, g, fk in chan_keys:
        s = pj[jk]
        chans.append({
            "channel": label, "g_spin": g,
            "R_e_a0": fb_json["channels"][fk]["Re"],
            "D_e_meV": fb_json["channels"][fk]["De_meV"],
            "E_asym_Ha": fb_json["channels"][fk]["E_asym_Ha"],
            "ICS_at_1uK_A2": s["ICS_at_1_uK"],
            "ICS_at_1K_A2": s["ICS_at_1_K"],
            "ICS_at_300K_A2": s["ICS_at_300_K"],
            "forward_backward_ratio": s["forward_backward_ratio"],
            "product_energy_peak_K": s["Ef_peak_K"],
        })
    metrics = {
        "schema_version": "1.0",
        "article": {
            "title": "AutoQuantumDynamics: a verification-first platform from ab initio potential energy surfaces to quantum scattering observables",
            "journal": "AIResearch",
            "paper_license": "CC-BY-NC-4.0",
        },
        "software_validation": {
            "main_regression": main_ut,
            "companion_package": aq_ut,
            "independent_nn_validation": nn_metrics,
        },
        "machine_learned_potential": nn_metrics,
        "he_li_penning": {
            "system": he_li["system"],
            "basis": he_li["basis"],
            "grid": {"R_min_a0": float(R[0]), "R_max_a0": float(R[-1]), "n_points": int(len(R))},
            "gamma_2sigma_max_meV": float(np.max(d["gamma_2sigma_mev"])),
            "gamma_2pi_max_meV": float(np.max(d["gamma_2pi_mev"])),
            "scattering_energies_K": [float(x) for x in p["E_col_K"]],
            "channels": chans,
        },
        "he2plus": {
            "rows": [{"quantity": q, "reference": r, "this_work": v, "unit": u, "deviation": dv}
                     for q, r, v, u, dv in TABLE6],
        },
        "files": {
            "results.csv": "all manuscript tables in long format (table,row_id,quantity,value,unit,note)",
            "data/heli_feshbach_4channels.json": "He*+Li ab initio V*(R) and Gamma(R) arrays (31 R points)",
            "data/heli_penning_dcs_ics.json": "He*+Li four-channel ICS, product-energy DCS and angular DCS arrays",
            "data/he2plus_benchmarks.json": "He2+ benchmark table (Table 6)",
            "data/nn_permutation_checks.json": "all 66 checks of the independent NN-layer validation job 2112729",
            "data/validation_jobs.json": "test-suite counts and job identifiers",
            "schema.json": "JSON Schema and data dictionary for the files above",
        },
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)

    # ---------------- results.csv (all tables, long format) -------------------
    rows = []
    for i, (cat, bench, res) in enumerate(TABLE2, 1):
        rows.append(("Table 2", f"2.{i}", f"{cat}: {bench}", res, "", "electronic-structure verification"))
    for i, r in enumerate(nn_checks, 1):
        rows.append(("Table 3", f"3.{i}", r["name"], r["value"], "relative deviation (dimensionless)",
                     f"status={r['status']}; {r.get('note', '')}".strip()))
    for i, (bench, res) in enumerate(TABLE4, 1):
        rows.append(("Table 4", f"4.{i}", bench, res, "", "wavepacket / scattering verification"))
    for c in chans:
        for k in ("g_spin", "R_e_a0", "D_e_meV", "E_asym_Ha", "ICS_at_1uK_A2", "ICS_at_1K_A2",
                  "ICS_at_300K_A2", "forward_backward_ratio", "product_energy_peak_K"):
            unit = {"g_spin": "dimensionless", "R_e_a0": "a0", "D_e_meV": "meV", "E_asym_Ha": "Ha",
                    "ICS_at_1uK_A2": "A^2", "ICS_at_1K_A2": "A^2", "ICS_at_300K_A2": "A^2",
                    "forward_backward_ratio": "dimensionless", "product_energy_peak_K": "K"}[k]
            rows.append(("Table 5", c["channel"], k, c[k], unit, "He*+Li four-channel scattering"))
    for i, (q, r, v, u, dv) in enumerate(TABLE6, 1):
        rows.append(("Table 6", f"6.{i}", q, v, u, f"reference={r}; deviation={dv}"))
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["table", "row_id", "quantity", "value", "unit", "note"])
        for r in rows:
            w.writerow(r)

    print("wrote package to", args.out)
    print("main tests:", main_ut)
    print("companion tests:", aq_ut)
    print("nn metrics:", json.dumps(nn_metrics, indent=1, ensure_ascii=False))
    print("rows in results.csv:", len(rows))


if __name__ == "__main__":
    main()
