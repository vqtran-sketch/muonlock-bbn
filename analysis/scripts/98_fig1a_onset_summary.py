"""98 — Onset of the mu-tau swap of Fig. 1(a) in the two codes, and the single-momentum test (SM Sec. III, Comparison of the codes).
(1) From the Fig. 1 data (NH, A = 1, initial xi = (0, -0.68, 0.68), without V_lep): temperatures where Delta n_numu - Delta n_nutau changes
    sign, for the momentum-averaged code (COFLASY-C traces) and the momentum-resolved code with full collisions (option A, dense output).
    SM: first exchange at T = 6.18 (averaged) and 5.67 MeV (resolved), ratio 1.09.
(2) From the runs of script 69 (initial xi = (0, +0.676, -0.676), the mirror benchmark): T where Delta n_numu falls to 99/95/90/50/0 % of
    its start, for the averaged code, the resolved code (N = 20, 60), and the resolved code with the averaged code's single mean momentum put
    back in (vacuum term at <1/p>, thermal term at <p>; "pavgboth"), without and with V_lep (lep1; there the 50% marker).
    SM: the single-momentum version agrees with the averaged code to within 0.4%; with V_lep it moves the transition by 1%.
Inputs: analysis/output/traces/asym_evolve_fig1_LmLtneg_NH_lep0.dat, analysis/output/68_fig1_optA/new_ximu-0.6758_lep0_x1_dense.json,
        analysis/output/69_fig1a_onset/*.json (script 69)
Output: analysis/output/98_fig1a_onset_summary.txt
Run: python 98_fig1a_onset_summary.py"""
import os, json
import numpy as np
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CFG = dict(trace="output/traces/asym_evolve_fig1_LmLtneg_NH_lep0.dat", dense="output/68_fig1_optA/new_ximu-0.6758_lep0_x1_dense.json",
           d69="output/69_fig1a_onset", ncross=3,
           runs=["coflasy_peff1", "optA_scale1_N20", "optA_scale1_N60", "optA_scale1_N40_pavgboth", "optA_scale1_N40_lep1", "optA_scale1_N40_pavgboth_lep1"])


def crossings(T, x):
    o = np.argsort(-T); T, x = T[o], x[o]; i = np.where(np.sign(x[1:]) * np.sign(x[:-1]) < 0)[0]
    return [float(T[k] - (T[k + 1] - T[k]) * x[k] / (x[k + 1] - x[k])) for k in i]


if __name__ == "__main__":
    out = ["# " + __doc__.splitlines()[0]]
    d = np.loadtxt(os.path.join(B, CFG["trace"])); ca = crossings(d[:, 0], d[:, 2] - d[:, 3])[:CFG["ncross"]]
    j = json.load(open(os.path.join(B, CFG["dense"]))); dn = np.asarray(j["dn"]); cr = crossings(np.asarray(j["T"]), dn[:, 1] - dn[:, 2])[:CFG["ncross"]]
    out += ["# (1) Fig. 1(a): mu-tau sign changes [MeV]",
            "averaged: " + "  ".join(f"{t:.3f}" for t in ca), "resolved: " + "  ".join(f"{t:.3f}" for t in cr),
            "ratio   : " + "  ".join(f"{a/b:.3f}" for a, b in zip(ca, cr)), "# (2) script 69 markers [MeV]: 99% 95% 90% 50% 0%"]
    mk = {}
    for r in CFG["runs"]:
        m = json.load(open(os.path.join(B, CFG["d69"], r + ".json")))["markers"]; mk[r] = m
        out.append(f"{r:32s} " + "  ".join(f"{m[k]:6.3f}" for k in ("0.99", "0.95", "0.9", "0.5", "0.0")))
    a, s = mk["coflasy_peff1"], mk["optA_scale1_N40_pavgboth"]
    out.append("single momentum vs averaged, max rel. difference over markers: "
               f"{max(abs(s[k]/a[k]-1) for k in ('0.99','0.95','0.9','0.5','0.0')):.4f}")
    out.append(f"with V_lep, 50% marker: resolved {mk['optA_scale1_N40_lep1']['0.5']:.3f}, single momentum {mk['optA_scale1_N40_pavgboth_lep1']['0.5']:.3f}, "
               f"rel. {mk['optA_scale1_N40_pavgboth_lep1']['0.5']/mk['optA_scale1_N40_lep1']['0.5']-1:+.4f}")
    p = os.path.join(B, "output", "98_fig1a_onset_summary.txt"); open(p, "w").write("\n".join(out) + "\n"); print("\n".join(out))
