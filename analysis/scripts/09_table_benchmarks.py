"""09 — SM Table SII: xi_e at BBN without and with V_lep (muon + baryon terms) at benchmark points, from both codes.
Momentum-averaged: COFLASY-C line scan (output/06f_line_rev1.txt) and the tauphobic point (output/09b_tauph_rev1.txt).
Momentum-resolved: synchronized-frame runs in output/sfqke/ (R1_* without, R2_* with V_lep). xi_e is read at T_cm = 1.5 MeV in both codes.
Outputs: analysis/output/09_table_benchmarks.{tex,txt} (the paper uses a copy, manuscript/table_bench.tex)
Run: python 09_table_benchmarks.py"""
import os, json, re
B = os.path.join(os.path.dirname(__file__), "..")
def sf(tag):
    p = os.path.join(B, "output/sfqke", tag + ".json"); return json.load(open(p))["xie_1p5"] if os.path.exists(p) else float("nan")
line = {}
for l in open(os.path.join(B, "output/06f_line_rev1.txt")):
    if l.startswith("#"): continue
    x = l.split(); line[(x[0], x[1], float(x[2]), int(x[3]))] = float(x[12])
tp = {}
for l in open(os.path.join(B, "output/09b_tauph_rev1.txt")):
    m = re.match(r"(\w+) (\w+) (\w+) xie=([-+\d.]+)", l); tp[(m.group(1), m.group(2), m.group(3))] = float(m.group(4))
ROWS = [
 ("NH", r"$L_\mu-L_\tau$, $A=0.06$", line[("off","NH",0.06,90)], line[("full","NH",0.06,90)], sf("R1_LmLt_A0.06_phi90_NH_off"), sf("R2_LmLt_A0.06_phi90_NH_full")),
 ("NH", r"$L_\mu-L_\tau$, $A=0.15$", line[("off","NH",0.15,90)], line[("full","NH",0.15,90)], sf("R1_LmLt_A0.15_phi90_NH_off"), sf("R2_LmLt_A0.15_phi90_NH_full")),
 ("NH", r"$L_\mu-L_\tau$, $A=1$", line[("off","NH",1.0,90)], line[("full","NH",1.0,90)], sf("C_LmLt_A1_NH_lep0_N8"), sf("R2_LmLt_A1_phi90_NH_full")),
 ("NH", r"tauphobic", tp[("COFLASY","NH","off")], tp[("COFLASY","NH","full")], sf("C_tauph_NH_lep0_N8"), sf("R2_tauph_NH_full")),
 ("IH", r"$L_\mu-L_\tau$, $A=0.1$", line[("off","IH",0.1,90)], line[("full","IH",0.1,90)], float("nan"), sf("R2_LmLt_A0.1_phi90_IH_full")),
 ("IH", r"$L_\mu-L_\tau$, $A=1$", line[("off","IH",1.0,90)], line[("full","IH",1.0,90)], sf("C_LmLt_A1_IH_lep0_N8"), sf("R2_LmLt_A1_phi90_IH_full")),
 ("IH", r"tauphobic", tp[("COFLASY","IH","off")], tp[("COFLASY","IH","full")], sf("C_tauph_IH_lep0_N8"), sf("R2_tauph_IH_full")),
]
f = lambda v: "--" if v != v else f"{v:+.3f}" if abs(v) >= 0.1 else f"{v:+.4f}"
tex = [r"\begin{tabular}{llcccc}", r"\hline\hline", r" & & \multicolumn{2}{c}{momentum averaged} & \multicolumn{2}{c}{momentum resolved}\\",
       r"order & direction & without & with & without & with\\", r"\hline"]
txt = []
for H, d, a, b, c, e in ROWS:
    tex.append(f"{H} & {d} & ${f(a)}$ & ${f(b)}$ & ${f(c)}$ & ${f(e)}$\\\\"); txt.append(f"{H:3s} {d:28s} {f(a)} {f(b)} | {f(c)} {f(e)}")
tex += [r"\hline\hline", r"\end{tabular}"]
open(os.path.join(B, "output/09_table_benchmarks.tex"), "w").write("\n".join(tex) + "\n")
open(os.path.join(B, "output/09_table_benchmarks.txt"), "w").write("\n".join(txt) + "\n"); print("\n".join(txt))
