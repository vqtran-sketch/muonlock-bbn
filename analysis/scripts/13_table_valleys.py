"""13 — SM Table SV: zeros of xi_e^BBN in the plane of zero total lepton number (normal ordering), from scripts 12 and 12b.
Lists all zeros in [0, 360) deg with N_eff and whether the direction is allowed.
Inputs: output/12_valleys_rev1.txt, output/12b_valleys_A075.txt
Outputs: analysis/output/13_table_valleys.{tex,txt} (the paper uses a copy in manuscript/)
Run: python 13_table_valleys.py"""
import os, re, collections
B = os.path.join(os.path.dirname(__file__), "..")
rows = collections.defaultdict(list)
for fn in ("output/12_valleys_rev1.txt", "output/12b_valleys_A075.txt"):
    p = os.path.join(B, fn)
    if not os.path.exists(p): continue
    for l in sorted(set(open(p))):
        m = re.match(r"(\w+) A=([\d.]+) phi\*=\s*([\d.]+) xi_e=([-+\d.]+) Neff=([\d.]+) Yp=([\d.]+) dchi2=\s*([-\d.]+) (ALLOWED|excluded)", l)
        if not m: continue
        case, A, ph = m.group(1), float(m.group(2)), float(m.group(3))
        pass
        rows[(case, A)].append((ph, float(m.group(5)), m.group(8) == "ALLOWED"))
As = sorted(set(a for _, a in rows))
def cell(case, A):
    if case == "full" and A >= 1.0: return "not determined"
    v = sorted(rows.get((case, A), []))
    if not v: return "--"
    # merge the two roots that straddle 90 deg (L_mu - L_tau) into one entry
    out = []
    for ph, ne, ok in v:
        if out and abs(ph - out[-1][0]) < 1.0:
            out[-1] = (out[-1][0], out[-1][1], out[-1][2] or ok); continue
        out.append((ph, ne, ok))
    X = "$^\\times$"; C = "^\\circ"
    return ", ".join("$%.0f%s$ (%.2f)%s" % (ph, C, ne, "" if ok else X) for ph, ne, ok in out)
tex = [r"\begin{tabular}{lll}", r"\hline\hline", r"$A$ & without $\Hlep$ & with $\Hlep$\\", r"\hline"]
txt = []
for A in As:
    tex.append(f"${A:g}$ & {cell('off', A)} & {cell('full', A)}\\\\"); txt.append(f"A={A:g} | off: {cell('off', A)} | full: {cell('full', A)}")
tex += [r"\hline\hline", r"\multicolumn{3}{l}{\footnotesize $^\times$ excluded at $95\%$ confidence.}", r"\end{tabular}"]
open(os.path.join(B, "output/13_table_valleys.tex"), "w").write("\n".join(tex) + "\n"); open(os.path.join(B, "output/13_table_valleys.txt"), "w").write("\n".join(txt) + "\n")
print("\n".join(txt))
