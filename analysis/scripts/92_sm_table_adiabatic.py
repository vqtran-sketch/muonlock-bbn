"""92 — SM Table SIII: fraction of the adiabatic transfer at the V_lep crossing without collisions.
Reads analysis/output/59_crossing.txt (script 59: collisionless crossing model with V_lep, normal ordering, L_mu - L_tau, start T = 7 MeV;
at the bounds it agrees with the momentum-resolved code with collisions off to 0.1%).
Fraction = Delta n_e(1.5 MeV, oscillation averaged)/(0.656 Delta n_tau(initial)), with Delta n proportional to xi + xi^3/pi^2 and
0.656 = |U_e1|^2 - |U_e3|^2 (the adiabatic endpoint).
Outputs: manuscript/sm_table_adiabatic.tex, analysis/output/92_sm_table_adiabatic.txt
Run: python 92_sm_table_adiabatic.py"""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
CFG = dict(adiab=0.656, cols=[0.035, 0.04, 0.045, 0.065, 0.1, 0.35, 0.68])
y = lambda x: x + x**3 / 3.141592653589793**2
rows = {}
for l in open(os.path.join(B, "output", "59_crossing.txt")):
    m = re.match(r"\s+([+-][0-9.]+) lep1 Ts7 rtol1e-10 \| ([+-][0-9.]+) ", l)
    if m:
        xm, xe = float(m.group(1)), float(m.group(2)); rows[xm] = abs(y(xe)) / (CFG["adiab"] * y(abs(xm))) * (1 if xe * (-xm) > 0 else -1)   # sign: +1 if nu_e takes the sign of the initial nu_tau asymmetry
def pick(sign, a):
    c = [k for k in rows if k * sign > 0 and abs(abs(k) - a) < 0.03 * a]
    return rows[c[0]] if c else None
txt = ["# " + __doc__.splitlines()[0], "# |xi_mu|: " + " ".join(f"{a:g}" for a in CFG["cols"])]
T = [r"\begin{tabular}{l" + "c" * len(CFG["cols"]) + "}", r"\hline\hline", r"$|\xi_{\nu_\mu}|$ & " + " & ".join(f"${a:g}$" for a in CFG["cols"]) + r"\\", r"\hline"]
for sign, lab in ((-1, r"$\xi_{\nu_\mu}<0$"), (+1, r"$\xi_{\nu_\mu}>0$")):
    v = [pick(sign, a) for a in CFG["cols"]]
    T.append(lab + " & " + " & ".join("--" if x is None else f"${x:.2f}$" for x in v) + r"\\"); txt.append(lab + " " + " ".join("-" if x is None else f"{x:.3f}" for x in v))
T += [r"\hline\hline", r"\end{tabular}"]
open(os.path.join(B, "..", "manuscript", "sm_table_adiabatic.tex"), "w").write("\n".join(T) + "\n")
open(os.path.join(B, "output", "92_sm_table_adiabatic.txt"), "w").write("\n".join(txt) + "\n"); print("\n".join(txt)); print("\n".join(T))
