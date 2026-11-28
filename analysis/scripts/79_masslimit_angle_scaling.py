"""79 — Mass limit (definition of script 44) when the computed DM angles are scaled by a common factor.
Factors 0.7 to 1.3: production uncertainty of tens of percent; 0.5: a decay rate half the Majorana one (Dirac sterile neutrino);
2: for reference. Reuses script 44 (limits, interpolation, profiles strong / ref / weak = minimum / reference / maximum).
Output: analysis/output/79_masslimit_angle_scaling.txt
Run: python 79_masslimit_angle_scaling.py"""
import os, sys, importlib.util
CFG = dict(inputs=["0.0023", "univLBT", "0.0061", "0.032"], factors=[0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 2.0])
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s44", os.path.join(HERE, "44_mass_edge_variants.py")); s44 = importlib.util.module_from_spec(spec)
sys.argv = ["x"]; spec.loader.exec_module(s44)
out = ["# " + __doc__.splitlines()[0], "# input factor | m_cont strong/ref/weak profile [keV] | m_cont without compilation (ref) | largest allowed strong/weak"]
for key in CFG["inputs"]:
    P = s44.ns["floor"](s44.ns["CFG"]["inputs"][key])
    for f in CFG["factors"]:
        Q = P.copy(); Q[:, 1] *= f
        r = [s44.edges(Q, "base", p) for p in ("strong", "ref", "weak")]; n = s44.edges(Q, "noF", "ref")
        out.append(f"{key:8s} x{f:3.1f} | {r[0][0]}/{r[1][0]}/{r[2][0]} | {n[0]} | {r[0][1]}/{r[2][1]}")
open(os.path.join(HERE, "../output/79_masslimit_angle_scaling.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
