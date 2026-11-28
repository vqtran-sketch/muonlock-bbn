"""83 — SM Table SVI: sterile-neutrino mass limits in keV (nu_mu mixing), from the outputs of scripts 44 and 79.
Mass limit = first mass >= 5 keV at which the computed DM angle reaches an X-ray limit (definition of script 44). Columns:
  observed       variant base, over halo profiles (Krivonos et al. observed (+) earlier NuSTAR limits (+) SPI 3 sigma)
  expected       variant exp_noF: median expected limit of Krivonos et al. (reference profile) (+) SPI
  largest        largest allowed mass within the computed masses, over profiles (base)
  SPI x1.645/3   largest allowed mass with the SPI limits scaled by 1.645/3 (95% only for zero mean line flux; the SPI limit is the
                 mean flux plus 3 standard errors)
Rows: L_mu - L_tau bounds without and with V_lep (our likelihood, criteria of Domcke et al.) and the flavor-universal bounds.
Output: manuscript/sm_table_mlimit.tex
Run: python 83_sm_table_masslimit.py"""
import os, re

CFG = dict(rows=[("0.032", r"$L_\mu-L_\tau$, without $\Hlep$, likelihood"), ("0.039", r"$L_\mu-L_\tau$, without $\Hlep$, criteria"),
                 ("0.0023", r"$L_\mu-L_\tau$, with $\Hlep$, likelihood"), ("0.0061", r"$L_\mu-L_\tau$, with $\Hlep$, criteria"),
                 ("univLBT", r"flavor-universal, likelihood"), ("univD", r"flavor-universal, criteria")])
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")


def parse44(path):
    blocks, cur = {}, None
    for line in open(path):
        if line.startswith("#"):
            continue
        m = re.match(r"^(\S+) \[", line)
        if m:
            cur = m.group(1); blocks[cur] = {}; continue
        m = re.match(r"^\s+(base|spi95|exp|exp_noF|noF|akita)\s*:\s*(.*)$", line)
        if m and cur:
            a, b = m.group(2).split(";")
            blocks[cur][m.group(1)] = ([float(x) for x in a.split("/")], [float(x) for x in b.split("/")])
    return blocks


def rng(v):
    lo, hi = min(v), max(v)
    return f"${lo:.1f}$" if abs(hi - lo) < 0.05 else f"${lo:.1f}$--${hi:.1f}$"


if __name__ == "__main__":
    P = parse44(os.path.join(B, "output", "44_mass_edge_variants.txt"))
    T = [r"\begin{tabular}{lcccc}", r"\hline",
         r"input & observed & expected & largest allowed & largest, SPI $\times1.645/3$\\", r"\hline"]
    for key, lab in CFG["rows"]:
        d = P[key]
        T.append(f"{lab} & {rng(d['base'][0])} & {rng(d['exp_noF'][0])} & {rng(d['base'][1])} & {rng(d['spi95'][1])}\\\\")
    T += [r"\hline", r"\end{tabular}"]
    out = os.path.join(B, "..", "manuscript", "sm_table_mlimit.tex")
    open(out, "w").write("\n".join(T) + "\n"); print("\n".join(T))
