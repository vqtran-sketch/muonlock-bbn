"""44 — Sterile-neutrino mass limits (nu_mu mixing) for every input under variants of the X-ray limits (SM Table SVI).
Definitions, applied identically to every input:
  m_cont = first mass >= 5 keV at which the computed angle reaches an X-ray limit (the mass limit);
  m_max  = largest allowed mass within the computed range ('>m_hi' if allowed at the last computed mass). Masses without a limit count as allowed.
Limits (src/xray_limits.py): Hitomi 2-30 keV (95%); NuSTAR from Krivonos et al. 2024 (95%, observed or median expected, 6.25-40 keV), the
compilation of earlier NuSTAR limits in Fischer et al. Fig. 10, and Perez et al. 2017 and Ng et al. 2019 up to 200 keV; INTEGRAL/SPI
>= 40.52 keV (3 sigma, 8 halo profiles). At each mass the strongest available limit is used.
Variants:
  base      Krivonos observed (+) earlier NuSTAR (+) SPI 3 sigma (+) Hitomi; strong / ref / weak = minimum / reference (McMillan; SPI
            geometric mean) / maximum over profiles
  exp       Krivonos median expected (reference profile) instead of observed; earlier NuSTAR kept
  exp_noF   Krivonos median expected only, without the earlier NuSTAR limits (the expected column of the paper)
  noF       Krivonos observed only, reference profile
  spi95     SPI limits scaled by 1.645/3 (95% only for zero mean line flux), NuSTAR as base
  paired    five profile families present in both sets (McMillan, Cautun, Eilers, Nesti, Sofue), NuSTAR NFW_<p> with SPI <p>,
            SPI at 3 sigma and scaled by 1.645/3
  akita     the X-ray boundary of Akita et al. Fig. 1 alone (comparison only)
Angles: function floor of script 23 (per mass the run closest to Omega_DM, rescaled), log-log interpolation between computed masses only.
Outputs: analysis/output/44_mass_edge_variants.txt, manuscript/sm_table_mcont.tex (longer version of the mass-limit table)
Run: python 44_mass_edge_variants.py"""
import os, glob, numpy as np, sys
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, ".."); X = os.path.join(B, "../refs/data/xray")
src = open(os.path.join(HERE, "23_sterileDM_mass_edge.py")).read(); ns = {"__file__": os.path.join(HERE, "23_sterileDM_mass_edge.py")}
exec(src.split("out = [")[0], ns)
sys.path.insert(0, os.path.join(B, "src")); import xray_limits as xl
CFG = dict(inputs=["0.032", "0.039", "0.06", "0.0023", "0.0061", "univLBT", "univD",
                   "valleyA1_155", "e_valleyA1_155", "valleyA2_157", "e_valleyA2_157", "valley_off_A2.5_147", "e_valley_off_A2.5_147"],
           mlo=5.0, spi_lo=40.52, spi95=1.645 / 3, ngrid=6000,
           pairs={"McMillan": ("NFW_McMillan2017_ref", "MCMILL"), "Cautun": ("NFW_Cautun2020", "CAUTUN"), "Eilers": ("NFW_Eilers2019", "EILERS"),
                  "Nesti": ("NFW_Nesti2013", "NESTI"), "Sofue": ("NFW_Sofue2020", "SOFUE")})
li = lambda m, mm, ss: np.exp(np.interp(np.log(m), np.log(mm), np.log(ss), left=np.nan, right=np.nan))
kfile = os.path.join(X, "nustar_krivonos2024_fig3.txt"); K = np.loadtxt(kfile)
kcols = [l for l in open(kfile) if l.startswith("# columns")][0].split(":", 1)[1].split()
F = np.loadtxt(os.path.join(X, "nustar_compilation_fischer2023fig10.txt")); F = F[np.argsort(F[:, 0])]
SPI = {os.path.basename(f)[11:-4]: d[np.argsort(d[:, 0])] for f in sorted(glob.glob(os.path.join(X, "spi_Mixing_*.txt"))) for d in [np.loadtxt(f)]}
HM, HU = xl.hitomi(); AK = xl.akita_boundary()
def kcol(name): return K[:, kcols.index(name)]
def nus(m, kind, comp=True):
    """NuSTAR limit at masses m: kind = column name of the Krivonos file or 'min'/'max' over profiles. comp=True adds the earlier analyses
    (compilation of Fischer et al., Perez et al. 2017 and Ng et al. 2019, xl.early; Perez profile NFW for 'min', coreNFW for 'max',
    sEIN otherwise)."""
    c = {"min": "min_over_profiles", "max": "max_over_profiles"}.get(kind, kind)
    v = li(m, K[:, 0], kcol(c))
    return np.fmin(v, xl.early(m, {"min": "strong", "max": "weak"}.get(kind, "ref"))) if comp else v
def spi(m, kind, fac=1.0):
    v = np.array([li(m, d[:, 0], d[:, 1]) for d in SPI.values()]) * fac
    if kind in SPI: return li(m, SPI[kind][:, 0], SPI[kind][:, 1]) * fac
    return {"min": np.nanmin(v, 0), "max": np.nanmax(v, 0), "gm": np.exp(np.nanmean(np.log(v), 0))}[kind]
def total(m, parts):
    L = np.full_like(m, np.inf)
    for p in parts: L = np.fmin(L, np.where(np.isfinite(p), p, np.inf))
    return L
def limit(m, var, prof):
    h = li(m, HM, HU)
    if var == "akita": return total(m, [li(m, AK[:, 0], AK[:, 1])])
    if var == "paired":
        kp, sp, fac = prof; return total(m, [h, nus(m, kp), spi(m, sp, fac)])
    nk = {"strong": "min", "ref": "NFW_McMillan2017_ref", "weak": "max"}[prof]; sk = {"strong": "min", "ref": "gm", "weak": "max"}[prof]
    if var == "base": return total(m, [h, nus(m, nk), spi(m, sk)])
    if var == "spi95": return total(m, [h, nus(m, nk), spi(m, sk, CFG["spi95"])])
    if var == "exp": return total(m, [h, nus(m, "median_expected"), spi(m, sk)])
    if var == "exp_noF": return total(m, [h, nus(m, "median_expected", comp=False), spi(m, sk)])
    if var == "noF": return total(m, [h, nus(m, nk, comp=False), spi(m, sk)])
def edges(P, var, prof):
    mg = np.geomspace(max(P[0, 0], CFG["mlo"]), P[-1, 0], CFG["ngrid"]); s = np.exp(np.interp(np.log(mg), np.log(P[:, 0]), np.log(P[:, 1])))
    bad = s >= limit(mg, var, prof)
    mc = f"{mg[np.argmax(bad)]:.1f}" if bad.any() else f">{P[-1, 0]:g}"
    if P[0, 0] > CFG["mlo"] + 1e-9:   # coverage starts above 5 keV: no global first excluded mass
        mc = f"<={P[0, 0]:g}" if (bad.any() and np.argmax(bad) == 0) else f"[{mc} from {P[0, 0]:g}]"
    ok = np.where(~bad)[0]; mx = "none" if not len(ok) else (f">{P[-1, 0]:g}" if ok[-1] == len(mg) - 1 else f"{mg[ok[-1]]:.1f}")
    return mc, mx
if __name__ == "__main__":
    out = ["# " + __doc__.splitlines()[0], "# input [computed masses] | variant: m_cont (strong/ref/weak) ; m_max (strong/ref/weak), keV"]
    for key in CFG["inputs"]:
        P = ns["floor"](ns["CFG"]["inputs"][key])
        if len(P) < 2: continue
        out.append(f"{key} [{','.join(f'{m:g}' for m in P[:, 0])}]")
        for var in ("base", "spi95"):
            r = [edges(P, var, p) for p in ("strong", "ref", "weak")]
            out.append(f"   {var:8s}: {' / '.join(x[0] for x in r)} ; {' / '.join(x[1] for x in r)}")
        for var in ("exp", "exp_noF", "noF", "akita"):
            r = edges(P, var, "ref"); out.append(f"   {var:8s}: {r[0]} ; {r[1]}")
        for lab, fac in (("3sig", 1.0), ("95%", CFG["spi95"])):
            r = {p: edges(P, "paired", (kp, sp, fac)) for p, (kp, sp) in CFG["pairs"].items()}
            out.append(f"   paired {lab:4s}: " + ", ".join(f"{p} {v[0]};{v[1]}" for p, v in r.items()))
    open(os.path.join(B, "output/44_mass_edge_variants.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
    LAB = {"0.032": r"$L_\mu=0.032$, off, L", "0.039": r"$L_\mu=0.039$, off, D", "0.06": r"$L_\mu=0.06$ (Ref.~\cite{Akita:2025txo})",
           "0.0023": r"$L_\mu=0.0023$, on, L", "0.0061": r"$L_\mu=0.0061$, on, D", "univLBT": r"universal, L", "univD": r"universal, D",
           "valleyA1_155": r"valley $A=1$, $\nu_\mu$", "e_valleyA1_155": r"valley $A=1$, $\nu_e$", "valleyA2_157": r"valley $A=2$, $\nu_\mu$",
           "e_valleyA2_157": r"valley $A=2$, $\nu_e$", "valley_off_A2.5_147": r"valley off $A=2.5$, $\nu_\mu$", "e_valley_off_A2.5_147": r"valley off $A=2.5$, $\nu_e$"}
    fmt = lambda x: "$" + x.replace(">", ">").replace("<=", r"\le") + "$"
    T = [r"\begin{tabular}{lcccccc}", r"\hline", r"input & observed & expected & no compilation & SPI $95\%$ & largest allowed \\", r"\hline"]
    for key in CFG["inputs"]:
        P = ns["floor"](ns["CFG"]["inputs"][key])
        if len(P) < 2: continue
        b = [edges(P, "base", p) for p in ("strong", "ref", "weak")]; sp = edges(P, "spi95", "ref")
        T.append(f"{LAB[key]} & {fmt(b[0][0])}--{fmt(b[2][0])} & {fmt(edges(P, 'exp', 'ref')[0])} & {fmt(edges(P, 'noF', 'ref')[0])} & {fmt(sp[0])} & {fmt(b[0][1])}--{fmt(b[2][1])} \\\\")
    T += [r"\hline", r"\end{tabular}"]
    open(os.path.join(B, "../manuscript/sm_table_mcont.tex"), "w").write("\n".join(T) + "\n")
