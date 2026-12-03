"""69 — Onset of the mu-tau swap without V_lep (Fig. 1(a)) under changes of the momentum treatment, and the single-momentum test.
Benchmark NH, initial xi = (0, 0.676, -0.676) (the mirror of Fig. 1), started at T = 20 MeV.
Kinds:
  coflasy peff=<f>  momentum-averaged code (patched COFLASY-C r185); peff scales the vacuum terms by 1/f and the CP-even thermal terms by f.
  optA    N=<n> scale=<f> lep=<0|1>  momentum-resolved code with full collision integrals (src/sfqke_fc.py), collision integrals scaled by f,
          lep=1 with V_lep and the baryonic term as in Fig. 1(b).
  optA    pavg=vac|th|both  the same with the averaged code's single-momentum approximation put back in (a generated copy of sfqke_fc.py in
          which only derivs_fc changes): vacuum term M/(2p) -> M <1/p>/2 with <1/p> = pi^2/(18 zeta3 T_cm), thermal term at
          <p> = 7 pi^4/(180 zeta3) T_cm, the Fermi-Dirac moments used by COFLASY-C.
  further options: therm=noe|nomu|e<f> (drop or scale the CP-even thermal potential of e+- or mu+-), kpair=noe, xi=a,b,c, Tend=<MeV>, stepf=<f>.
Onset markers: T where Delta n_numu falls to 99/95/90/50/0 % of its start. Summary of the runs used in the SM: script 98.
Output: analysis/output/69_fig1a_onset/<tag>.json (T, dn[3], dnavg, markers); the coflasy kind also copies the trace (<tag>.dat).
Run: python 69_fig1a_onset.py coflasy peff=1;  python 69_fig1a_onset.py optA N=40 pavg=both lep=1"""
import os, sys, json, shutil, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, ".."); sys.path.insert(0, os.path.join(B, "src"))
CFG = dict(xi=(0.0, 0.675831, -0.675831), Tend_coflasy=1.5, Tend_optA=4.0, n_out=600,
           steps=dict(c_osc=0.0025, c_coll=0.3, c_cr=0.05, hmax=2e-3, hcmax=2e-3), ymax=20.0, N=40, fracs=(0.99, 0.95, 0.9, 0.5, 0.0))
OUT = os.path.join(B, "output", "69_fig1a_onset"); os.makedirs(OUT, exist_ok=True)

def markers(T, x):
    o = np.argsort(-T); T, x = T[o], x[o]
    return {f"{f}": float(T[np.argmax(x < f * x[0])]) for f in CFG["fracs"]}

kind = sys.argv[1]; kw = dict(a.split("=") for a in sys.argv[2:]); t0 = time.time()
if kind == "coflasy":
    import coflasy_driver as cd
    peff = float(kw.get("peff", 1.0)); tag = f"coflasy_peff{peff:g}"; fn = f"onset_{tag}"
    r = cd.run(CFG["xi"], "NH", 0, 1.0, fname=fn, peff=peff, Tend=CFG["Tend_coflasy"])
    src = f"{cd.BASE}/output/asym_evolve_{fn}.dat"; d = np.loadtxt(src); shutil.copy(src, os.path.join(OUT, f"{tag}.dat"))
    T, dn = d[:, 0], d[:, 1:4]
elif kind == "optA":
    scale = float(kw.get("scale", 1.0)); N = int(kw.get("N", CFG["N"])); pavg = kw.get("pavg", "")
    lep = int(kw.get("lep", 0))      # lep=1: V_lep and baryonic potential on, as in Fig. 1(b)
    therm = kw.get("therm", "")     # nomu / noe: drop the CP-even thermal potential of muons / electrons
    kpair = kw.get("kpair", "")     # noe: zero the synchronized-frame rotation K[a,b] of every pair involving the nu_e-like eigenvector
    xi0 = tuple(float(v) for v in kw["xi"].split(",")) if "xi" in kw else tuple(CFG["xi"])   # neutrino degeneracies (xi(nu_e), xi(nu_mu), xi(nu_tau)) at 20 MeV
    tag = f"optA_scale{scale:g}_N{N}" + (f"_pavg{pavg}" if pavg else "") + (f"_{therm}" if therm else "") + (f"_kpair{kpair}" if kpair else "") + ("_xi" + "_".join(f"{v:g}" for v in xi0) if "xi" in kw else "") + (f"_lep{lep}" if lep else "")
    if pavg or therm or kpair:
        import importlib
        src = open(os.path.join(B, "src", "sfqke_fc.py")).read()
        old_v = "        Om = M / (2.0 * p)\n        Om[0, 0] += -2 * sqrt2GF * p * rpe / MW**2; Om[1, 1] += -2 * sqrt2GF * p * rpm / MW**2\n"
        i = src.index("def derivs_fc("); j = src.index(old_v, i)          # the occurrence inside derivs_fc
        Z3 = 1.2020569031595942
        pv = f"(Tcm * {18 * Z3 / np.pi**2!r})" if pavg in ("vac", "both") else "p"     # 1/<1/p>
        pt = f"(Tcm * {7 * np.pi**4 / (180 * Z3)!r})" if pavg in ("th", "both") else "p"  # <p>
        ce = "0.0 * " if therm == "noe" else (f"{float(therm[1:])!r} * " if therm.startswith("e") and therm != "e" else ""); cm = "0.0 * " if therm == "nomu" else ""   # therm=e<f>: scale the thermal e+- potential by f
        new_v = (f"        Om = M / (2.0 * {pv})\n        Om[0, 0] += -2 * sqrt2GF * {pt} * {ce}rpe / MW**2; "
                 f"Om[1, 1] += -2 * sqrt2GF * {pt} * {cm}rpm / MW**2\n")
        src2 = src[:j] + new_v + src[j + len(old_v):]
        if kpair == "noe":
            old_k = "                K[a, b] = (Ksum[a, b] + 1j * XC[a, b]) / dd\n"; jk = src2.index(old_k, i)
            src2 = src2[:jk] + "                K[a, b] = 0j if (a == ie or b == ie) else (Ksum[a, b] + 1j * XC[a, b]) / dd\n" + src2[jk + len(old_k):]
            old_n = "    ndeg = 0\n"; jn = src2.index(old_n, i)
            src2 = src2[:jn] + old_n + "    ie = np.argmax(np.abs(Q[0, :]) ** 2)\n" + src2[jn + len(old_n):]
        modname = f"_sfqke_fc_pavg_{pavg or 'none'}_{therm or 'all'}_{kpair or 'allK'}".replace(".", "p")
        open(os.path.join(OUT, modname + ".py"), "w").write(src2)
        sys.path.insert(0, OUT); sf = importlib.import_module(modname)
    else:
        import sfqke_fc as sf
    tab = sf.thermo_table(T0=20.0, Tmin=0.5)
    m = sf.SFQKE_FC("NH", N=N, ymax=CFG["ymax"], lep=lep, bary=lep, scale=scale, table=tab)
    Tend = float(kw.get("Tend", CFG["Tend_optA"])); tag += (f"_Tend{Tend:g}" if "Tend" in kw else "")
    st = dict(CFG["steps"]); fs = float(kw.get("stepf", 1.0))   # stepf=<f>: scale c_osc, c_cr, hmax, hcmax by f (convergence test)
    for k in ("c_osc", "c_cr", "hmax", "hcmax"): st[k] *= fs
    tag += (f"_stepf{fs:g}" if "stepf" in kw else "")
    r = m.run(list(xi0), Tend=Tend, n_out=CFG["n_out"], **st)
    T, dn, dnavg = np.asarray(r["T"]), np.asarray(r["dn"]), np.asarray(r["dnavg"])
else:
    raise SystemExit("kind = coflasy | optA")
mk = markers(T, dn[:, 1])
json.dump(dict(kind=kind, kw=kw, T=T.tolist(), dn=dn.tolist(), dnavg=(dnavg.tolist() if kind == "optA" else None), markers=mk, sec=time.time() - t0), open(os.path.join(OUT, tag + ".json"), "w"))
print(tag, {k: round(v, 3) for k, v in mk.items()}, f"{time.time() - t0:.0f} s")
