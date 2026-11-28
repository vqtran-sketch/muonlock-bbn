"""31 — Momentum-resolved code with full collision integrals (src/sfqke_fc.py): benchmarks along L_mu - L_tau, normal ordering.
1) Without V_lep at the NEVO grid points xi_mu = +-0.283, +-0.554, +-0.804, against the full transport of Froustey & Pitrou (via
   output/29_nevo_comparison.txt), COFLASY-C (output/06f_line_rev1.txt) and the approximate-collision code (src/sfqke.py, N = 8).
2) With V_lep (muon + baryon terms) at xi_mu = -0.0707, -0.065, -0.0354, +0.0354, +0.0707, -0.676, +0.676, against the approximate-collision
   code (output/sfqke/R2_*.json, run here where missing) and COFLASY-C.
3) Collision rates scaled by 0.5 and 2 at xi_mu = +0.0707 and +0.676; step halving and N = 40 at +0.0707.
4) Final nu_e spectra: oscillation-averaged n_e(y), nbar_e(y), number- and energy-weighted xi_e, two-parameter Fermi-Dirac fit.
Initial xi = (0, xi_mu, -xi_mu) at T = 20 MeV. xi_e from the oscillation-averaged (mass-basis) asymmetry at T_cm = 1.5 MeV and at the
end (0.8 MeV), via (xi + xi^3/pi^2)/6 = Dn/T_cm^3. The function run_job is reused by scripts 33, 46, 70, 77 and 88.
Outputs: analysis/output/31_fullcoll_benchmarks.txt, per-run JSON in analysis/output/31_fullcoll/
Run: OMP_NUM_THREADS=1 python 31_fullcoll_benchmarks.py   (3 worker processes)"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

A01, A005, A1 = 0.0706749100041349, 0.03535086295382621, 0.6758305943504437
CONFIG = dict(
    N=40, ymax=20.0, Tend=0.8, n_out=300,      # production grid dy = 0.5 (N=20, 60 for the grid convergence)
    steps=dict(c_osc=0.0025, c_coll=0.3, c_cr=0.05, hmax=2e-3, hcmax=2e-3),
    workers=3,
    off_ximu=[-0.804, -0.554, -0.283, 0.283, 0.554, 0.804],
    on_ximu=[-A01, -0.065, -A005, A005, A01, -A1, A1],
    variants=[(A01, 0.5), (A01, 2.0), (A1, 0.5), (A1, 2.0)],
    old_on_extra=[-0.065, -A1],          # R2 has no run of the approximate-collision code there
    old=dict(N=8, c_osc=0.0025),         # settings of the R1/R2 runs
)
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(B, "src"))
OUTD = os.path.join(B, "output", "31_fullcoll"); os.makedirs(OUTD, exist_ok=True)
GF, DM31 = 1.1663788e-11, 2.534e-15


def tagf(kind, xmu, lep, scale=1.0, extra=""):
    return f"{kind}_ximu{xmu:+.4f}_lep{int(lep)}_x{scale:g}{extra}"


def run_job(job):
    import sfqke, sfqke_fc as sf
    p = os.path.join(OUTD, job["tag"] + ".json")
    if os.path.exists(p):
        return job["tag"], "cached"
    xmu = job["xmu"]; xi = [0.0, xmu, -xmu]
    tab = sf.thermo_table(T0=20.0, Tmin=0.5)
    t0 = time.time()
    if job["kind"] == "old":
        m = sfqke.SFQKE("NH", N=CONFIG["old"]["N"], lep=job["lep"], coll=(1, 1, 1, 1), table=tab, bary=job["lep"])
        r = m.run(xi, Tend=CONFIG["Tend"], n_out=CONFIG["n_out"], c_osc=CONFIG["old"]["c_osc"])
        extra = dict(nmacro=0)
        y, w = m.y, m.w
        spec = None
    else:
        st = dict(CONFIG["steps"]); fac = job.get("stepfac", 1.0)
        st = {k: v * fac for k, v in st.items()}
        N = job.get("N", CONFIG["N"])
        m = sf.SFQKE_FC("NH", N=N, ymax=CONFIG["ymax"], lep=job["lep"], bary=job["lep"], scale=job.get("scale", 1.0), table=tab)
        r = m.run(xi, Tend=CONFIG["Tend"], n_out=CONFIG["n_out"], **st)
        extra = dict(nmacro=int(r["nmacro"]))
        y, w = m.y, m.w
        sp = m.spectra(r["Q"], r["n"], r["nb"])
        spec = {k: v.tolist() for k, v in sp.items()}
    T = r["T"]
    k15 = int(np.argmin(abs(T - 1.5)))
    D = r.get("D")
    margin = None
    if D is not None:
        mg = []
        for t, Dk in zip(T, D):
            ev = np.sort(np.linalg.eigvalsh(Dk)); gap = np.diff(ev).min()
            mg.append(np.sqrt(2) * GF * t**3 * gap / (DM31 / (2 * 3.15 * t)))
        margin = float(min(mg))
    f = 1 / (np.exp(y) + 1)
    out = dict(job=job, sec=time.time() - t0, nsteps=int(r["nsteps"]), ndeg=int(r["ndeg"]), T=T.tolist(),
               dn=r["dn"].tolist(), dnavg=r["dnavg"].tolist(), y=np.asarray(y).tolist(), w=np.asarray(w).tolist(),
               kappa_n=float(np.sum(w * f * (1 - f)) / (np.pi**2 / 6)),
               xie_1p5=sfqke.xi_from_dn(r["dnavg"][k15][0]), xie_end=sfqke.xi_from_dn(r["dnavg"][-1][0]),
               sync_margin_min=margin, spectra=spec, **extra)
    json.dump(out, open(p, "w"))
    return job["tag"], f"xie(1.5)={out['xie_1p5']:+.5f} xie(end)={out['xie_end']:+.5f} t={out['sec']:.0f}s"


def jobs():
    J = []
    for x in CONFIG["off_ximu"]:
        J.append(dict(tag=tagf("new", x, 0), kind="new", xmu=x, lep=0))
        J.append(dict(tag=tagf("old", x, 0), kind="old", xmu=x, lep=0))
    for x in CONFIG["on_ximu"]:
        J.append(dict(tag=tagf("new", x, 1), kind="new", xmu=x, lep=1))
    for x in CONFIG["old_on_extra"]:
        J.append(dict(tag=tagf("old", x, 1), kind="old", xmu=x, lep=1))
    for x, s in CONFIG["variants"]:
        J.append(dict(tag=tagf("new", x, 1, s), kind="new", xmu=x, lep=1, scale=s))
    J.append(dict(tag=tagf("new", A01, 1, 1.0, "_half"), kind="new", xmu=A01, lep=1, stepfac=0.5))
    J.append(dict(tag=tagf("new", A01, 1, 1.0, "_N20"), kind="new", xmu=A01, lep=1, N=20))
    J.append(dict(tag=tagf("new", A01, 1, 1.0, "_N60"), kind="new", xmu=A01, lep=1, N=60))
    # long runs first
    J.sort(key=lambda j: -abs(j["xmu"]) - (2 if j.get("N", 40) == 60 else 0) - (0.5 if j["kind"] == "new" else 0))
    return J


def load(tag):
    p = os.path.join(OUTD, tag + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


# ------------------------------------------------------------------------------------------- spectra
def spectral_stats(r):
    """Oscillation-averaged final nu_e / nubar_e spectra: number- and energy-weighted xi_e (same grid quadrature as the
    data, temperature T_cm), two-parameter fit n = FD(y/tau - xi), nb = FD(y/tau + xi), residuals."""
    from scipy.optimize import brentq, least_squares
    y = np.array(r["y"]); w = np.array(r["w"])
    n = np.array(r["spectra"]["n_avg"])[:, 0]; nb = np.array(r["spectra"]["nb_avg"])[:, 0]
    FD = lambda yy, t, x: 1 / (np.exp(yy / t - x) + 1)
    dN = np.sum(w * (n - nb)); dE = np.sum(w * y * (n - nb))
    xiN = brentq(lambda x: np.sum(w * (FD(y, 1, x) - FD(y, 1, -x))) - dN, -1, 1)
    xiE = brentq(lambda x: np.sum(w * y * (FD(y, 1, x) - FD(y, 1, -x))) - dE, -1, 1)
    sel = y <= 15
    res = lambda p: np.concatenate([(FD(y, p[0], p[1]) - n)[sel] / FD(y, p[0], p[1])[sel],
                                    (FD(y, p[0], -p[1]) - nb)[sel] / FD(y, p[0], -p[1])[sel]]) * np.sqrt(np.concatenate([w[sel], w[sel]]) / w[sel].sum())
    fit = least_squares(res, [1.0, xiN])
    tau, xif = fit.x
    rel = np.concatenate([(n / FD(y, tau, xif) - 1)[sel], (nb / FD(y, tau, -xif) - 1)[sel]])
    asym = (n - nb) / (FD(y, tau, xif) - FD(y, tau, -xif)) - 1
    return dict(xiN=xiN, xiE=xiE, tau=tau, xifit=xif, maxdev=np.abs(rel).max(), asym_dev=asym[sel & (y >= 1)], ysel=y[sel & (y >= 1)])


def main():
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    J = jobs()
    todo = [j for j in J if not os.path.exists(os.path.join(OUTD, j["tag"] + ".json"))]
    print(f"{len(J)} jobs, {len(todo)} to run", flush=True)
    if todo:
        with ProcessPoolExecutor(CONFIG["workers"]) as ex:
            for tag, msg in ex.map(run_job, todo):
                print(tag, msg, flush=True)
    L = ["# 31_fullcoll_benchmarks — sfqke_fc (full collisions) along L_mu - L_tau, NH",
         f"# date {time.strftime('%Y-%m-%d %H:%M %Z')}; CONFIG: {json.dumps(CONFIG)}",
         "# grid: uniform y_k = k ymax/N; T_gamma(T_cm) from sfqke's entropy table (no nu heating back-reaction); start 20 MeV, FD.",
         "# xi_e(1.5) and xi_e(end = 0.8 MeV) from the oscillation-averaged nu_e asymmetry. 'old' = sfqke with Q6-Q9 collisions, N=8 GL."]
    # --- NEVO and COFLASY off from 29
    nevo = {}
    for l in open(os.path.join(B, "output", "29_nevo_comparison.txt")):
        if l.startswith("#") or "|" not in l:
            continue
        a = [s.split() for s in l.split("|")]
        try:
            nevo[round(float(a[0][0]), 3)] = (float(a[1][0]), float(a[2][0]))
        except Exception:
            pass
    L.append("\n== 1) term OFF (lep=0, bary=0) vs NEVO (full transport, no charged-lepton potential), COFLASY off, old sfqke")
    L.append("   xi_mu  | new xi_e(1.5) xi_e(end) | NEVO xi_e_fin | COFLASY off | old sfqke xi_e(1.5) xi_e(end) | new/NEVO  COF/NEVO  old/NEVO | sync margin min | run time")
    for x in CONFIG["off_ximu"]:
        rn = load(tagf("new", x, 0)); ro = load(tagf("old", x, 0)); nv, cf = nevo.get(round(x, 3), (np.nan, np.nan))
        if rn is None:
            continue
        on = ro["xie_1p5"] if ro else np.nan; oe = ro["xie_end"] if ro else np.nan
        L.append(f"   {x:+.3f} | {rn['xie_1p5']:+.5f} {rn['xie_end']:+.5f} | {nv:+.5f} | {cf:+.5f} | {on:+.5f} {oe:+.5f} | "
                 f"{rn['xie_end']/nv:6.2f} {cf/nv:6.2f} {oe/nv:6.2f} | {rn['sync_margin_min']:.0f} | {rn['sec']:.0f}s (old {ro['sec'] if ro else 0:.0f}s)")
    # --- term on
    cof = {}
    for l in open(os.path.join(B, "output", "06f_line_rev1.txt")):
        s = l.split()
        if s and s[0] == "full" and s[1] == "NH":
            cof[float(s[5])] = float(s[12])
    ck = np.array(sorted(cof)); cv = np.array([cof[k] for k in ck])
    def cof_at(x):
        j = np.argmin(abs(ck - x))
        return (cv[j], "") if abs(ck[j] - x) < 2e-4 else (float(np.interp(x, ck, cv)), " (interp.)")
    r2 = {}
    import glob
    for f in glob.glob(os.path.join(B, "output", "sfqke", "R2_LmLt_A*_phi*_NH_full.json")):
        d = json.load(open(f)); r2[round(d["job"]["xi"][1], 4)] = d
    L.append("\n== 2) term ON (lep=1, bary=1): new vs old sfqke (R2 or run here) vs COFLASY full (06f)")
    L.append("   xi_mu   | new xi_e(1.5) xi_e(end) | old xi_e(1.5) xi_e(end) [src] | COFLASY | new/old(1.5) new/old(end) | new(end)/COF new(1.5)/COF | margin | time")
    for x in CONFIG["on_ximu"]:
        rn = load(tagf("new", x, 1))
        if rn is None:
            continue
        ro = r2.get(round(x, 4)); src = "R2"
        if ro is None:
            ro = load(tagf("old", x, 1)); src = "run31"
        c, note = cof_at(x)
        o15 = ro["xie_1p5"] if ro else np.nan; oe = ro["xie_end"] if ro else np.nan
        L.append(f"   {x:+.4f} | {rn['xie_1p5']:+.5f} {rn['xie_end']:+.5f} | {o15:+.5f} {oe:+.5f} [{src}] | {c:+.5f}{note} | "
                 f"{rn['xie_1p5']/o15:5.2f} {rn['xie_end']/oe:5.2f} | {rn['xie_end']/c:5.2f} {rn['xie_1p5']/c:5.2f} | "
                 f"{rn['sync_margin_min']:.0f} | {rn['sec']:.0f}s")
    # --- variants
    L.append("\n== 3) collision rates x0.5 / x2 (all processes), term on; old sfqke reference variants in brackets")
    oldv = {A01: ("R2X_LmLt_A0.1_phi90_NH_full_coll0.8", "R2X_LmLt_A0.1_phi90_NH_full_coll1.25", "x0.8/x1.25 (R2X)"),
            A1: ("C_LmLt_A1_NH_lep1_N8_half", "C_LmLt_A1_NH_lep1_N8_double", "x0.5/x2 (C batch)")}
    for x in (A01, A1):
        r1 = load(tagf("new", x, 1)); rl = load(tagf("new", x, 1, 0.5)); rh = load(tagf("new", x, 1, 2.0))
        if not (r1 and rl and rh):
            continue
        a, b, lab = oldv[x]
        da, db = (json.load(open(os.path.join(B, "output", "sfqke", t + ".json"))) for t in (a, b))
        base_old = r2[round(x, 4)]
        L.append(f"   xi_mu={x:+.4f}: new xi_e(end) x0.5 {rl['xie_end']:+.5f} ({rl['xie_end']/r1['xie_end']-1:+.1%}), x1 {r1['xie_end']:+.5f}, "
                 f"x2 {rh['xie_end']:+.5f} ({rh['xie_end']/r1['xie_end']-1:+.1%});  at 1.5 MeV {rl['xie_1p5']/r1['xie_1p5']-1:+.1%} / "
                 f"{rh['xie_1p5']/r1['xie_1p5']-1:+.1%}  [old {lab}: {da['xie_end']/base_old['xie_end']-1:+.1%} / {db['xie_end']/base_old['xie_end']-1:+.1%}]")
    # --- convergence
    L.append("\n== Convergence at xi_mu = +0.0707 (term on)")
    r1 = load(tagf("new", A01, 1)); rh = load(tagf("new", A01, 1, 1.0, "_half"))
    r20 = load(tagf("new", A01, 1, 1.0, "_N20")); r60 = load(tagf("new", A01, 1, 1.0, "_N60"))
    for lab, rr in (("all step controls x0.5", rh), ("N = 20 (dy = 1)", r20), ("N = 60 (dy = 1/3)", r60)):
        if r1 and rr:
            L.append(f"   {lab}: xi_e(1.5) {rr['xie_1p5']:+.5f} ({rr['xie_1p5']/r1['xie_1p5']-1:+.2%}), xi_e(end) {rr['xie_end']:+.5f} "
                     f"({rr['xie_end']/r1['xie_end']-1:+.2%}); time {rr['sec']:.0f}s vs {r1['sec']:.0f}s")
    if r1:
        L.append(f"   grid number-quadrature kappa_n - 1 = {r1['kappa_n']-1:+.1e} (N=40) (xi_e not renormalised)")
    # --- spectra
    L.append("\n== 4) final nu_e spectra (oscillation-averaged, T_cm units), term on: number- vs energy-weighted xi_e, FD fit")
    L.append("   xi_mu    | xi_N      xi_E      (xi_E/xi_N - 1) | fit: tau     xi_fit   max|n/FD_fit - 1| (y<=15) | (n-nb)/fit asym - 1 at y = 1,3,5,8,12")
    for x in CONFIG["on_ximu"] + [A01]:
        rn = load(tagf("new", x, 1))
        if rn is None or rn["spectra"] is None:
            continue
        s = spectral_stats(rn)
        ad = np.interp([1, 3, 5, 8, 12], s["ysel"], s["asym_dev"])
        L.append(f"   {x:+.4f} | {s['xiN']:+.5f} {s['xiE']:+.5f} ({s['xiE']/s['xiN']-1:+.2%}) | {s['tau']:.5f} {s['xifit']:+.5f} {s['maxdev']:.2e} | "
                 + " ".join(f"{v:+.3f}" for v in ad))
        if x == A01:
            break
    L.append("   (per-bin n_e, nbar_e, n_mu, ... saved in analysis/output/31_fullcoll/new_*_lep1_x1.json, key 'spectra': n_avg/nb_avg"
             " oscillation-averaged, n_inst/nb_inst instantaneous; columns e, mu, tau)")
    L.append(f"\n# total wall time of this invocation {time.time()-t0:.0f}s")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(B, "output", "31_fullcoll_benchmarks.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
