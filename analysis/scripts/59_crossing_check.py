"""59 — Collisionless crossing model against the full codes along L_mu - L_tau (normal ordering; SM Table SIII).
The crossing model (src/crossing.py, X12 in the output headers) evolves the synchronized 3x3 asymmetry matrix without collisions. It is
compared with COFLASY-C r187z, with the momentum-resolved code (option A, output/31_fullcoll), with that code at zero collision rates
(A0), and, without V_lep, with the full transport of Froustey & Pitrou (NEVO, src/nevo_grid.py). Gives the adiabatic fractions.
Outputs: raw runs analysis/output/59_crossing/*.json, table analysis/output/59_crossing.txt
Run: python 59_crossing_check.py [run | table]"""
import os, sys, json, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(B, "src"))
CFG = dict(par=dict(th12=0.587, th13=0.148, th23=0.831, dm21=7.53e-17, dm31=2.534e-15),
           rtol=1e-10, atol=1e-14, T_end=1.4,
           on=[-0.6758, -0.35, -0.18, -0.1, -0.0707, -0.065, -0.055, -0.045, -0.04, 0.04, 0.0353508629538, 0.045, 0.05, 0.0707, 0.1, 0.18, 0.35, 0.6758],
           Ts_on=7.0, conv_on=[(-0.065, 7.5, 1e-10), (-0.065, 6.5, 1e-10), (-0.065, 7.0, 1e-9), (0.0353508629538, 7.5, 1e-10), (0.0353508629538, 6.5, 1e-10)],
           off=[0.283, 0.554, 0.804], Ts_off=12.0, conv_off=[(0.554, 18.0, 1e-10)],
           A0=[-0.6758, -0.35, -0.065, 0.0353508629538, 0.35],   # momentum-resolved code with collisions off (scale = 0), same points
           need_tavg=[0.6758, 0.35, 0.065, 0.0353508629538],
           workers=3)
OUTD = os.path.join(B, "output", "59_crossing"); os.makedirs(OUTD, exist_ok=True)


def tag(x, lep, Ts, rtol):
    return f"ximu{x:+.4f}_lep{lep}_Ts{Ts:g}_rtol{rtol:g}"


def one(job):
    x, lep, Ts, rtol = job
    f = os.path.join(OUTD, tag(*job) + ".json")
    if os.path.exists(f):
        r = json.load(open(f))
        if "xie_mass_tavg" in r or abs(x) not in CFG["need_tavg"]:
            return r
    import crossing as cr
    t0 = time.time()
    m = cr.Crossing(CFG["par"], lep=float(lep), bary=float(lep))
    r = m.run([0.0, x, -x], T_start=Ts, T_end=CFG["T_end"], rtol=rtol, atol=CFG["atol"])
    r.update(ximu=x, lep=lep, Ts=Ts, rtol=rtol, sec=time.time() - t0)
    json.dump(r, open(f, "w"))
    return r


def one_A0(x):
    """Momentum-resolved code (src/sfqke_fc.py) with all collision rates scaled to zero: same physics as the crossing model apart from the
    momentum grid, T_gamma(T_cm) from the entropy table and massive e+-.  Tests the H_lep implementation independently."""
    f = os.path.join(OUTD, f"optA0_ximu{x:+.4f}.json")
    if os.path.exists(f):
        return json.load(open(f))
    from sfqke_fc import SFQKE_FC, xi_from_dn
    t0 = time.time()
    m = SFQKE_FC("NH", N=40, ymax=20.0, T0=20.0, lep=1.0, bary=1.0, scale=0.0)
    r = m.run([0.0, x, -x], Tend=1.4, n_out=1200)
    T = r["T"]; w = (T <= 1.6) & (T >= 1.4); k15 = int(np.argmin(abs(T - 1.5)))
    out = dict(ximu=x, T=T.tolist(), dee=r["dn"][:, 0].tolist(), deem=r["dnavg"][:, 0].tolist(),
               xie_mass=xi_from_dn(r["dnavg"][k15][0]), xie_mass_tavg=xi_from_dn(np.mean(r["dnavg"][w, 0])),
               xie_tavg=xi_from_dn(np.mean(r["dn"][w, 0])), nwin=int(w.sum()), sec=time.time() - t0)
    json.dump(out, open(f, "w"))
    return out


def jobs():
    J = [(x, 1, CFG["Ts_on"], CFG["rtol"]) for x in CFG["on"]] + [(x, 1, Ts, rt) for x, Ts, rt in CFG["conv_on"]]
    J += [(x, 0, CFG["Ts_off"], CFG["rtol"]) for x in CFG["off"]] + [(x, 0, Ts, rt) for x, Ts, rt in CFG["conv_off"]]
    return sorted(J, key=lambda j: -abs(j[0]) * (10 if j[1] else 1))      # slowest (large |xi| with H_lep) first


def coflasy(case):
    """COFLASY-C r187z NH line scan: dict xi_mu -> xi_e at BBN.  case 'full' (H_lep on) or 'off'."""
    out = {}
    for l in open(os.path.join(B, "output", "53_line_r187.txt")):
        s = l.split()
        if l.startswith("#") or len(s) < 13 or s[0] != case or s[1] != "NH":
            continue
        out[float(s[5])] = float(s[12])
    return out


def interp_log(d, x):
    """log-|xi| interpolation of a same-sign table at x; nan outside its range."""
    ks = np.array(sorted(k for k in d if np.sign(k) == np.sign(x))); vs = np.array([d[k] for k in ks])
    if ks.size < 2 or not (abs(ks).min() <= abs(x) <= abs(ks).max()):
        return np.nan
    o = np.argsort(abs(ks))
    return float(np.interp(np.log(abs(x)), np.log(abs(ks[o])), vs[o]))


def optionA(x, lep):
    f = os.path.join(B, "output", "31_fullcoll", f"new_ximu{x:+.4f}_lep{lep}_x1.json")
    return json.load(open(f)).get("xie_1p5", np.nan) if os.path.exists(f) else np.nan


def table():
    import nevo_grid
    nev = {}
    for sg in (+1, -1):
        nx, ne = nevo_grid.line(sg, 1.6)
        nev.update({round(float(a), 3): float(b) for a, b in zip(nx, ne)})
    cf = {"full": coflasy("full"), "off": coflasy("off")}
    rs = [json.load(open(os.path.join(OUTD, f))) for f in sorted(os.listdir(OUTD)) if f.endswith(".json") and f.startswith("ximu")]
    L = ["# " + __doc__.splitlines()[0], f"# {time.strftime('%Y-%m-%d %H:%M')}; CFG {json.dumps({k: CFG[k] for k in ('par', 'rtol', 'atol', 'T_end')})}",
         "# xi_e at 1.5 MeV.  X12: mass-basis average | time average over 1.6-1.4 MeV [min, max of d_ee there] | ref: COFLASY r187z (BBN), "
         "option A (1.5 MeV), NEVO (final) | ratios X12(mass)/ref | spectrum error | nfev | time"]
    for r in sorted(rs, key=lambda r: (r["lep"], r["ximu"], r["Ts"], r["rtol"])):
        x, lep = r["ximu"], r["lep"]
        c = interp_log(cf["full" if lep else "off"], x); a = optionA(x, lep); n = nev.get(round(x, 3), np.nan) if not lep else np.nan
        q = lambda ref: r["xie_mass"] / ref if ref == ref and ref else np.nan
        L.append(f"  {x:+.4f} lep{lep} Ts{r['Ts']:g} rtol{r['rtol']:g} | {r['xie_mass']:+.5f} | {r['xie_tavg']:+.5f} [{r['xie_tmin']:+.4f},{r['xie_tmax']:+.4f}] | "
                 f"COF {c:+.5f} A {a:+.5f} NEVO {n:+.5f} | X12/COF {q(c):6.3f} X12/A {q(a):6.3f} X12/NEVO {q(n):6.3f} | "
                 f"{r['spec_err']:.1e} | {r['nfev']} | {r['sec']:.0f}s")
    L.append("# X12 vs option A with collisions off (window 1.6-1.4 MeV averages): xi_mu | X12 mass(1.5) mass-tavg tavg | A0 mass(1.5) mass-tavg tavg | ratios of mass-tavg and tavg")
    for x in CFG["A0"]:
        fa = os.path.join(OUTD, f"optA0_ximu{x:+.4f}.json"); fx = os.path.join(OUTD, tag(x, 1, CFG["Ts_on"], CFG["rtol"]) + ".json")
        if not (os.path.exists(fa) and os.path.exists(fx)):
            continue
        a, r = json.load(open(fa)), json.load(open(fx))
        if "xie_mass_tavg" not in r:
            continue
        L.append(f"  {x:+.4f} | X12 {r['xie_mass']:+.5f} {r['xie_mass_tavg']:+.5f} {r['xie_tavg']:+.5f} | A0 {a['xie_mass']:+.5f} {a['xie_mass_tavg']:+.5f} "
                 f"{a['xie_tavg']:+.5f} (n={a['nwin']}) | {r['xie_mass_tavg'] / a['xie_mass_tavg']:.3f} {r['xie_tavg'] / a['xie_tavg']:.3f}")
    open(os.path.join(B, "output", "59_crossing.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "run") == "run":
        with ProcessPoolExecutor(CFG["workers"]) as ex:
            fa = [ex.submit(one_A0, x) for x in CFG["A0"]]
            fx = [ex.submit(one, j) for j in jobs()]
            for q in fa + fx:
                try:
                    q.result()
                except Exception as e:                     # keep the other points running
                    print("FAILED", repr(e), flush=True)
    table()
