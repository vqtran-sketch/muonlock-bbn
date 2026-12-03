"""97 — Read-out and convergence of the collisionless adiabatic fractions of Table S3 (SM Sec. IV, Adiabaticity).
Fraction = |y(xi_nue)| / (0.656 y(|xi_mu|)), y = xi + xi^3/pi^2, 0.656 = |U_e1|^2 - |U_e3|^2, from the collisionless crossing model
(src/crossing.py, as script 59; NH, L_mu - L_tau, with V_lep, start T = 7 MeV, rtol 1e-10) for three read-outs of nu_e at T = 1.5 MeV:
  mass  : projection of D onto the vacuum mass states, sum_i |U_ei|^2 (U^dag D U)_ii   (used in Table S3)
  mtavg : the same projection averaged over T = 1.6 to 1.4 MeV
  tavg  : D_ee averaged over T = 1.6 to 1.4 MeV
Convergence: start temperature 6.5 and 7.5 MeV and rtol 1e-11 at xi_mu = -0.065 and +0.0354 (stored by script 59) and at +0.6758 (this script).
SM statements: start temperature and tolerance move the fractions by less than 0.2%; at the bounds the D_ee time average agrees with the
mass read-out to within 5%; for |xi_mu| >= 0.35 it is 10 to 25% larger.
Inputs: analysis/output/59_crossing/*.json; analysis/output/97_crossing_conv/*.json (made by "run", about 10 to 30 min per run).
Output: analysis/output/97_crossing_readout.txt
Run: python 97_crossing_readout.py [run]"""
import os, sys, json, glob, time
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, os.path.join(B, "src"))
CFG = dict(par=dict(th12=0.587, th13=0.148, th23=0.831, dm21=7.53e-17, dm31=2.534e-15), adiab=0.656, atol=1e-14, T_end=1.4,
           conv=[(0.6758, 7.5, 1e-10), (0.6758, 6.5, 1e-10), (0.6758, 7.0, 1e-11)], workers=3)
D59 = os.path.join(B, "output", "59_crossing"); D97 = os.path.join(B, "output", "97_crossing_conv")
y = lambda x: x + x**3 / 3.141592653589793**2


def tag(x, Ts, rtol):
    return f"ximu{x:+.4f}_lep1_Ts{Ts:g}_rtol{rtol:g}"


def run_one(job):
    x, Ts, rtol = job
    import crossing as cr
    t0 = time.time(); m = cr.Crossing(CFG["par"], lep=1.0, bary=1.0)
    r = m.run([0.0, x, -x], T_start=Ts, T_end=CFG["T_end"], rtol=rtol, atol=CFG["atol"])
    r = {k: v for k, v in r.items() if not isinstance(v, list)}; r.update(ximu=x, Ts=Ts, rtol=rtol, sec=time.time() - t0)
    json.dump(r, open(os.path.join(D97, tag(*job) + ".json"), "w")); return r


def frac(r, key):
    return abs(y(r[key])) / (CFG["adiab"] * y(abs(r["ximu"]))) if key in r else float("nan")


if __name__ == "__main__":
    os.makedirs(D97, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(CFG["workers"]) as ex: list(ex.map(run_one, CFG["conv"]))
    out = ["# " + __doc__.splitlines()[0], "# xi_mu     mass   mtavg   tavg   (tavg/mass - 1)   [reference runs, start T = 7 MeV, rtol 1e-10]"]
    for f in sorted(glob.glob(os.path.join(D59, "ximu*_lep1_Ts7_rtol1e-10.json")), key=lambda f: json.load(open(f))["ximu"]):
        r = json.load(open(f))
        out.append(f"{r['ximu']:+8.4f}  {frac(r,'xie_mass'):.4f}  {frac(r,'xie_mass_tavg'):.4f}  {frac(r,'xie_tavg'):.4f}   {frac(r,'xie_tavg')/frac(r,'xie_mass')-1:+.3f}")
    out.append("# convergence: mass read-out relative to the reference run")
    for f in sorted(glob.glob(os.path.join(D59, "ximu*_lep1_Ts[67].5_rtol1e-10.json")) + glob.glob(os.path.join(D97, "*.json"))):
        r = json.load(open(f)); ref = json.load(open(os.path.join(D59, tag(r["ximu"], 7.0, 1e-10) + ".json")))
        out.append(f"{os.path.basename(f)[:-5]:34s} mass {frac(r,'xie_mass'):.4f}  ref {frac(ref,'xie_mass'):.4f}  rel. change {frac(r,'xie_mass')/frac(ref,'xie_mass')-1:+.1e}")
    p = os.path.join(B, "output", "97_crossing_readout.txt"); open(p, "w").write("\n".join(out) + "\n"); print("\n".join(out))
