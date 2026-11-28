"""82 — Sensitivity of xi_e at BBN to delta_CP and to the theta_23 octant at the two L_mu - L_tau bounds, with V_lep.
The paper uses delta_CP = 0 and theta_23 = 47.6 deg (0.831 rad, normal ordering).
Method: momentum-resolved code with full collisions (sfqke_fc.SFQKE_FC, settings of script 31: N = 40, ymax = 20), xi = (0, xi_mu, -xi_mu)
at T = 20 MeV, V_lep with the baryon term, normal ordering, read-out at T = 1.5 MeV. The vacuum mass matrix is passed explicitly,
    M = U diag(0, dm21, dm31) U^dagger,  U = R23 U13(delta) R12  (PDG convention, R23 and R12 as in mqke.pmns),
and the oscillation-averaged nu_e asymmetry is computed with the complex U,
    dnavg_e = sum_k |U_ek|^2 (U^dagger D U)_kk,
which equals the code's own read-out for real U. The evolution uses M only through Q^dagger Omega Q, and
K_ab = (Omega'_ab (u_b - u_a) + i X_ab)/(d_b - d_a) stays Hermitian for complex Omega because X is Hermitian.
Validation: delta = 0 with explicit M reproduces the default run (M = None) to rounding.
Second check: COFLASY-C r187z with theta_23 = 0.7398 rad (42.4 deg = 90 - 47.6) against 0.831 (COFLASY-C has delta_CP = 0 built in).
Outputs: analysis/output/82_cp_octant_check.txt, JSON per run in analysis/output/82_cp_octant/
Run: python 82_cp_octant_check.py"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool

CFG = dict(N=40, ymax=20.0, Tend=1.5, n_out=300, workers=3,
           points={"m065": -0.065, "p035": 0.03535086295382621},
           th23_NO=0.831, th23_lo=np.pi / 2 - 0.831,
           runs=[("m065", "default", None, None), ("m065", "explicit_d0", 0.0, 0.831), ("p035", "default", None, None),
                 ("m065", "d_pi2", np.pi / 2, 0.831), ("p035", "d_pi2", np.pi / 2, 0.831),
                 ("m065", "d_pi", np.pi, 0.831), ("p035", "d_pi", np.pi, 0.831),
                 ("m065", "oct_lo", 0.0, np.pi / 2 - 0.831), ("p035", "oct_lo", 0.0, np.pi / 2 - 0.831)])
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(B, "src"))
OUTD = os.path.join(B, "output", "82_cp_octant"); os.makedirs(OUTD, exist_ok=True)


def pmns_cp(th12, th13, th23, d):
    c12, s12, c13, s13, c23, s23 = np.cos(th12), np.sin(th12), np.cos(th13), np.sin(th13), np.cos(th23), np.sin(th23)
    R23 = np.array([[1, 0, 0], [0, c23, s23], [0, -s23, c23]], complex)
    U13 = np.array([[c13, 0, s13 * np.exp(-1j * d)], [0, 1, 0], [-s13 * np.exp(1j * d), 0, c13]], complex)
    R12 = np.array([[c12, s12, 0], [-s12, c12, 0], [0, 0, 1]], complex)
    return R23 @ U13 @ R12


def run(job):
    import sfqke, sfqke_fc as sf
    from mqke import TH12, TH13, DM21, HIER, pmns
    key, var, d, th23 = job
    p = os.path.join(OUTD, f"{key}_{var}.json")
    if os.path.exists(p):
        return json.load(open(p))
    xmu = CFG["points"][key]; xi = [0.0, xmu, -xmu]
    tab = sf.thermo_table(T0=20.0, Tmin=0.5)
    if d is None:
        U = pmns(TH12, TH13, HIER["NH"]["th23"]).astype(complex); M = None
    else:
        U = pmns_cp(TH12, TH13, th23, d); M = (U @ np.diag([0.0, DM21, HIER["NH"]["dm31"]]) @ U.conj().T).astype(np.complex128)
    t0 = time.time()
    m = sf.SFQKE_FC("NH", N=CFG["N"], ymax=CFG["ymax"], lep=1.0, bary=1.0, table=tab, M=M)
    r = m.run(xi, Tend=CFG["Tend"], n_out=CFG["n_out"])
    Dl = r["D"]; T = r["T"]; k = int(np.argmin(abs(T - 1.5)))
    Dm = U.conj().T @ Dl[k] @ U
    dnavg_e = float(sum(abs(U[0, j])**2 * Dm[j, j].real for j in range(3)))
    out = dict(key=key, var=var, delta=d, th23=th23, xmu=xmu, T=float(T[k]), dnavg_e=dnavg_e, xie=sfqke.xi_from_dn(dnavg_e),
               xie_code=sfqke.xi_from_dn(r["dnavg"][k][0]), ndeg=int(r["ndeg"]), sec=time.time() - t0)
    json.dump(out, open(p, "w"), indent=1)
    return out


def coflasy_octant():
    import coflasy_driver as cd
    cd.HIER["NHlo"] = ("2.534e-15", f"{CFG['th23_lo']:.6f}")
    res = {}
    for key, xmu in CFG["points"].items():
        for H in ("NH", "NHlo"):
            r = cd.run((0.0, xmu, -xmu), H, 1, 1.0, base=os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "coflasy/r187z"))
            res[(key, H)] = r["xie"]
    return res


if __name__ == "__main__":
    with Pool(CFG["workers"]) as pool:
        R = pool.map(run, CFG["runs"])
    C = coflasy_octant()
    base = {r["key"]: r["xie"] for r in R if r["var"] == "default"}
    lines = ["# " + __doc__.splitlines()[0], "# synchronized code, full collisions, with V_lep, xi_e at T = 1.5 MeV (oscillation-averaged)",
             "# point variant delta th23[deg] xi_e  ratio_to_default  (xi_e from code read-out for default)"]
    for r in R:
        th = np.degrees(r["th23"]) if r["th23"] is not None else np.degrees(CFG["th23_NO"])
        dd = "-" if r["delta"] is None else f"{r['delta']:.4f}"
        lines.append(f"{r['key']} {r['var']:12s} {dd:>7s} {th:6.2f} {r['xie']:+.6f} {r['xie'] / base[r['key']]:.4f}"
                     + (f"  code {r['xie_code']:+.6f}" if r["var"] == "default" else "") + f"  ndeg {r['ndeg']}  {r['sec']:.0f}s")
    lines.append("# COFLASY-C r187z, theta23 octant (delta_CP = 0 built in): xi_e(47.6 deg), xi_e(42.4 deg), ratio")
    for key in CFG["points"]:
        a, b = C[(key, "NH")], C[(key, "NHlo")]
        lines.append(f"{key} {a:+.6f} {b:+.6f} {b / a:.4f}")
    open(os.path.join(B, "output", "82_cp_octant_check.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
