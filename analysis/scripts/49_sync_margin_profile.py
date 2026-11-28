"""49 — Synchronization margin R(T) along trajectories of the momentum-resolved code with full collisions.
R = sqrt(2) G_F T^3 min_{a!=b} |d_a - d_b| / max_{p,p'} ||Omega_p - Omega_p'||, with d_a the eigenvalues of the asymmetry matrix and the
vacuum spread Delta m^2_31/(2T) (1/y_min - 1/y_max) of the momentum grid in the denominator. The thermal-potential and collision-rate spreads
are smaller below 5 MeV and are neglected, which overestimates R slightly. (Script 31 stores the minimum margin with the mean momentum
p = 3.15 T instead of the spread, which is larger by 1/(3.15 (1/y_min - 1/y_max)) = 6.2 on the N = 40 grid.)
Settings of scripts 31 and 33 (N = 40, 20 -> 0.8 MeV). Points: xi_mu = -0.065, -0.0707 (near the bound for xi_mu < 0) and +0.0354 (near
the bound for xi_mu > 0).
Outputs: analysis/output/49_sync_margin_profile.txt (R at 5, 3, 2, 1.5, 1.2, 1.0, 0.8 MeV and the minimum), analysis/output/49_R_<x>.npy (T, R)
Run: python 49_sync_margin_profile.py"""
import os, sys, time, importlib.util
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
_spec = importlib.util.spec_from_file_location("s31", os.path.join(HERE, "31_fullcoll_benchmarks.py")); _m = importlib.util.module_from_spec(_spec)
sys.modules["s31"] = _m; _spec.loader.exec_module(_m); S31 = vars(_m)
CFG = dict(xmu=[-0.065, -0.0706749100041349, 0.03535086295382621], Tq=[5.0, 3.0, 2.0, 1.5, 1.2, 1.0, 0.8], workers=3)
def one(xmu):
    sys.path.insert(0, os.path.join(B, "src")); import sfqke_fc as sf
    C = S31["CONFIG"]; tab = sf.thermo_table(T0=20.0, Tmin=0.5)
    m = sf.SFQKE_FC("NH", N=C["N"], ymax=C["ymax"], lep=1, bary=1, scale=1.0, table=tab)
    r = m.run([0.0, xmu, -xmu], Tend=C["Tend"], n_out=C["n_out"], **C["steps"])
    y = np.asarray(m.y); spread = 1 / y.min() - 1 / y.max()
    T = np.asarray(r["T"]); R = []
    for t, Dk in zip(T, r["D"]):
        ev = np.sort(np.linalg.eigvalsh(Dk)); gap = np.diff(ev).min()
        R.append(np.sqrt(2) * S31["GF"] * t**3 * gap / (S31["DM31"] / (2 * t) * spread))
    R = np.array(R); np.save(os.path.join(B, f"output/49_R_{xmu:+.4f}.npy"), np.vstack([T, R]))
    k = np.argmin(R); q = [float(np.interp(-tq, -T, R)) for tq in CFG["Tq"]]
    return f"{xmu:+.4f} | " + " ".join(f"{v:9.3g}" for v in q) + f" | min {R[k]:.3g} at {T[k]:.2f} MeV | xi_e(1.5) {sf_xi(r, T)}"
def sf_xi(r, T):
    import sfqke; k = int(np.argmin(abs(T - 1.5))); return f"{sfqke.xi_from_dn(r['dnavg'][k][0]):+.5f}"
if __name__ == "__main__":
    with ProcessPoolExecutor(CFG["workers"]) as ex: res = list(ex.map(one, CFG["xmu"]))
    out = ["# " + __doc__.splitlines()[0], "# xi_mu | R at " + " ".join(f"{t:g}" for t in CFG["Tq"]) + " MeV | minimum | xi_e"] + res
    open(os.path.join(B, "output/49_sync_margin_profile.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
