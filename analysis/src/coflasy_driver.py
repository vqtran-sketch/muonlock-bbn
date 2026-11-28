"""Driver for the patched COFLASY-C (momentum-averaged code; external/coflasy, default build r185).
Writes an ini file from the upstream example.ini, sets the environment switches of the patch, runs the code and parses the
'at BBN' dn_alpha, N_eff, Y_p and D/H. dn_alpha = (n_nu - n_nubar)/T_cm^3 as printed by COFLASY (comoving normalization); xi from
(xi + xi^3/pi^2)/6 = dn (an effective Fermi-Dirac degeneracy normalized to T_cm, used identically for all codes and in the Y_p fit).
The environment variable COFLASY_BASE (or the argument base) selects the build: r185, or r187z with COFLASY_FIX_DZNU=1 and
COFLASY_FIX_ZNU=1 (see external/coflasy/README.md)."""
import os, re, subprocess, tempfile, time
import numpy as np
from scipy.optimize import brentq
BASE = os.path.join(os.environ.get("MUONLOCK_EXTERNAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "external")), "coflasy/r185")
EXE = f"{BASE}/build/coflasy-c.exe"
HIER = {"NH": ("2.534e-15", "0.831"), "IH": ("-2.46e-15", "0.824")}

def run(xi, H="NH", lep=0, scale=1.0, vs=1, Tend=1.5, peff=1.0, eps=1.0, timeout=3600, fname="", np_=0, base=None, extra_env=None):
    base = base or os.environ.get("COFLASY_BASE", BASE); exe = f"{base}/build/coflasy-c.exe"   # base/extra_env: per-call build and env (thread safe)
    s = open(f"{base}/example.ini").read()
    dm31, th23 = HIER[H]
    rep = {r"dm31\s*=.*": f"dm31    = {dm31}", r"theta23\s*=.*": f"theta23 = {th23}", r"vs\s*=.*": f"vs = {vs}",
           r"filename .*": f"filename    = {fname}", r"progressbar.*": "progressbar = no", r"param\s*=.*": "param   = 0",
           r"Tend\s*=.*": f"Tend    = {Tend}"}
    for k, v in rep.items():
        s = re.sub(rf"(?m)^{k}$", v, s)
    for k, x in zip(("xi1", "xi2", "xi3"), xi):
        s = re.sub(rf"(?m)^{k}=.*$", f"{k}= {x:.12g}", s)
    fd, ini = tempfile.mkstemp(suffix=".ini", dir=f"{base}/output")
    tag = fname or os.path.basename(ini)[:-4]   # unique diagnostic-file basename per run (parallel workers)
    s = re.sub(r"(?m)^filename .*$", f"filename    = {tag}", s); os.write(fd, s.encode()); os.close(fd)
    env = dict(os.environ, COFLASY_LEP=str(lep), COFLASY_LEP_SCALE=str(scale), COFLASY_PEFF=str(peff),
               COFLASY_EPSSCALE=str(eps), COFLASY_NUNU="0", COFLASY_NP=str(np_), OMP_NUM_THREADS="1", **(extra_env or {}))
    t0 = time.time()
    try:
        out = subprocess.run(["nice", "-n", "15", exe, ini], cwd=f"{base}/build", env=env, capture_output=True,
                             text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return dict(ok=False, err="timeout", sec=time.time() - t0)
    finally:
        os.remove(ini)
        if not fname:   # diagnostic files of this run are not used (results are parsed from stdout)
            import glob
            for g in glob.glob(f"{base}/output/*{tag}*.dat"):
                os.remove(g)
    m = re.search(r"at BBN\s*:\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)", out)
    if not m:
        return dict(ok=False, err=out[-300:], sec=time.time() - t0)
    r = dict(ok=True, dn=[float(v) for v in m.groups()], sec=time.time() - t0)
    for key, pat in (("Neff", r"Final Neff\s*:\s*([-\d.eE+]+)"), ("Yp", r"YP\s*:\s*([-\d.eE+]+)"), ("DH", r"D/H\s*:\s*([-\d.eE+]+)")):
        mm = re.search(pat, out); r[key] = float(mm.group(1)) if mm else np.nan
    r["warn"] = ("timeout limit" in out) or ("Error" in out)
    r["xie"] = xi_from_dn(r["dn"][0])
    return r

def xi_from_dn(dn):
    return brentq(lambda x: (x + x**3 / np.pi**2) / 6 - dn, -20, 20)
