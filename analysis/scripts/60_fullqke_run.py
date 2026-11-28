"""60 — Full-matrix code (src/fullqke.py; code C in the outputs): one benchmark, resumable, single core.
Every momentum mode carries a full 3x3 density matrix; there is no synchronized or adiabatic ansatz.
Stage 1 (once): the momentum-resolved code with full collisions (option A, src/sfqke_fc.py, settings of script 31) from 20 MeV with
  flavor-diagonal Fermi-Dirac spectra, xi = (0, xi_mu, -xi_mu), to T_start, then on to T_end as the reference on the same grid
  -> <tag>_init.npz (state at T_start, reference dnavg(T)).
Stage 2: the full-matrix code from the stage-1 state at T_start (rho_i = Q diag(n_i) Q^dag, optional random seed eps) to T_end. A diagnostics
  row is appended to <tag>.txt every dsout e-folds and the state is checkpointed to <tag>_ckpt.npz after every row, so an interrupted job
  continues from the last row. States at CFG["Tsnap"] go to <tag>_snap.npz. When finished, <tag>.json holds the configuration, the
  read-outs at 1.5 MeV and T_end, and the timing.
Read-out: xi_e from the vacuum-mass-basis projection of the asymmetry matrix (dnavg[0], as scripts 31 and 58), from A_ee directly, and
averaged over ln a across each row interval. The initial state and every checkpoint carry a fingerprint of the configuration and the source
code, and a resume refuses a mismatch. Defaults: damp = 1 (co-rotating damping of the fast components; matches directly evaluated collisions
to 0.3% in the fast components and 4e-4 in the asymmetry), hcmax = 5e-4, cext = 0 (half-step midpoint).
Run: python 60_fullqke_run.py TAG XIMU T_START [key=value ...]
  keys (defaults in CFG): N theta eps seed musc lep Tend dsout hcmax jtol damp (1 = co-rotating damping, 0 = full collision term frozen as a
  source) procs (five multipliers, separated by "," or "/"; use "/" when passing them through qsub -v, which splits at commas)
  environment: OUTDIR (default ../output/60_fullqke); MAXWALL [hours] (default 46): stop after the row that crosses it and exit with code 3"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(B, "src"))
CFG = dict(N=40, ymax=20.0, theta=0.3, eps=0.0, seed=0, musc=1.0, lep=1.0, Tend=0.8, dsout=0.002, hcmax=5e-4, jtol=1e-14, damp=1, cext=0,
           procs="1,1,1,1,1", Tsnap=[2.5, 2.0, 1.8, 1.6, 1.5, 1.4, 1.2, 1.0, 0.8],
           optA=dict(c_osc=0.0025, c_coll=0.3, c_cr=0.05, hmax=2e-3, hcmax=2e-3, T0=20.0, n_out=300))


def parse(argv):
    tag, ximu, Tst = argv[1], float(argv[2]), float(argv[3])
    cfg = dict(CFG)
    for kv in argv[4:]:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise SystemExit(f"unknown key {k}")
        cfg[k] = type(cfg[k])(v) if not isinstance(cfg[k], str) else v
    cfg["N"] = int(cfg["N"]); cfg["seed"] = int(cfg["seed"]); cfg["damp"] = int(cfg["damp"]); cfg["cext"] = int(cfg["cext"])
    return tag, ximu, Tst, cfg


CODE = ["fullqke.py", "fullcoll.py", "atao.py", "sfqke_fc.py", "sfqke.py", "mqke.py", "units.py"]


def fingerprint(ximu, Tst, cfg, stage):
    """Configuration and source hashes that a reused initial state (stage 1) or checkpoint (stage 2) must match."""
    import hashlib
    keys = ["N", "ymax", "lep", "Tend", "optA", "Tsnap"] if stage == 1 else sorted(k for k in cfg if k != "optA")
    h = hashlib.sha256()
    for f in (CODE if stage == 2 else CODE[1:]):
        h.update(open(os.path.join(B, "src", f), "rb").read())
    h.update(open(os.path.abspath(__file__), "rb").read())          # the driver (stage 1 and stage 2 live here)
    return json.dumps(dict(ximu=ximu, Tst=Tst, cfg={k: cfg[k] for k in keys}, code=h.hexdigest()[:16]), sort_keys=True)


def stage1(path, ximu, Tst, cfg):
    import sfqke_fc as sf
    o = cfg["optA"]; lep = cfg["lep"]
    tab = sf.thermo_table(T0=o["T0"], Tmin=0.5)
    m = sf.SFQKE_FC("NH", N=cfg["N"], ymax=cfg["ymax"], lep=lep, bary=lep, table=tab)
    xi = np.array([0.0, ximu, -ximu])
    n = np.array([[1 / (np.exp(yy - xa) + 1) for xa in xi] for yy in m.y]); nb_ = np.array([[1 / (np.exp(yy + xa) + 1) for xa in xi] for yy in m.y])
    Q = np.eye(3, dtype=np.complex128); lTk, KA, KB, PLL, PRR, PLR = m.ektab
    args = lambda: (m.y, m.w, m.om, m.M, m.lep, m.lT, m.tab, o["c_osc"], o["c_coll"], o["c_cr"], o["hmax"], o["hcmax"])
    tail = lambda: (1e-8, m.bary, lTk, KA, KB, PLL, PRR, PLR, m.nnk, m.procs, m.scale, m.GLd, m.GRd, m.gam_coef)
    t0 = time.time()
    _, _, Q, n, nb_, *_ = sf.evolve_fc(o["T0"], Tst, Q, n, nb_, *args(), np.array([0.0, np.log(o["T0"] / Tst)]), *tail())
    Q0, n0, nb0 = Q.copy(), n.copy(), nb_.copy()
    s_out = np.linspace(0.0, np.log(Tst / cfg["Tend"]), o["n_out"])
    s_out = np.unique(np.concatenate([s_out, [np.log(Tst / T) for T in cfg["Tsnap"] if cfg["Tend"] <= T < Tst]]))   # exact read-out temperatures
    Dout, *_ = sf.evolve_fc(Tst, cfg["Tend"], Q.copy(), n.copy(), nb_.copy(), *args(), s_out, *tail())
    U = m.U
    dnavg = np.array([[sum(U[a, k] ** 2 * (U.T @ D @ U)[k, k].real for k in range(3)) for a in range(3)] for D in Dout])
    np.savez(path, Q=Q0, n=n0, nb=nb0, refT=Tst * np.exp(-s_out), refdnavg=dnavg, refAee=np.real(Dout[:, 0, 0]), refA=Dout, sec=time.time() - t0,
             fp=fingerprint(ximu, Tst, cfg, 1))


def main():
    tag, ximu, Tst, cfg = parse(sys.argv)
    tstart = time.time(); maxwall = 3600.0 * float(os.environ.get("MAXWALL", "46"))
    outd = os.environ.get("OUTDIR", os.path.join(B, "output", "60_fullqke")); os.makedirs(outd, exist_ok=True)
    P = lambda suf: os.path.join(outd, tag + suf)
    import fullqke as fq, sfqke
    if not os.path.exists(P("_init.npz")):
        print(f"[{tag}] stage 1: option A 20 -> {Tst} -> {cfg['Tend']} MeV, N = {cfg['N']}", flush=True)
        stage1(P("_init.npz"), ximu, Tst, cfg)
    ini = np.load(P("_init.npz"))
    if "fp" not in ini.files or str(ini["fp"]) != fingerprint(ximu, Tst, cfg, 1):
        raise SystemExit(f"[{tag}] {P('_init.npz')} was made with another configuration or code; use a new tag or delete it")
    procs = tuple(float(v) for v in cfg["procs"].replace("/", ",").split(","))
    m = fq.FullQKE(N=cfg["N"], ymax=cfg["ymax"], T0=Tst, lep=cfg["lep"], bary=cfg["lep"], procs=procs, musc=cfg["musc"])
    s_end = np.log(Tst / cfg["Tend"])
    fp2 = fingerprint(ximu, Tst, cfg, 2)
    if os.path.exists(P("_ckpt.npz")):
        c = np.load(P("_ckpt.npz"))
        if "fp" not in c.files or str(c["fp"]) != fp2:
            raise SystemExit(f"[{tag}] checkpoint was written with another configuration or code; use a new tag or delete it")
        R, Rb, s, nsub, wall = c["R"].copy(), c["Rb"].copy(), float(c["s"]), int(c["nsub"]), float(c["wall"])
        nrows = int(c["nrows"])
        snaps = {k: c[k] for k in c.files if k.startswith("snap_")}
        lines = open(P(".txt")).read().split("\n")
        hdr = [l for l in lines[:2] if l.startswith("#")]
        body = [l for l in lines[len(hdr):] if l.strip()]
        if len(body) < nrows:
            raise SystemExit(f"[{tag}] text output has {len(body)} rows, checkpoint expects {nrows}")
        with open(P(".txt"), "w") as f:                    # drop rows written after the last checkpoint (or a partial row)
            f.write("\n".join(hdr + body[:nrows]) + "\n")
        print(f"[{tag}] resume at T = {Tst * np.exp(-s):.4f} MeV, substeps {nsub}, rows {nrows} (dropped {len(body) - nrows})", flush=True)
    else:
        R, Rb = m.state_from_sync(ini["Q"], ini["n"], ini["nb"])
        if cfg["eps"] > 0:
            R, Rb = m.seed(R, Rb, cfg["eps"], np.random.default_rng(cfg["seed"]))
        s, nsub, wall = 0.0, 0, 0.0; snaps = {}; nrows = 0
        with open(P(".txt"), "w") as f:
            f.write(f"# code C {tag}: xi_mu = {ximu}, T_start = {Tst} MeV, cfg = {json.dumps({k: v for k, v in cfg.items() if k != 'optA'})}\n")
            f.write("# T_cm[MeV] A_ee A_mumu A_tautau dnavg_e dnavg_mu dnavg_tau xie_avg xie_inst desync |offdiag A|/|A| substeps wall[s]"
                    " T_mid[MeV] xie_avg(A averaged over ln a across the row interval)\n")
    Um = m.U
    def xi_tavg(Aav):
        Am = Um.T @ Aav @ Um
        return sfqke.xi_from_dn(sum(Um[0, k] ** 2 * Am[k, k].real for k in range(3)))
    def row(R, Rb, s, s0=None, Aav=None):
        A, dn, dnavg, ds = m.readout(R, Rb)
        off = np.sqrt(np.sum(np.abs(A - np.diag(np.diag(A))) ** 2)) / np.linalg.norm(A)
        T = Tst * np.exp(-s)
        if Aav is None or not np.any(Aav):
            tail = f" {T:.6f} {sfqke.xi_from_dn(dnavg[0]):+.7e}"
        else:
            tail = f" {Tst * np.exp(-0.5 * (s + s0)):.6f} {xi_tavg(Aav):+.7e}"
        return T, f"{T:.6f} " + " ".join(f"{v:+.9e}" for v in list(dn) + list(dnavg)) + \
            f" {sfqke.xi_from_dn(dnavg[0]):+.7e} {sfqke.xi_from_dn(dn[0]):+.7e} {ds:.4e} {off:.4e} {nsub} {wall:.0f}" + tail + "\n"
    if s == 0.0 and nrows == 0:
        with open(P(".txt"), "a") as f:
            f.write(row(R, Rb, s)[1])
        nrows = 1
    pending = [T for T in cfg["Tsnap"] if T < Tst * np.exp(-s) - 1e-9 and f"snap_T{T:g}_R" not in snaps]
    while s < s_end - 1e-12:
        s_tgt = min(s + cfg["dsout"], s_end)
        if pending and np.log(Tst / pending[0]) < s_tgt - 1e-12:
            s_tgt = np.log(Tst / pending[0])
        t0 = time.time(); s_prev = s
        R1, Rb1, s1, ns, nm, sw, Aav = m.advance(R.copy(), Rb.copy(), s, s_tgt, theta=cfg["theta"], hcmax=cfg["hcmax"], jtol=cfg["jtol"],
                                                 damp=cfg["damp"], cext=cfg["cext"])
        if sw >= 12 or not (np.all(np.isfinite(R1)) and np.all(np.isfinite(Rb1))):   # reject before any output or checkpoint
            raise SystemExit(f"[{tag}] Jacobi did not converge (sweeps {sw}) or non-finite state between T = {Tst * np.exp(-s):.4f} and "
                             f"{Tst * np.exp(-s_tgt):.4f} MeV; stopped, the checkpoint is the last good state")
        R, Rb, s = R1, Rb1, s1
        nsub += ns; wall += time.time() - t0
        T, line = row(R, Rb, s, s_prev, Aav)
        if pending and abs(T - pending[0]) < 1e-9 * T:
            snaps[f"snap_T{pending[0]:g}_R"] = R.copy(); snaps[f"snap_T{pending[0]:g}_Rb"] = Rb.copy(); pending.pop(0)
        with open(P(".txt"), "a") as f:
            f.write(line)
        nrows += 1
        np.savez(P("_ckpt.tmp.npz"), R=R, Rb=Rb, s=s, nsub=nsub, wall=wall, nrows=nrows, fp=fp2, **snaps)
        os.replace(P("_ckpt.tmp.npz"), P("_ckpt.npz"))
        if time.time() - tstart > maxwall and s < s_end - 1e-12:
            print(f"[{tag}] MAXWALL reached at T = {T:.4f} MeV; checkpoint written, resubmit to continue", flush=True)
            sys.exit(3)
    np.savez(P("_snap.npz"), **snaps)
    d = np.loadtxt(P(".txt"))
    T = d[:, 0]; k15 = int(np.argmin(abs(T - 1.5)))
    ref = dict(T=ini["refT"], xie=[sfqke.xi_from_dn(v[0]) for v in ini["refdnavg"]])
    r15 = int(np.argmin(abs(ref["T"] - 1.5)))
    if abs(T[k15] - 1.5) > 1e-6 or abs(ref["T"][r15] - 1.5) > 1e-6:
        print(f"[{tag}] WARNING read-out temperatures {T[k15]:.6f} (C) and {ref['T'][r15]:.6f} (A) are not exactly 1.5 MeV", flush=True)
    out = dict(tag=tag, ximu=ximu, Tstart=Tst, cfg={k: v for k, v in cfg.items() if k != "optA"},
               xie_1p5=float(d[k15, 7]), T_1p5=float(T[k15]), xie_end=float(d[-1, 7]), desync_max=float(d[:, 9].max()),
               xie_1p5_tavg=float(d[k15, 14]), Tmid_1p5=float(d[k15, 13]), xie_end_tavg=float(d[-1, 14]),
               optA_xie_1p5=float(ref["xie"][r15]), optA_T_1p5=float(ref["T"][r15]), optA_xie_end=float(ref["xie"][-1]),
               substeps=nsub, wall=wall, stage1_sec=float(ini["sec"]))
    json.dump(out, open(P(".json"), "w"), indent=1)
    print(f"[{tag}] done: xi_e(1.5) = {out['xie_1p5']:+.5f} [time-averaged {out['xie_1p5_tavg']:+.5f}] (option A {out['optA_xie_1p5']:+.5f}), xi_e(end) = {out['xie_end']:+.5f} "
          f"(option A {out['optA_xie_end']:+.5f}), max desync {out['desync_max']:.2e}, {nsub} substeps, {wall / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
