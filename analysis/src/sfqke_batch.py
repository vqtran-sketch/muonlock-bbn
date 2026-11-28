"""Batch driver for sfqke: python src/sfqke_batch.py <jobs.json> <outdir> [workers]
Each job: dict(tag, H, lep, xi, N, coll, Tend, c_osc). Saves <outdir>/<tag>.json with traces and summary."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from concurrent.futures import ProcessPoolExecutor

def one(job, outdir):
    import sfqke
    p = os.path.join(outdir, job["tag"] + ".json")
    if os.path.exists(p):
        return job["tag"], "cached"
    tab = sfqke.thermo_table(T0=20.0, Tmin=0.5)
    m = sfqke.SFQKE(job["H"], N=job.get("N", 8), lep=job["lep"], coll=tuple(job.get("coll", (1, 1, 1, 1))), table=tab, bary=job.get("bary", 1.0))
    t0 = time.time()
    r = m.run(job["xi"], Tend=job.get("Tend", 0.8), n_out=job.get("n_out", 300), c_osc=job.get("c_osc", 0.05),
              c_coll=job.get("c_coll", 0.3))
    T = r["T"]
    def at(Tq):
        k = int(np.argmin(abs(T - Tq))); return r["dnavg"][k].tolist()
    out = dict(job=job, sec=time.time() - t0, nsteps=int(r["nsteps"]), ndeg=int(r["ndeg"]), T=T.tolist(),
               dn=r["dn"].tolist(), dnavg=r["dnavg"].tolist(), E=r["E"].tolist(),
               dnavg_1p5=at(1.5), dnavg_1p0=at(1.0), dnavg_end=r["dnavg"][-1].tolist())
    out["xie_1p5"] = sfqke.xi_from_dn(out["dnavg_1p5"][0]); out["xie_end"] = sfqke.xi_from_dn(out["dnavg_end"][0])
    json.dump(out, open(p, "w"))
    return job["tag"], f"xie(1.5)={out['xie_1p5']:+.4f} xie(end)={out['xie_end']:+.4f} steps={out['nsteps']} ndeg={out['ndeg']} t={out['sec']:.0f}s"

if __name__ == "__main__":
    jobs = json.load(open(sys.argv[1])); outdir = sys.argv[2]; os.makedirs(outdir, exist_ok=True)
    W = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    with ProcessPoolExecutor(W) as ex:
        futs = [ex.submit(one, j, outdir) for j in jobs]
        for f in futs:
            try:
                tag, msg = f.result(); print(tag, msg, flush=True)
            except Exception as e:
                print("ERROR", repr(e), flush=True)
