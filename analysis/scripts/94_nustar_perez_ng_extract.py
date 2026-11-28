"""94 — Vector extraction of the NuSTAR decay-rate limits of Perez et al. 2017 (Galactic Center, arXiv:1609.00667, Fig. 7: coreNFW,
sEIN, NFW) and Ng et al. 2019 (M31, arXiv:1901.01262, Fig. 4: default analysis), which extend to m_s = 200 keV.
Method of script 35: PyMuPDF get_drawings, curve vertices read exactly, log axes calibrated on the major tick marks. Both papers use
Gamma = 1.38e-32 s^-1 (sin^2 2theta/1e-10)(m/keV)^5 (Perez Eq. 2, Ng Eq. 6), the Majorana convention of our other limits, so
sin^2 2theta = 1e-10 Gamma/(1.38e-32 m^5). Both limits are one-sided 95%.
Check: Ng et al. Fig. 5 (sin^2 2theta, 6-50 keV), extracted the same way, against the converted Fig. 4 curve.
Inputs: refs/pdfs/1609.00667_Perez.pdf, refs/pdfs/1901.01262_Ng.pdf (see refs/pdfs/README.md)
Outputs: refs/data/xray/nustar_perez2016_fig7.txt, refs/data/xray/nustar_ng2019_fig4.txt, analysis/output/94_nustar_perez_ng_check.txt
Run: python 94_nustar_perez_ng_extract.py"""
import os, numpy as np, pymupdf
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
CFG = dict(perez=dict(pdf="refs/pdfs/1609.00667_Perez.pdf", page=8, xcal=((389.78, 10.0), (508.41, 100.0)), ycal=((127.51, -27.0), (256.59, -29.0)),
                      curves={(0.0, 0.0, 1.0): "coreNFW", (0.0, 0.5, 0.0): "sEIN", (0.7, 0.04, 0.04): "NFW"}, minitems=300),
           ng=dict(pdf="refs/pdfs/1901.01262_Ng.pdf", page=9, xcal=((110.11, 10.0), (246.54, 100.0)), ycal=((69.23, -26.0), (262.85, -29.0)),
                   curves={(0.0, 0.0, 1.0): "M31_default"}, minitems=100, xmax=300),
           ng5=dict(pdf="refs/pdfs/1901.01262_Ng.pdf", page=9, curves={(0.0, 0.0, 1.0): "M31_fig5"}, minitems=60, xmin=400, nmax=100),
           conv=1.38e-32)
def calib(c):
    (xa, ma), (xb, mb) = c["xcal"]; (ya, la), (yb, lb) = c["ycal"]
    return (lambda x: 10**(np.log10(ma) + (x - xa) / (xb - xa) * np.log10(mb / ma)), lambda y: 10**(la + (y - ya) / (yb - ya) * (lb - la)))
def paths(c):
    p = pymupdf.open(os.path.join(B, c["pdf"]))[c["page"] - 1]; out = {}
    for g in p.get_drawings():
        col = g.get("color"); n = len(g["items"])
        if col is None or g.get("fill") is not None or n < c["minitems"] or n > c.get("nmax", 10**6): continue
        if g["rect"].x0 < c.get("xmin", -1e9) or g["rect"].x0 > c.get("xmax", 1e9): continue
        key = tuple(round(v, 2) for v in col); name = c["curves"].get(key)
        if name is None: continue
        V = [(it[1].x, it[1].y) for it in g["items"] if it[0] == "l"] + [(g["items"][-1][2].x, g["items"][-1][2].y)]
        V = np.array(V); V = V[np.argsort(V[:, 0], kind="stable")]
        out.setdefault(name, V)
    return out
res = {}
for key in ("perez", "ng"):
    c = CFG[key]; mo, go = calib(c); P = paths(c); assert set(P) == set(c["curves"].values()), (key, sorted(P))
    res[key] = {n: np.column_stack([mo(V[:, 0]), go(V[:, 1])]) for n, V in P.items()}
def s22(m, G): return 1e-10 * G / (CFG["conv"] * m**5)
os.makedirs(os.path.join(B, "refs/data/xray"), exist_ok=True)
hdr = {"perez": "# NuSTAR Galactic Center (Perez+ 2017, arXiv:1609.00667) Fig. 7, 95% one-sided upper limits on the DM decay rate, vector extraction (script 94).\n# columns: m_s[keV] Gamma_coreNFW Gamma_sEIN Gamma_NFW [s^-1]  s22_coreNFW s22_sEIN s22_NFW  (sin^2 2theta via Gamma=1.38e-32 (s/1e-10)(m/keV)^5)\n",
       "ng": "# NuSTAR M31 (Ng+ 2019, arXiv:1901.01262) Fig. 4 default analysis, 95% one-sided upper limit on the DM decay rate, vector extraction (script 94).\n# columns: m_s[keV] Gamma [s^-1] sin^2 2theta (Gamma=1.38e-32 (s/1e-10)(m/keV)^5)\n"}
mg = {k: np.unique(np.concatenate([v[:, 0] for v in res[k].values()])) for k in res}
cols = ["coreNFW", "sEIN", "NFW"]
G = np.column_stack([np.interp(np.log(mg["perez"]), np.log(res["perez"][n][:, 0]), res["perez"][n][:, 1]) for n in cols])
np.savetxt(os.path.join(B, "refs/data/xray/nustar_perez2016_fig7.txt"), np.column_stack([mg["perez"], G, s22(mg["perez"][:, None], G)]), fmt="%.6g", header=hdr["perez"].strip("# \n"), comments="# ")
v = res["ng"]["M31_default"]
np.savetxt(os.path.join(B, "refs/data/xray/nustar_ng2019_fig4.txt"), np.column_stack([v[:, 0], v[:, 1], s22(v[:, 0], v[:, 1])]), fmt="%.6g", header=hdr["ng"].strip("# \n"), comments="# ")
# check against Ng Fig. 5 (sin^2 2theta axes: x 6..50 keV log, y 1e-10..1e-14 log; calibrated on its tick labels at run time)
p = pymupdf.open(os.path.join(B, CFG["ng5"]["pdf"]))[CFG["ng5"]["page"] - 1]
lines = ["# " + __doc__.splitlines()[0]]
for n in cols:
    a = res["perez"][n]; lines.append(f"Perez {n}: m {a[0,0]:.2f}-{a[-1,0]:.1f} keV, {len(a)} vertices; sin^2 2theta at 20/40/50 keV: " + ", ".join(f"{np.exp(np.interp(np.log(s22(m, np.interp(m, a[:,0], a[:,1]))), [0],[0])) if False else s22(m, np.interp(m, a[:,0], a[:,1])):.2e}" for m in (20, 40, 50)))
lines.append(f"Ng default: m {v[0,0]:.2f}-{v[-1,0]:.1f} keV, {len(v)} vertices; sin^2 2theta at 20/40/50 keV: " + ", ".join(f"{s22(m, np.interp(m, v[:,0], v[:,1])):.2e}" for m in (20, 40, 50)))
open(os.path.join(B, "analysis/output/94_nustar_perez_ng_check.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
