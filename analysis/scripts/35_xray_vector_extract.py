"""35 — Vector extraction of published X-ray limits on sin^2(2theta) from the arXiv PDFs.
(1) Krivonos et al., PRL 133, 261002 (2024), arXiv:2405.17861v2, Fig. 3 left: NuSTAR stray-light 95% CL upper limits (one-sided,
    Delta chi^2 = 2.71) for 11 Milky Way halo profiles; red solid = NFW McMillan 2017 (reference profile), black dashed = median expected.
    The curves are vector polylines: their vertices are read exactly (PyMuPDF get_drawings), and the log axes are calibrated with the
    tick marks (x: 6 to 40 keV; y: 1e-10 to 1e-15). Reading error < 0.1 pt, i.e. < 0.1% in m_s and < 1% in sin^2 2theta.
    The feature near 40 keV is instrumental (Krivonos et al.). Legend entries are matched by stroke color and dash pattern.
(2) The earlier NuSTAR limits as compiled in Fischer et al. (arXiv:2211.06200) Fig. 10.
(3) Akita et al., arXiv:2507.20659, Fig. 1: boundary of the combined X-ray exclusion, for comparison only.
Inputs: refs/pdfs/*.pdf (see refs/pdfs/README.md)
Outputs: refs/data/xray/nustar_krivonos2024_fig3.txt, nustar_compilation_fischer2023fig10.txt, akita2025_fig1_xray_boundary.txt
Run: python 35_xray_vector_extract.py"""
import os, numpy as np, pymupdf
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
CFG = dict(pdf=os.path.join(B, "refs/pdfs/2405.17861_Krivonos.pdf"), page=4, xpanel_max=326.0,
           xcal=((89.49313354492188, 6.0), (295.0419921875, 40.0)), ycal=((68.57026672363281, -10.0), (208.61766052246094, -15.0)),
           legend={("(1.0, 0.0, 0.0)", "[] 0"): "NFW_McMillan2017_ref", ("(0.0, 0.0, 0.0)", "[ 1.9425 .84000006 ] 0"): "median_expected",
                   ("(0.0, 0.0, 0.5019607543945312)", "[ 1.3125 1.3125 ] 0"): "NFW_Eilers2019", ("(1.0, 0.0, 1.0)", "[ 5.25 1.3125 ] 0"): "NFW_Sofue2020",
                   ("(0.0, 0.5019607543945312, 0.0)", "[ .97125 .42000003 ] 0"): "EIN_Ou2024", ("(0.11764705926179886, 0.5647059082984924, 1.0)", "[] 0"): "NFW_Cautun2020",
                   ("(0.11764705926179886, 0.5647059082984924, 1.0)", "[ .97125 .42000003 ] 0"): "cNFW_Cautun2020", ("(0.0, 0.5019607543945312, 0.0)", "[] 0"): "gNFW_Ou2024",
                   ("(1.0, 0.49803921580314636, 0.3137255012989044)", "[ 1.6800001 .42000003 .2625 .42000003 ] 0"): "gNFW_Lim2023",
                   ("(0.29411765933036804, 0.0, 0.5098039507865906)", "[ .97125 .42000003 ] 0"): "BUR_Nesti2013",
                   ("(0.0, 0.0, 1.0)", "[ 2.625 1.3125 ] 0"): "NFW_Lin2019", ("(0.29411765933036804, 0.0, 0.5098039507865906)", "[] 0"): "NFW_Nesti2013"},
           mgrid=np.round(np.geomspace(6.25, 39.6, 160), 4), out=os.path.join(B, "refs/data/xray/nustar_krivonos2024_fig3.txt"))
(xa, ma), (xb, mb) = CFG["xcal"]; (ya, la), (yb, lb) = CFG["ycal"]
m_of = lambda x: 10**(np.log10(ma) + (x - xa) / (xb - xa) * np.log10(mb / ma))
s_of = lambda y: 10**(la + (y - ya) / (yb - ya) * (lb - la))
p = pymupdf.open(CFG["pdf"])[CFG["page"] - 1]
curves = {}
for g in p.get_drawings():
    if g["rect"].x1 > CFG["xpanel_max"] or g.get("type") != "s" or len(g["items"]) < 50: continue
    key = (str(tuple(g.get("color"))), g.get("dashes")); name = CFG["legend"].get(key)
    if name is None: continue
    V = []
    for it in g["items"]:
        if it[0] == "l": V += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
    V = np.array(sorted(set((round(x, 4), round(y, 4)) for x, y in V)))
    curves[name] = np.column_stack([m_of(V[:, 0]), s_of(V[:, 1])])
names = ["NFW_McMillan2017_ref", "median_expected"] + sorted(n for n in curves if n not in ("NFW_McMillan2017_ref", "median_expected"))
assert set(names) == set(curves) and len(curves) == 12, sorted(curves)
# resample onto the union of all vertex masses, so that each curve keeps its vertices exactly,
# and include the reference profile in the envelope
_allm = np.unique(np.concatenate([curves[n][:, 0] for n in names])); CFG["mgrid"] = np.round(_allm[(_allm >= 6.25) & (_allm <= 39.6)], 5)
cols = [np.exp(np.interp(np.log(CFG["mgrid"]), np.log(curves[n][:, 0]), np.log(curves[n][:, 1]), left=np.nan, right=np.nan)) for n in names]
prof = np.array([cols[0]] + cols[2:]); env = np.nanmin(prof, axis=0), np.nanmax(prof, axis=0)
hdr = ["# NuSTAR stray-light 95% CL upper limits on sin^2(2theta), Krivonos et al. PRL 133, 261002 (2024), arXiv:2405.17861v2 Fig. 3 (left).",
       "# Vector extraction from the arXiv PDF (scripts/35_xray_vector_extract.py); vertices exact, axis calibration from tick marks;",
       "# log-log interpolation between vertices onto the m grid below. Reference profile = NFW McMillan 2017 (their Fig. 1). 40 keV feature instrumental (paper).",
       "# columns: m_s[keV] " + " ".join(names) + " min_over_profiles max_over_profiles"]
rows = [f"{m:.5f} " + " ".join(f"{c[k]:.4e}" for c in cols) + f" {env[0][k]:.4e} {env[1][k]:.4e}" for k, m in enumerate(CFG["mgrid"])]
open(CFG["out"], "w").write("\n".join(hdr + rows) + "\n")
r = curves["NFW_McMillan2017_ref"]
print("vertices per curve:", {n: len(v) for n, v in curves.items()})
for m in (8, 10, 15, 20, 25, 30, 35, 39):
    k = np.argmin(abs(CFG["mgrid"] - m)); print(f"m={m}: ref {cols[0][k]:.3e}  profiles {env[0][k]:.3e}-{env[1][k]:.3e}  expected {cols[1][k]:.3e}")
# ---- (2) Akita+ Fig. 1, right panel (L_mu = -L_tau, nu_mu mixing): black solid boundary of the gray 'X-rays' region (217-segment polyline, width 0.45)
CFA = dict(pdf=os.path.join(B, "refs/pdfs/2507.20659_Akita.pdf"), page=2, panel=(345.7, 546.7), xcal=((392.2, 1.0), (546.7, 2.0)),
           ycal=((207.1, -16.0), (74.0, -8.0)), out=os.path.join(B, "refs/data/xray/akita2025_fig1_xray_boundary.txt"))
pa = pymupdf.open(CFA["pdf"])[CFA["page"] - 1]
(xa2, la2), (xb2, lb2) = CFA["xcal"]; (ya2, ly2), (yb2, lyb2) = CFA["ycal"]
best = None
for g in pa.get_drawings():
    r = g["rect"]
    if r.x0 < 300 or g.get("type") != "s" or tuple(g.get("color") or ()) != (0.0, 0.0, 0.0) or len(g["items"]) < 100: continue
    best = g
V = []
for it in best["items"]:
    if it[0] == "l": V += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
# boundary value at a given x: interpolate every segment (drawing order) that spans x; the excluded region lies above the curve, so take the
# lowest sin^2 2theta (largest page y) among the spanning segments (= the envelope; vertical steps of the step-like curve are then handled correctly)
segs = [(it[1].x, it[1].y, it[2].x, it[2].y) for it in best["items"] if it[0] == "l"]
xg = np.linspace(CFA["panel"][0] + 0.05, CFA["panel"][1] - 0.05, 1200); yg = []
for x in xg:
    ys = [y0 + (y1 - y0) * (x - x0) / (x1 - x0) for x0, y0, x1, y1 in segs if min(x0, x1) <= x <= max(x0, x1) and x1 != x0]
    yg.append(max(ys) if ys else np.nan)
V = np.column_stack([xg, yg]); V = V[np.isfinite(V[:, 1])]
mA = 10**(la2 + (V[:, 0] - xa2) / (xb2 - xa2) * (lb2 - la2)); sA = 10**(ly2 + (V[:, 1] - ya2) / (yb2 - ya2) * (lyb2 - ly2))
open(CFA["out"], "w").write("# Akita+ arXiv:2507.20659 Fig. 1 (right): boundary of the combined X-ray exclusion (their refs. [2-10]); vector extraction (script 35).\n"
                            "# Sampled on 1200 points: lowest boundary value among the polyline segments spanning each mass (envelope). columns: m_s[keV] sin^2(2theta)\n"
                            + "\n".join(f"{m:.4f} {s:.4e}" for m, s in zip(mA, sA)) + "\n")
print("Akita boundary: n =", len(mA), "m range %.2f-%.2f" % (mA.min(), mA.max()))
for m in (6, 8, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60):
    k = np.argmin(abs(mA - m)); print(f"  m={m}: Akita X-ray boundary ~{sA[k]:.2e} (at m={mA[k]:.2f})")
# ---- (3) Fischer+ arXiv:2211.06200v2 Fig. 10 (p. 14): purple NuSTAR curve = "maximum of Neronov, Malyshev & Eckert 2016; Perez+ 2017; Ng+ 2019;
#      Roach+ 2020; Roach+ 2022" (their caption), i.e. the earlier NuSTAR analyses. Axis calibration from the dashed grid lines (x: 10..1e4 keV,
#      y: 1e-9..1e-27). Stroke colour (0.5, 0, 0.5), width 0.87. Used together with Krivonos+ 2024 (strongest of the two at each mass).
CFF = dict(pdf=os.path.join(B, "refs/pdfs/2211.06200_Fischer.pdf"), page=14, xg=(74.88, 421.19), yg=(127.22, 350.11),
           out=os.path.join(B, "refs/data/xray/nustar_compilation_fischer2023fig10.txt"))
pf = pymupdf.open(CFF["pdf"])[CFF["page"] - 1]
mxf = lambda x: 10**(1 + (x - CFF["xg"][0]) / (CFF["xg"][1] - CFF["xg"][0]) * 3); syf = lambda y: 10**(-9 - (y - CFF["yg"][0]) / (CFF["yg"][1] - CFF["yg"][0]) * 18)
segs = [g for g in pf.get_drawings() if g.get("type") == "s" and tuple(round(c, 2) for c in (g.get("color") or ())) == (0.5, 0.0, 0.5)
        and abs((g.get("width") or 0) - 0.87) < 0.01 and g["rect"].x0 < 470]
g = max(segs, key=lambda g: len(g["items"])); V = []
for it in g["items"]:
    if it[0] == "l": V += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
V = np.array(sorted(set((round(x, 4), round(y, 4)) for x, y in V)))
Mf, Sf = mxf(V[:, 0]), syf(V[:, 1])
open(CFF["out"], "w").write("# Earlier NuSTAR limits (maximum of Neronov+2016, Perez+2017, Ng+2019, Roach+2020, Roach+2022) as drawn in Fischer+ arXiv:2211.06200v2 Fig. 10;\n"
                            "# vector extraction (script 35). columns: m_s[keV] sin^2(2theta)\n" + "\n".join(f"{m:.4f} {s:.4e}" for m, s in zip(Mf, Sf)) + "\n")
print("Fischer NuSTAR compilation: n =", len(Mf), "m range %.2f-%.2f" % (Mf.min(), Mf.max()))
