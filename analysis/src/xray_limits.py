"""X-ray limits on sin^2(2theta) used in Letter Fig. 2(b) and the mass-limit scripts.
NuSTAR: the strongest, at each mass, of
  (i)  Krivonos+ PRL 133, 261002 (2024) stray light, 95% CL, 11 halo profiles (refs/data/xray/nustar_krivonos2024_fig3.txt), and
  (ii) the earlier NuSTAR analyses as compiled in Fischer+ arXiv:2211.06200 Fig. 10 (refs/data/xray/nustar_compilation_fischer2023fig10.txt),
       which stops at m_s = 40 keV, and
  (iii) the full published ranges of Perez+ 2017 (Galactic Center, arXiv:1609.00667 Fig. 7, 95% one-sided,
       profiles NFW / sEIN / coreNFW, m_s = 6-200 keV) and Ng+ 2019 (M31, arXiv:1901.01262 Fig. 4, 95% one-sided, m_s = 10-200 keV)
       (refs/data/xray/nustar_perez2016_fig7.txt, nustar_ng2019_fig4.txt; script 94), which cover 40.0-40.52 keV.
  All vector-extracted from the arXiv PDFs (scripts 35, 94). Profile spread: strong = min(K_min, F, P_NFW, Ng), ref = min(K_ref, F, P_sEIN, Ng),
  weak = min(K_max, F, P_coreNFW, Ng) (Perez profiles paired with the min / reference / max of Krivonos+; Ng is a single curve).
SPI: Fischer+ released data, 8 profiles (refs/data/xray/spi_Mixing_*.txt), m >= 40.5 keV.
Hitomi: Dessert+ released data (hitomi_*.npy), 2-30 keV."""
import os, glob
import numpy as np
X = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "refs", "data", "xray")
def _li(m, mm, ss):
    return np.exp(np.interp(np.log(m), np.log(mm), np.log(ss), left=np.nan, right=np.nan))
PEREZ_COL = {"strong": 6, "ref": 5, "weak": 4}   # columns of nustar_perez2016_fig7.txt: s22 for NFW / sEIN / coreNFW
def early(m, prof="ref"):
    """Earlier NuSTAR analyses at masses m (sin^2 2theta, NaN where none): min of the Fischer+ Fig. 10 compilation, Perez+ 2017 (profile prof)
    and Ng+ 2019. prof in strong / ref / weak."""
    m = np.asarray(m, float)
    f = np.loadtxt(os.path.join(X, "nustar_compilation_fischer2023fig10.txt")); f = f[np.argsort(f[:, 0])]
    p = np.loadtxt(os.path.join(X, "nustar_perez2016_fig7.txt")); n = np.loadtxt(os.path.join(X, "nustar_ng2019_fig4.txt"))
    return np.fmin(np.fmin(_li(m, f[:, 0], f[:, 1]), _li(m, p[:, 0], p[:, PEREZ_COL[prof]])), _li(m, n[:, 0], n[:, 2]))
def nustar(grid=None):
    """Returns m, strong, ref, weak (sin^2 2theta) for the combined NuSTAR limit."""
    k = np.loadtxt(os.path.join(X, "nustar_krivonos2024_fig3.txt"))
    m = np.geomspace(k[0, 0], 200.0, 3000) if grid is None else np.asarray(grid)
    out = []
    for col, prof in ((-2, "strong"), (1, "ref"), (-1, "weak")):   # min over profiles, reference (NFW McMillan 2017), max over profiles
        K = _li(m, k[:, 0], k[:, col])
        out.append(np.fmin(K, early(m, prof)))   # fmin ignores NaN: where only one analysis covers the mass, it is used
    return (m, *out)
def spi():
    d = [np.loadtxt(f) for f in sorted(glob.glob(os.path.join(X, "spi_Mixing_*.txt")))]
    return [x[np.argsort(x[:, 0])] for x in d]
def hitomi():
    return np.load(os.path.join(X, "hitomi_masses.npy"), allow_pickle=False), np.load(os.path.join(X, "hitomi_UL.npy"), allow_pickle=False)
def akita_boundary():
    return np.loadtxt(os.path.join(X, "akita2025_fig1_xray_boundary.txt"))
