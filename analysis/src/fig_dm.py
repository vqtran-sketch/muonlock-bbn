"""Drawing of the sterile-neutrino dark-matter panel, Letter Fig. 2(b) (scripts/20_fig_letter.py, letter=True).
Angles: per mass the run with Omega/Omega_DM closest to 1, sin^2 2theta_DM = s/(Omega/Omega_DM) (output/sdm/*.json).
X-ray (src/xray_limits.py): NuSTAR = strongest of Krivonos et al. 2024, the compilation of Fischer et al. Fig. 10, Perez et al. 2017 and
Ng et al. 2019; INTEGRAL/SPI (Fischer et al.); optionally Hitomi (Dessert et al.). NuSTAR and SPI are shaded as one envelope;
dark shading = weakest halo profile, light band = spread over profiles. Units: m_s in keV, sin^2 2theta dimensionless.
letter=True: light gray X-ray shading, no markers, one-column legend, flavor-universal curve green and dashed, drawn on top of the
coinciding curve with V_lep. letter=False draws a fuller version with more inputs (curves list FULL)."""
import os, glob, json
import numpy as np, matplotlib, matplotlib.pyplot as plt
import paper_plotstyle as ps
import xray_limits
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FULL = [("univLBT", "ref", "-"), ("univD", "ref", "--"), ("0.032", "c1", "-"), ("0.039", "c1", "--"), ("0.06", "c1", ":"),
        ("0.0023", "c2", "-"), ("0.0061", "c2", "--")]
LETTER = [("univLBT", "ref", "-"), ("0.032", "c1", "-"), ("0.0023", "c2", "-")]
def floor(pattern):
    """sin^2 2theta_DM per mass from all runs matching pattern (base, _iter, _it*): the run with Omega/Omega_DM closest to 1."""
    best = {}
    for f in glob.glob(os.path.join(B, "output/sdm", pattern)):
        d = json.load(open(f)); m = d["ms"]; q = abs(np.log(d["Omega_ratio"]))
        if m not in best or q < best[m][0]: best[m] = (q, d["s22th"] / d["Omega_ratio"])
    return np.array(sorted((m, v[1]) for m, v in best.items()))
def draw(ax, mrange=(4.5, 70), srange=(2e-16, 1e-9), curves=LETTER, hitomi=False, valley=("v_mu_on_A1_155_m*", "c2"), full_legend=False, letter=False, legend_loc="upper left", spi_xy=(41, 3e-13)):
    XC = "0.80" if letter else ps.COL["band"]                       # X-ray shading colour
    UC = ps.COL["c3"] if letter else ps.COL["ref"]                   # flavor-universal curve color (Letter: green)
    UA = 0.4 if letter else 0.45
    UW = 3.2                                                         # SM: band width in units of LW["main"]
    UDASH = (0, (3.0, 2.0))                                          # Letter: dashed universal line, same width as the others
    _ll = lambda x, d: np.exp(np.interp(np.log(x), np.log(d[:, 0]), np.log(d[:, 1])))   # log-log, as every other limit
    # NuSTAR extends to 200 keV and overlaps SPI above 40.5 keV. One envelope (strongest of NuSTAR and SPI at each mass,
    # per profile end) is shaded, so that overlapping regions are not darkened twice.
    spi = xray_limits.spi()
    sp = np.array([xray_limits._li(np.geomspace(4.0, mrange[1], 4000), d[:, 0], d[:, 1]) for d in spi])
    mg = np.geomspace(4.0, mrange[1], 4000)
    with np.errstate(all="ignore"):
        smin = np.nanmin(np.where(np.isnan(sp), np.inf, sp), 0); smax = np.nanmax(np.where(np.isnan(sp), -np.inf, sp), 0)
    smin[~np.isfinite(smin)] = np.nan; smax[~np.isfinite(smax)] = np.nan
    if hitomi:
        mh, uh = xray_limits.hitomi(); ax.fill_between(mh, uh, 1e-8, color=XC, alpha=0.8, lw=0, zorder=0)
    _, n_strong, n_ref, n_weak = xray_limits.nustar(grid=mg)
    strong, weak = np.fmin(n_strong, smin), np.fmin(n_weak, smax)
    ok = np.isfinite(weak)
    ax.fill_between(mg, np.where(ok, weak, 1e-8), 1e-8, where=ok, color=XC, alpha=0.8, lw=0, zorder=0)
    ax.fill_between(mg, np.where(ok, strong, 1e-8), np.where(ok, weak, 1e-8), where=ok, color=XC, alpha=0.35, lw=0, zorder=0)
    ax.text(*spi_xy, "SPI", fontsize=6, color="0.35"); ax.text(14, 2e-11, "NuSTAR", fontsize=6, color="0.35")
    for key, c, ls in curves:
        P = floor(f"mu_L{key}_m*.json")
        if len(P) < 2: continue
        wide = c == "ref" and not letter                             # Letter: universal as a dashed line on top
        if c == "ref" and letter:
            ax.plot(P[:, 0], P[:, 1], color=UC, ls=UDASH, lw=ps.LW["main"], zorder=5); continue
        ax.plot(P[:, 0], P[:, 1], color=UC if wide else ps.COL[c], ls=ls, lw=(UW if wide else 1.0) * (ps.LW["main"] if ls == "-" else ps.LW["second"]),
                alpha=UA if wide else 1.0, marker=None if (wide or letter) else "o", ms=2.2)
    if valley:
        V = floor(valley[0] + ".json")
        if len(V): ax.plot(V[:, 0], V[:, 1], marker="*", ms=4.5, color=ps.COL[valley[1]], ls="-" if len(V) > 1 else "none", lw=ps.LW["second"], zorder=6)
    hb = [plt.Line2D([], [], color=ps.COL["c1"], lw=ps.LW["main"], label=r"$L_\mu-L_\tau$, without $V_{\rm lep}$"),
          plt.Line2D([], [], color=ps.COL["c2"], lw=ps.LW["main"], label=r"$L_\mu-L_\tau$, with $V_{\rm lep}$"),
          (plt.Line2D([], [], color=UC, ls=UDASH, lw=ps.LW["main"], label="flavor universal") if letter else
           plt.Line2D([], [], color=UC, lw=UW * ps.LW["main"], alpha=UA, label="flavor universal"))]
    if valley: hb.append(plt.Line2D([], [], color=ps.COL[valley[1]], ls="none", marker="*", ms=4.5, label=r"valley, with $V_{\rm lep}$"))
    if full_legend:
        hb += [plt.Line2D([], [], color="k", lw=ps.LW["second"], label="our likelihood"),
               plt.Line2D([], [], color="k", ls="--", lw=ps.LW["second"], label="Domcke et al. criteria"),
               plt.Line2D([], [], color=ps.COL["c1"], ls=":", lw=ps.LW["second"], label=r"$L_\mu=0.06$, Akita et al.")]
    ax.set_xlim(*mrange); ax.set_ylim(*srange); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([5, 10, 20, 40, 70]); ax.set_xticklabels(["5", "10", "20", "40", "70"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"$m_s$ [keV]"); ax.set_ylabel(r"$\sin^22\theta$ for $\Omega_s=\Omega_{\rm DM}$")
    ax.legend(handles=hb, loc=legend_loc, fontsize=5.4, ncol=1 if letter else 2, framealpha=1)
