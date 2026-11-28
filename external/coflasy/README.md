# Patched COFLASY-C (momentum-averaged code)

The momentum-averaged results use COFLASY-C by Domcke, Escudero, Fernandez Navarro and Sandner
(arXiv:2502.14960, https://github.com/mariofnavarro/COFLASY). The upstream repository has no license file,
so this repository does not redistribute it. It ships only our changes, as patches of `coflasy-c.cpp`
against upstream commit `1e5e26e75f9eb01b0002a51a46d21f0746054dbb`.

| patch | used for |
|---|---|
| `coflasy-r187z.patch` | final build: line scan along L_mu - L_tau (`53_line_r187.py`, Fig. 2(a) lines, the quoted bounds), Fig. 1 traces (`88_fig1_negative.py`), plane and valleys (`54_plane_valley_r187.py`), crossing and other checks (59, 76, 82, 84, 85, 87, 90) |
| `coflasy-r185.patch` | earlier build: dense line scans (`06f_line_rev1.py`, `34_line_extension.py`, `40_line_refine.py`), benchmark table, plane scan (`06h_plane_rev1.py`), expected bounds (`78_expected_bounds.py`). At the quoted precision the bounds agree with r187z. |

## What the patches add

- The CP-odd matter potential of the residual charged-lepton asymmetries, V_lep = sqrt2 G_F diag(n_p - Dn_mu, Dn_mu, 0).
  Dn_mu follows from chemical equilibrium and charge neutrality at each step (Fermi-Dirac, iterated for the electron offset).
- Environment switches (default in brackets):
  - `COFLASY_LEP` [0]: 1 switches V_lep on. `COFLASY_LEP_SCALE` [1] multiplies it (stress tests).
  - `COFLASY_NP` [0]: 1 adds the baryonic term sqrt2 G_F n_p.
  - `COFLASY_NUNU`, `COFLASY_NUNU_SCALE`, `COFLASY_NUNU_DEBUG`: CP-even neutrino-neutrino thermal potential (off in the paper runs).
  - `COFLASY_PEFF` [1]: effective momentum factor for momentum-averaging tests.
  - `COFLASY_EPSSCALE` [1]: ODE tolerance scale for convergence tests.
  - r187z only: `COFLASY_FIX_DZNU=1` solves the dz_nu/dt closure self-consistently (secant iteration), and `COFLASY_FIX_ZNU=1`
    uses the physical degeneracy in the muon potential. The paper runs with r187z set both to 1 (the driver scripts do this).

## Build

```bash
cd external/coflasy
git clone https://github.com/mariofnavarro/COFLASY.git upstream
for b in r185 r187z; do
  git -C upstream worktree add ../$b 1e5e26e75f9eb01b0002a51a46d21f0746054dbb
  (cd $b && git apply ../coflasy-$b.patch)
done
```

Then build each copy as described in the upstream README (CMake, Release). Our r187z build added
`-ftrivial-auto-var-init=zero` to `CMAKE_CXX_FLAGS` (clang), which zero-initializes local variables. Without it, about 3 in 14
repeated runs of the same point differed by up to 4% in xi_e at BBN. With it, 15 of 15 repeated runs agreed with each other and
with the majority value; one point still varies by 0.5%, inside the 2% reproducibility error included in the paper's theory error.
The r185 build was compiled without the flag and may show the same intermittent differences. The executable is expected at
`external/coflasy/<build>/build/coflasy-c.exe`. `analysis/src/coflasy_driver.py` uses r185 by default; set `COFLASY_BASE` to
another build directory, or set `MUONLOCK_EXTERNAL` if `external/` lives elsewhere.

Please cite Domcke et al., arXiv:2502.14960, when using COFLASY.
