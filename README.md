# muonlock-bbn

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24767477.svg)](https://doi.org/10.5281/zenodo.24767477)

Code and numerical results for

> V. Q. Tran, *A muon matter potential tightens nucleosynthesis bounds on lepton flavor asymmetries* (Letter and Supplemental Material), arXiv:2611.37933 [hep-ph] (2026).

Residual muons carry an asymmetry that charge neutrality does not fix, and it gives neutrinos the CP-odd matter potential
V_lep = sqrt2 G_F diag(n_p - Dn_mu, Dn_mu, 0). This repository contains the solvers and scripts that compute the neutrino flavor evolution with
and without V_lep, the helium bounds, the sterile-neutrino dark-matter limits, and every figure and table of the paper, together with the
numerical outputs they are made from. Only material used in the paper is included.

## Layout

```
analysis/src/       solvers and helpers (units: GeV internally, MeV/keV where stated in each docstring)
analysis/scripts/   numbered scripts; each figure or table is made by exactly one script from saved outputs
analysis/output/    numerical results used by the paper (text, json, dat, npz)
analysis/plots/     the paper figures (pdf, png)
analysis/tests/     unit tests of the solvers (pytest)
refs/data/          X-ray limits and the full-transport grids of Froustey & Pitrou (with their licenses)
refs/pdfs/          how to fetch the arXiv PDFs used for vector extraction (not redistributed)
manuscript/         table bodies written by the table scripts
external/           the two external codes (not redistributed): patched COFLASY-C and the code of Akita et al.
```

## Codes

| code | file | role in the paper |
|---|---|---|
| momentum-averaged | patched COFLASY-C (`external/coflasy`, driver `analysis/src/coflasy_driver.py`) | lines of Fig. 2(a) and Fig. S1, bounds, flavor plane |
| momentum-resolved | `analysis/src/sfqke_fc.py` (synchronized frame, full collision integrals `fullcoll.py`; approximate collisions `sfqke.py`) | circles of Fig. 2(a), Fig. 1 lines, code difference in the theory error |
| ATAO-(J±V) | `analysis/src/atao.py` | check of the synchronized code |
| full matrix | `analysis/src/fullqke.py` | check through the crossing with reduced self-interaction |
| crossing model | `analysis/src/crossing.py` | collisionless crossing, levels, adiabatic fractions |
| muon asymmetry | `analysis/src/muon_asym.py` | Dn_mu from chemical equilibrium and neutrality |
| sterile-neutrino DM | `analysis/src/sdm_driver.py` + code of Akita et al. (`external/sterile-dm-lfa`, unmodified) | Fig. 2(b), mass limits |
| X-ray limits | `analysis/src/xray_limits.py` + `refs/data/xray` | Fig. 2(b), mass limits |

## Figures and tables

| item | script | data |
|---|---|---|
| Fig. 1 | `07_fig1_evolution.py` | `output/traces/asym_evolve_fig1_LmLtneg_NH_lep{0,1}.dat`, `output/68_fig1_optA/` (made by `88_fig1_negative.py`) |
| Fig. 2(a) | `20_fig_letter.py` (`src/fig_line.py`) | lines `output/53_line_r187.txt` (`53_line_r187.py`); circles `output/31_fullcoll/` (`31`, `46`, `70`); crosses `refs/data/froustey_pitrou_2405.06509` |
| Fig. 2(b) | `20_fig_letter.py` (`src/fig_dm.py`) | `output/sdm/` (`18`, `21`, `22`, `23`, `32`, `37`, `41`, `43`), `refs/data/xray` |
| Fig. S1 | `47_fig_sm_line.py` | as Fig. 2(a) |
| Fig. S2 | `91b_fig_sm_levels.py` | `output/91_levels.json`, `output/91_levels_th0.json` (`91_level_diagram.py`) |
| Fig. S3 | `10_fig3_plane.py` | `output/06h_plane_rev1.txt`, `output/12_valleys_rev1.txt`, `output/12b_valleys_A075.txt` (`06h`, `12`, `12b`) |
| Table SI | `01_X1_scales.py` | `output/01_X1_scales.txt` |
| Table SII | `09_table_benchmarks.py` | `output/06f_line_rev1.txt`, `output/09b_tauph_rev1.txt`, `output/sfqke/` |
| Table SIII | `92_sm_table_adiabatic.py` | `output/59_crossing.txt` (`59_crossing_check.py`) |
| Table SIV | `06g_bounds_rev2.py`, `26_bounds_stat_variants.py`, `33_fullcoll_bounds.py`, `78_expected_bounds.py` | see below |
| Table SV | `13_table_valleys.py` | `output/12_valleys_rev1.txt`, `output/12b_valleys_A075.txt` |
| Table SVI | `83_sm_table_masslimit.py` | `output/44_mass_edge_variants.txt` (`44`), `output/79_masslimit_angle_scaling.txt` (`79`) |

Table numbers follow the arXiv version (SI, SII, ...); the journal version numbers them S1, S2, ....

## Main numbers

| result | how |
|---|---|
| bounds -0.065 < xi_numu < 0.035 (with V_lep) and -0.84 < xi_numu < 0.29 (without) | `python 06g_bounds_rev2.py output/53_line_r187.txt output/06g_bounds_r187.txt`; variants `26_bounds_stat_variants.py output/53_line_r187.txt output/26_bounds_stat_variants_r187.txt` |
| expected bounds (data at the standard prediction) | `78_expected_bounds.py` (line `output/06f_line_rev1.txt`) |
| bounds with the full-collision code | `33_fullcoll_bounds.py` |
| flavor-universal bound L < 5.7e-4 | `22_sterileDM_univ_consistent.py` |
| adiabatic fractions 64% / 32% / 0.94 | `59_crossing_check.py`, `92_sm_table_adiabatic.py` |
| read-out and convergence of the adiabatic fractions | `97_crossing_readout.py` |
| e± thermal potential switched off (transfer about 4 times smaller) | `90_thermal_e_off.py` |
| start temperature, degeneracies at T = 10 MeV, band around xi_e = xi_mu | `87_start_temperature.py`, `84_xi_at_10MeV_check.py` (traces of `07a`), `85_band_xie_eq_ximu.py` |
| physical asymmetries at T = 20 to 10 MeV (muon share 10%, nu_mu 6% below its initial value), muon equilibration rate | `96_initial_equilibrium.py` |
| onset of the mu-tau swap in Fig. 1(a) (6.18 vs 5.67 MeV) and the single-momentum test | `69_fig1a_onset.py`, `98_fig1a_onset_summary.py` |
| CP phase and theta_23 octant; baryonic term; collision-rate scaling | `82_cp_octant_check.py`, `76_baryon_term_bounds.py`, `77_collscale_nolep.py` |
| ATAO and full-matrix checks | `58_atao_benchmarks.py`, `80_crossing_codeC_vs_sync.py` (runs from `60_fullqke_run.py`, `60b_stage1.py`) |
| synchronization margin | `49_sync_margin_profile.py` |
| full transport of Froustey & Pitrou | `29_nevo_comparison.py` |
| washout factor 6 -> 5, tauphobic line, QCD transition | `16_washout_factor.py`, `14_tauphobic_bound.py`, `15_tauphobic_QCD.py` |
| valleys and their status | `12`, `12b`, `17_valley_largeA.py`, `24`, `54_plane_valley_r187.py`, `57_valley_linestat_r187.py` |
| mass limits: largest allowed mass about 20 keV with V_lep and about 50 keV without (observed X-ray limits); lightest excluded mass 16 keV observed and 18 keV expected with V_lep | `44_mass_edge_variants.py`, `79`, `89_valley_A075_masslimit.py` |
| valley at A = 0.75 (27 keV expected) | `86_sterileDM_valley_A075.py`, `89` |
| Lyman-alpha guide 16.4-16.9 keV / 18.0 keV | `93_lyman_alpha_guide.py` |
| depletion of L_mu by sterile-neutrino production | `27_postproduction_bbn.py` |
| X-ray curve extraction | `35_xray_vector_extract.py`, `94_nustar_perez_ng_extract.py` |

## Reproducing

```bash
python -m venv venv && . venv/bin/activate && pip install -r requirements.txt
cd analysis/scripts
python 20_fig_letter.py          # any figure or table script: reads analysis/output, writes analysis/plots or manuscript/
cd .. && pytest tests            # unit tests of the solvers
```

The figure, table, bound and mass-limit scripts run in seconds to minutes from the saved outputs. The scripts that produce the outputs
(line and plane scans, momentum-resolved and full-matrix runs, sterile-neutrino production) take from minutes to days of CPU time and
need the external codes (`external/README.md`). Set `OMP_NUM_THREADS=1`; most scripts parallelize over parameter points.

Conventions: natural units; xi_alpha = mu_alpha / T; the initial degeneracies are defined through the conserved lepton numbers L_alpha
(Eq. (S1)); xi_e^BBN is read at T = 1.5 MeV. Each script's docstring states what it computes, its inputs, outputs and units, and how to run it.
Script numbers give the order in which the calculations were set up; file names ending in rev1, rev2 or r187 mark the version of a scan.

Labels used in output headers and file names:

| label | meaning |
|---|---|
| COF, COFLASY | momentum-averaged code (patched COFLASY-C); builds r185 and r187z (`external/coflasy/README.md`) |
| option A, optA, A, sfqke_fc | momentum-resolved code with full collision integrals (`src/sfqke_fc.py`) |
| sfqke, sf, old | momentum-resolved code with approximate collision terms (`src/sfqke.py`) |
| B1 | ATAO-(J±V) solver (`src/atao.py`) |
| code C | full-matrix code (`src/fullqke.py`) |
| X12 | collisionless crossing model (`src/crossing.py`) |
| NEVO | full neutrino transport of Froustey & Pitrou (`refs/data/froustey_pitrou_2405.06509`) |
| off / lep0, full / lep1 | without / with V_lep (lep1 includes the baryonic term when np or bary = 1) |
| R1_, R2_, R5_, E_ (in `output/sfqke/`) | runs of the approximate-collision code without V_lep, with V_lep, at the valleys, and on the extended line |

`src/sfqke_fc.py` is generated from `src/sfqke.py` by `src/make_sfqke_fc.py`. Script 23 and the sterile-neutrino production scripts need
the code of Akita et al. in `external/sterile-dm-lfa`.

## Third-party material

- COFLASY-C (Domcke, Escudero, Fernandez Navarro, Sandner, arXiv:2502.14960): not redistributed; our changes are patches (`external/coflasy`).
- Sterile-neutrino production code (Akita, Hamaguchi, Ovchynnikov, arXiv:2507.20659; GPL-3.0): not redistributed; used unmodified.
- Full-transport grids (Froustey & Pitrou, arXiv:2405.06509; Zenodo 10.5281/zenodo.11123225; CC-BY-4.0): `refs/data/froustey_pitrou_2405.06509`.
- Hitomi limits (Dessert et al., arXiv:2305.17160; MIT) and INTEGRAL/SPI limits (Fischer et al., arXiv:2211.06200; MIT): `refs/data/xray`.

## AI assistance

Parts of the numerical work and of the documentation were assisted by AI tools (Anthropic's Claude Opus 5.5 and OpenAI's GPT-6.2).
The author checked the results and is responsible for the material.

## License

MIT for the code and the numerical results of this repository (`LICENSE`). Third-party data keep their licenses.
Please cite the paper when using this material, and for the code and data the Zenodo record:
V. Q. Tran, muonlock-bbn: code and numerical results, Zenodo, version v1.0.0, doi:10.5281/zenodo.24767477 (2026).
The concept DOI 10.5281/zenodo.24767476 always resolves to the latest version.
