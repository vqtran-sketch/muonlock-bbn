# X-ray limits on sin^2(2theta) for decaying sterile neutrinos

All limits assume the Majorana decay rate Gamma = 1.38e-32 s^-1 (sin^2 2theta / 1e-10)(m_s / keV)^5. Masses in keV.

## Author-released data (redistributed under their MIT licenses)

- `hitomi_masses.npy`, `hitomi_UL.npy`: Dessert, Ning, Rodd, Safdi, arXiv:2305.17160 (Hitomi blank sky), from
  https://github.com/bsafdi/Hitomi_BSO_for_DM (`data/masses_hitomi_smooth.npy`, `data/UL_power_hitomi_smooth.npy`); m_s = 2.0-30.2 keV,
  95% one-sided, power constrained. License: `LICENSE_Hitomi_BSO_for_DM.txt`. Load with `allow_pickle=False`.
- `spi_Mixing_<PROFILE>.txt`: Fischer, Malyshev, Ducci, Santangelo, arXiv:2211.06200 (INTEGRAL/SPI), from
  https://github.com/fischers98/Twenty-years-of-Dark-Matter-Searches-with-INTEGRAL-SPI (`Fig10Fig11Data/Mixing_Angles/`).
  One file per Milky Way halo profile, m_s >= 40.52 keV. The limit is the mean line flux plus three (stat+syst) standard errors.
  License: `LICENSE_INTEGRAL-SPI.txt`.

## Our vector extractions from the arXiv PDFs (curve vertices read with PyMuPDF; axes calibrated on tick marks)

- `nustar_krivonos2024_fig3.txt` (script 35): Krivonos et al., PRL 133, 261002 (2024), arXiv:2405.17861 Fig. 3, NuSTAR stray light,
  95% CL, 11 halo profiles and the median expected limit, m_s = 6.25-39.6 keV.
- `nustar_compilation_fischer2023fig10.txt` (script 35): the earlier NuSTAR limits (Neronov+ 2016, Perez+ 2017, Ng+ 2019, Roach+ 2020, 2022)
  as drawn in Fischer et al. Fig. 10; a single coarse curve that ends at m_s = 40 keV.
- `nustar_perez2016_fig7.txt` (script 94): Perez et al., arXiv:1609.00667 Fig. 7, NuSTAR Galactic Center, 95% one-sided decay-rate limits
  for the coreNFW, sEIN and NFW profiles, m_s = 6-200 keV, with the converted sin^2 2theta.
- `nustar_ng2019_fig4.txt` (script 94): Ng et al., arXiv:1901.01262 Fig. 4, NuSTAR M31, 95% one-sided, m_s = 10-200 keV, with the converted
  sin^2 2theta. Converted, it agrees with Ng et al. Fig. 5 to within 5% above m_s = 15 keV.
- `akita2025_fig1_xray_boundary.txt` (script 35): boundary of the X-ray region in Akita et al., arXiv:2507.20659 Fig. 1, for comparison only.
  Our combined limit agrees with it to within 20% at m_s = 15-30 keV and differs by up to a factor of two in narrow features up to 39 keV.

`analysis/src/xray_limits.py` combines them: at each mass the strongest NuSTAR limit (Krivonos, the compilation, Perez and Ng), SPI, and Hitomi.
Please cite the original papers when using these limits.
