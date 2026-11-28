"""Physical constants and unit conversions (single source). Internal energy unit: MeV in the QKE codes (COFLASY convention);
GeV conversions are also provided. All values PDG 2024 unless noted."""
import numpy as np

# --- conversions
GEVINV_CM = 1.97327e-14          # 1 GeV^-1 in cm
GEVM2_CM2 = 3.8938e-28           # 1 GeV^-2 in cm^2
HBAR_MEV_S = 6.582119569e-22     # hbar in MeV s

# --- couplings and masses in MeV
GF = 1.1663788e-11               # Fermi constant [MeV^-2]
MW = 80369.2                     # W mass [MeV]
MZ = 91187.6                     # Z mass [MeV]
ME = 0.51099895                  # electron mass [MeV]
MMU = 105.6583755                # muon mass [MeV]
MPL = 1.22089e22                 # Planck mass [MeV]
ZETA3 = 1.2020569031595942
SW2 = 0.23122                    # sin^2 theta_W (MSbar, at m_Z)

def hubble_rad(T, gstar=10.75):
    """H = sqrt(8 pi^3 g*/90) T^2 / M_Pl  [MeV], radiation domination; T in MeV."""
    return np.sqrt(8 * np.pi**3 * gstar / 90.0) * T**2 / MPL
