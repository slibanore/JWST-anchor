"""
config.py -- single source of truth for the JWST-anchored SPHEREx analysis.

Everything more than one notebook must agree on: paths, the fixed cosmology,
every pivot and frozen convention, the flag set, the tag grammar, and the guards
that decide whether a notebook launches an MCMC or loads one.

No physics here. Model functions live in src/model.py, chain handling in
src/chains.py.

Design rules
------------
1. FIXED COSMOLOGY IS NOT A FLAG. All five cosmological parameters are held
   fixed (sigma = 0 in the .param file). The per-redshift table caching in
   src/model.py and the rho_crit in the likelihood .data files assume it.
2. ONE TAG GRAMMAR. Tags come from make_tag(), never written by hand. Two runs
   with the same tag must share every flag; run_guard() enforces it.
3. NOTEBOOKS NEVER LAUNCH BY DEFAULT. run_guard() returns 'load' unless the
   caller passes force=True.
4. ONE DEFINITION OF EVERY NUMBER. A constant a likelihood module reads must be
   written into its .data by launch.install() from here, and pinned by
   tests/test_conventions.py. A value that config cannot reach is a value that
   will drift.
"""
from __future__ import annotations

import functools
import glob
import hashlib
import math
import json
import os
import subprocess
from dataclasses import dataclass, asdict, fields, replace

# ============================================================================
# 1. Paths
# ============================================================================
BASE = os.environ.get('JWSTANCHOR_BASE', '/mnt/DATA/coding/LIMhighz_JWST')

GALLUMI_DIR = f'{BASE}/GALLUMI_public'
MP_DIR = f'{BASE}/montepython_public'
CLASS_DIR = f'{BASE}/class_public'
ANALYSIS_DIR = f'{BASE}/analysis_JWSTanchor'
DATA_DIR = f'{BASE}/data_jwst'                   # observables written by nb 01
CHAIN_DIR = f'{ANALYSIS_DIR}/chains'
# Smoke runs live in their OWN subdirectory of CHAIN_DIR, one folder per tag.
# They are throwaway MontePython output and must not sit beside the production
# runs, where anything scanning CHAIN_DIR would find them.
SMOKE_DIR = f'{CHAIN_DIR}/smoke'
FIG_BASE = f'{ANALYSIS_DIR}/figures'
LIK_SRC = f'{BASE}/likelihoods_jwst'             # our modules, before install
MP_LIK = f'{MP_DIR}/montepython/likelihoods'     # where MontePython reads them
MP_DATA = f'{MP_DIR}/data'                       # where the UVLF text files go


def fig_dir(notebook: str) -> str:
    """Figures namespaced by notebook so a rerun cannot overwrite another's."""
    d = f'{FIG_BASE}/{notebook}'
    os.makedirs(d, exist_ok=True)
    return d


# ============================================================================
# 2. Fixed cosmology (zeus21 v2 defaults, massless neutrinos)
# ============================================================================
# Massless neutrinos, so sigma(R,z) == sigma_cb(R,z) identically and no
# distinction is ever needed.
COSMO = dict(omega_b=0.0223828, omega_cdm=0.1201075, h=0.6781,
             A_s=2.100549e-09, n_s=0.9660499, tau_reio=0.05430842)

# CLASS settings, handed to classy directly and written into the .param file by
# chains.write_param_file (which quotes strings at write time). tau_reio is held
# at the zeus21 default: neither the UVLF nor the HaLF carries information on it.
CLASS_ARGS = {
    'tau_reio': 0.05430842,
    'k_pivot': 0.05,
    'output': 'mPk',
    'P_k_max_1/Mpc': 500.,
    'z_max_pk': 14.,
    'N_ur': 3.044,
    'gauge': 'synchronous',
}
COSMO_DERIVED = dict(sigma8=0.8251, Omega_m=0.3099)   # for assertions only
COSMO_TOL = 1e-4

RHO_CRIT = 276932671674.0864     # Msun / Mpc^3 * h^-2, the zeus21 v2 value

# The cosmology the PUBLISHED luminosity functions assume, (h, Omega_m). Not
# ours: it is the frame the data are quoted in, and every Alcock-Paczynski
# rescaling converts from it.
DATA_REF_COSMO = (0.7, 0.3)

# Redshift cut of the HST compilation whenever the JWST-era block is present:
# 51 of the 61 rows. Written into UVLF_HST_zle8_ST_Z21.data by install().
HST_ZLE8_CUT = 8.5


# ============================================================================
# 3. Pivots and frozen model conventions
# ============================================================================
# Every LINE and DUST redshift trend pivots at z = 5: the centroid of the data
# constraining those sectors, and where the forecast carries most of its S/N.
# The star-formation efficiency pivots at z = 8 instead (SFE_Z_PIV) because that
# is zeus21's own AstroParams._zpivot, and a posterior draw must be usable in an
# unmodified zeus21. Quantities at other redshifts are DERIVED from the chain,
# never obtained by moving a pivot.
Z_PIV = 5.0
LOGSFR_PIV_HA = 1.0       # L_Ha(SFR) power law: dkappa is quoted at this SFR
LOGSFR_PIV_RATIO = 0.6    # R3/R2 and Z-SFR sectors, at their sample's median
LOGSFR_PIV_DUST = 1.0     # attenuation law, where dust ACTS
SFE_Z_PIV = 8.0           # epsilon_*(z) and Mc(z); == zeus21 AstroParams._zpivot

# dkappa and p_Ha are defined about LOGSFR_PIV_HA, A1_dust about LOGSFR_PIV_DUST,
# a0/b0/Z0 about LOGSFR_PIV_RATIO. The first two coincide by choice, so dkappa and
# A1_dust are quoted at the same SFR, but stay separate constants. Moving
# LOGSFR_PIV_HA is an exact reparametrisation, dkappa -> dkappa + (p_Ha - 1) x
# (new - old pivot), a shear with unit Jacobian: it changes no fit and no derived
# quantity while the posterior stays away from the dkappa box. From 0.2 to 1.0,
# the old -0.27 at p_Ha = 1.20 becomes -0.27 + 0.20 x 0.8 = -0.11. Moving
# LOGSFR_PIV_DUST is not exact: A1_dust >= 0 is a box edge at the pivot.

CASE_B_DECREMENT = 2.86   # intrinsic Ha/Hb, Case B, Te = 1e4 K -- FIXED
KAPPA_UV = 1.31e-28       # Murphy+11 / Kennicutt & Evans 2012 far-UV (Starburst99,
                          # Kroupa, Z_sun, constant SF over 100 Myr): 10^-43.35 x nu(1528 A),
                          # to Salpeter with Madau & Dickinson's 0.67
KAPPA_HA_LOG = 41.10      # same model: 41.27 (Kroupa) - log10(1/0.67) = 41.10, = Kennicutt 1998
# kappa_UV of Madau & Dickinson (2014), Salpeter: the convention of their Eq. 15
# fit and of the published UV SFRDs we plot. LITERATURE ONLY -- it places
# published points in their own convention, never enters the model (KAPPA_UV),
# and sits log10(KAPPA_UV / KAPPA_UV_MD14) = 0.057 dex below ours.
KAPPA_UV_MD14 = 1.15e-28

# Version of the likelihood semantics. Recorded in every manifest, so run_guard
# refuses chains sampled with other module code. 2: smooth dust switch
# P(X > 0) in the Halpha and decrement scatter; Barlow's split (dimidiated)
# Gaussian for the asymmetric luminosity-function errors.
LIKELIHOOD_VERSION = 2

# erg of Halpha emitted per ionizing photon absorbed by the gas: Case B,
# T = 1e4 K. Its inverse, 7.28e11, is the coefficient of Austin+26 Eq. (1).
ERG_PER_HA = 1.37e-12
MAG_ZP = 51.63
ALPHA_ACCRETION = 0.79    # exponential accretion, dMh/dz = -0.79 Mh

# dex, ADDITIVE in log10(SFR). Applied to every external SFR entering any
# likelihood: the Curti/Nakajima SED SFRs, the Sandles continuum SFRs and the
# Tsujita SED SFRs. Read by BalmerDec_JWST_Z21 as `salpeter_shift`.
CHABRIER_TO_SALPETER = 0.2

# Direct R3/R2 calibration validity. The direct route is LINEAR in z with no
# boundary freeze, so consumers MUST clip z: zeus21 evaluates the model to
# z ~ 35, where extrapolating b2 would drive R2 down by ~4 dex.
R3R2_ZRANGE = (3.8, 8.9)
Z_RATIO_MAX = 8.9         # named because three modules clip on it
# The SPAN OF THE FITTED SAMPLE, rounded outward to 0.01 (notebook 05 prints it
# and asserts this). A wider range would let the QUADRATIC R3 term run outside
# the data before the clip holds.
# NOT a Sanders quantity: this bounds the DIRECT calibration, which is fitted on
# Nakajima. Sanders' own validity window is SANDERS_X_RANGE, in metallicity, and
# it bounds the metallicity route only. The two happen to agree at the faint end
# -- propagating our Z(SFR) fit, 7.4 < 12+log(O/H) < 8.3 maps to
# logSFR = -1.03 to +2.13 at z = 5 -- which is a useful consistency check, not
# the definition. tests/test_data.py recomputes this span from the table.
R3R2_SFRRANGE = (-0.88, 2.58)   # bounds the fitted Nakajima sample [-0.879, 2.571] (kappa_UV = 1.31e-28)

# Error floors on Phi, applied inside the likelihood modules.
#   MIN_ERROR        blank field: the GALLUMI/Bouwens+21 convention.
#   MIN_ERROR_LENSED lensed data: the published errors of every lensed set here
#     omit the magnification systematic. The GLIMPSE model-to-model spread has
#     median 0.18 dex over three lensing models; half of that as a 1-sigma
#     equivalent is 0.09 dex, i.e. 21 per cent. 0.30 is that measurement rounded
#     UP, with margin for Bouwens+22 and Fu+25, whose magnification systematics
#     are stated to be absent but are never quantified.
MIN_ERROR = 0.20
MIN_ERROR_LENSED = 0.30

# Halpha luminosity cut, inclusive. Removes the brightest few-galaxy bins of
# both HaLF surveys, whose implied SFRs are not securely separable from AGN
# contamination (Fu+25; Matthee+24 Table 5). A cut at the top of our own mean
# relation would be circular, which is why this is set from the literature.
LOGL_MAX = 43.0

# Value p_Ha takes when Flags.fix_pHa is on. 1.0 is Kennicutt's calibration:
# the intrinsic L_Ha-SFR relation is LINEAR by construction, and dkappa already
# carries any normalisation offset, so p_Ha = 1 is the null the fitted value
# should be tested against rather than an arbitrary choice.
PHA_FIXED = 1.0


# Balmer decrement error model.
#   DEC_FRAC_ERR    fractional error on D for rows carrying no published one.
#     Validated against Sandles+24: with 0.20, exactly two of the 22 sub-Case-B
#     rows fall >2 sigma below 2.86, which is the number their Sec. 3 reports.
#     The digitization itself contributes nothing (the two independent readings
#     agree to a median 0.067 per cent), so this represents the PUBLISHED error.
#   SIGMA_LOGSFR_DEC  uncertainty on the per-galaxy logSFR, propagated through
#     the dust law inside the likelihood rather than absorbed into the flat
#     fraction, because the induced scatter scales with the sampled q. Sandles+24
#     quote a median 0.3 dex on their SFR.
DEC_FRAC_ERR = 0.20
SIGMA_LOGSFR_DEC = 0.3

# Gaussian prior on the attenuation-curve index. n_att IS a measurement of R_V:
# mapping the power law onto the Calzetti form, n_att = 1.08 gives R_V = 4.05,
# 1.43 gives 3.1 and 0.26 gives 16.4. AURORA measure R_V between 3.2 and 16.4 at
# cosmic noon, so a tight prior at the local value would impose a calibration
# where it is known to fail. Centred on Calzetti, width covering the measured
# range at about two sigma.
# --- the nebular attenuation curve -------------------------------------------
# The model attenuates a line as A_l = A_Ha (lambda_l / lambda_Ha)^-n_att. With
# only Halpha and Hbeta the ONLY quantity that enters is k(Hb)/k(Ha), so each
# published curve maps to a single index,
#
#     n_att = ln[k(Hb)/k(Ha)] / ln(lambda_Ha/lambda_Hb),   ratio = 1.35001
#
#   curve                        k(Ha)  k(Hb)  k(Hb)/k(Ha)  n_att  0.4(LAM^n-1)
#   Calzetti+00 starburst 4.05   3.326  4.598     1.3824    1.079     0.1530
#   Cardelli+89 Galactic  3.10   2.535  3.609     1.4237    1.177     0.1695
#   Gordon+03 SMC bar     2.74   2.171  3.268     1.5053    1.363     0.2021
#
# CARDELLI IS THE FIDUCIAL. Calzetti+00 is an attenuation law for the STELLAR
# CONTINUUM of local starbursts; these are nebular lines, and the Galactic curve
# is what is conventionally used for nebular reddening at high z -- with an
# empirical basis, since Reddy+20 (2009.10085) measured the nebular curve from
# stacked higher-order Balmer lines at z = 1.4-2.6 and found its rest-optical
# shape consistent with Galactic. Tsujita+25, our own decrement source, uses it.
# The choice is a 10 per cent systematic on any A_Ha inferred FROM A DECREMENT;
# A_HA_PRIOR is unaffected, being derived from A_V, for which k(Ha)/R_V is 0.821
# and 0.818 for the two curves.
NATT_CALZETTI = 1.079
NATT_CARDELLI = 1.177
NATT_SMC      = 1.363

# Gaussian prior applied inside BalmerDec when n_att is SAMPLED (Paper II, and
# the free-index variant). Centred on Cardelli. A width of 0.45 would span
# 0.28-2.08 at 2 sigma, far wider than any measured curve, and let the sampler
# reach n_att ~ 0.4, greyer than anything physical, dragging q_dust and sigma_A
# with it. At 0.25 the three curves above
# sit at -0.39, 0.0 and +0.74 sigma, which is the actual spread of the
# literature, with room for the steeper curves reported at z > 4 (2408.05273).
NATT_PRIOR = (NATT_CARDELLI, 0.25)   # (mean, sigma) on n_att
# Value n_att takes when Flags.fix_natt is on: the Cardelli+89 Galactic index,
# via the CENTRE of NATT_PRIOR rather than a second literal. Two consequences,
# both wanted. The Gaussian prior term vanishes exactly at the fixed point, so
# -lnL stays comparable with a run that samples n_att; and the fiducial curve is
# named in one place, so changing it cannot leave the prior behind.
NATT_FIXED = NATT_PRIOR[0]      # = NATT_CARDELLI = 1.177

# Optional external anchor on the Halpha attenuation (Flags.aha_prior). OFF in
# every Paper I run: with the old pivots, refitting without it moved A1_dust by
# 1.1 sigma and no other parameter by more than 0.1 sigma (paper draft, Sec. II D).
# Covelo-Paz+25 report a median A_Ha = 0.47 mag (SED fitting,
# validated against JADES DR3 decrements); the 0.30 mag width covers the assumed
# nebular-to-stellar reddening ratio (1 for Covelo-Paz, ~0.5 for Fu+25).
A_HA_PRIOR = (0.47, 0.30)          # (mean, sigma) in magnitudes
# Where the 0.47 was measured: their median detected galaxy, SFR = 10 Msun/yr in
# their Chabrier calibration, SFR = 10^-41.36 L_Ha (their Eq. 9), i.e.
# logSFR = 1 + 41.36 - KAPPA_HA_LOG = 1.26 on ours. Evaluated there, the prior
# acts on A1 + 0.26 q, not on A1_dust alone.
A_HA_PRIOR_Z = 5.0                 # = Z_PIV
A_HA_PRIOR_LOGSFR = 1.26

# A_Ha TIED to the UV dust correction, a test of the fitted dust law (paper
# App. C, Flags.aha_tie):
#     A_Ha = k(Ha) / k(1600) * A_UV(z, M_UV,obs) / (E_s/E_g),
# with A_UV the Overzier relation at the Bouwens+14 beta that undusts the UVLF.
# Each convention is a CONSISTENT pair (E_s/E_g, k(Ha)), never mixed:
#   'C00'  Calzetti+00: stellar continuum with the Calzetti curve, nebular lines
#          with the Galactic one -- k(Ha) = 2.535, the Cardelli row of the table
#          above, the curve behind NATT_FIXED -- and E_s = 0.44 E_g.
#   'eq'   equal reddening with the Calzetti curve for both, k(Ha) = 3.326: the
#          convention of Bouwens+16 and Llerena+25.
# k(1600 A) = 9.97 is the Calzetti+00 curve.
AHA_TIE = {'C00': (0.44, 2.535), 'eq': (1.0, 3.326)}
K_1600_CALZETTI = 9.97

# Floor on sigma_MUV(z), matching the likelihood modules' sigma_MUV_floor.
SIGMA_MUV_FLOOR = 0.05

# Doublet asymmetry: R3 is the 5007 line ALONE (so the unresolved-doublet factor
# applies downstream), R2 is ALREADY the lambda-3727 doublet sum in the
# calibration data (so it must NOT receive one). [OIII]4959/5007 = 1/2.98
# (Storey & Zeippen 2000). Written as the expression, not a rounded literal.
LOG_OIII_DOUBLET = math.log10(1. + 1. / 2.98)

# Rest wavelengths, Angstrom. ONE definition.
LAM = {'Ha': 6562.8, 'Hb': 4861.35, 'OIII': 5006.84, 'OIII5007': 5006.84,
       'OII': 3727.29}


def att_ratio(line: str, n_att: float) -> float:
    """r_ell = (lambda_ell / lambda_Halpha)^(-n_att), so that
    A_ell = A_Ha * att_ratio(line, n_att). Bluer lines give r > 1."""
    return (LAM[line] / LAM['Ha']) ** (-n_att)


# ============================================================================
# 3b. Prior-edge occupancy: two bands, answering different questions
# ============================================================================
#   EDGE_FRAC_REPORT  DIAGNOSTIC. mp_report counts weight within this fraction
#                     of the prior range at each end and flags 'WALL?' above
#                     half of it. A wide band catches a tail the likelihood has
#                     not closed even before it reaches the boundary.
#   EDGE_FRAC_QUOTE   QUOTING RULE. Above this fraction a parameter is reported
#                     as a one-sided 95 per cent limit rather than median +- 1
#                     sigma, because a posterior piled on a boundary is a bound.
EDGE_FRAC_REPORT = 0.05
EDGE_FRAC_QUOTE = 0.02


# sigma_MUV(z) model and its index. Defined above Flags, which uses
# SIGMA_ACC_INDEX as a field default.
#
#   sigma^2(z) = sigma_MUV^2 + sigma_acc^2 [g(z)/g(Z_PIV)]^(2 eta_sigma),
#   g(z) = (1 + z) H(z), the specific accretion rate of Eq. (2).
#
# eta_sigma is a CONSTANT, not sampled: it shapes a curve, and against 28 UV LF
# bins above z = 9 with a parameter already degenerate with dlog10eps*/dz it
# would return a flat posterior. What is assumed is index = 1 in the accretion
# rate; changing it changes the run tag.
SIGMA_ACC_INDEX = 1.0
SIGMA_Z_MODELS = ('acc', 'broken')


# ============================================================================
# 3c. Frozen conventions, recorded in every manifest
# ============================================================================
# A run's tag encodes its FLAGS. These are not flags -- they are conventions
# that change the model without changing any flag, so a chain carries no record
# of them unless the manifest does. A wrong value here would leave no trace
# in the chains themselves. run_guard compares this block the
# way it compares priors.
def frozen_conventions() -> dict:
    return dict(Z_PIV=Z_PIV, SFE_Z_PIV=SFE_Z_PIV,
                LOGSFR_PIV_HA=LOGSFR_PIV_HA,
                LOGSFR_PIV_RATIO=LOGSFR_PIV_RATIO,
                LOGSFR_PIV_DUST=LOGSFR_PIV_DUST,
                CASE_B_DECREMENT=CASE_B_DECREMENT,
                KAPPA_UV=KAPPA_UV, KAPPA_HA_LOG=KAPPA_HA_LOG,
                LIKELIHOOD_VERSION=LIKELIHOOD_VERSION,
                MAG_ZP=MAG_ZP, ALPHA_ACCRETION=ALPHA_ACCRETION,
                CHABRIER_TO_SALPETER=CHABRIER_TO_SALPETER,
                MIN_ERROR=MIN_ERROR, MIN_ERROR_LENSED=MIN_ERROR_LENSED,
                LOGL_MAX=LOGL_MAX, DEC_FRAC_ERR=DEC_FRAC_ERR,
                SIGMA_LOGSFR_DEC=SIGMA_LOGSFR_DEC,
                SIGMA_MUV_FLOOR=SIGMA_MUV_FLOOR,
                HST_ZLE8_CUT=HST_ZLE8_CUT,
                SIGMA_ACC_INDEX=SIGMA_ACC_INDEX, PHA_FIXED=PHA_FIXED,
                NATT_FIXED=NATT_FIXED,
                Z_RATIO_MAX=Z_RATIO_MAX,
                R3R2_SFRRANGE=list(R3R2_SFRRANGE),
                NATT_PRIOR=list(NATT_PRIOR), A_HA_PRIOR=list(A_HA_PRIOR),
                DKAPPA_PRIOR=None)          # filled below, after DKAPPA_PRIOR


# Conventions that enter ONLY the line sector (Halpha relation, dust, decrement,
# line ratios). A UV-only chain does not depend on them, so they are not compared
# when it is loaded or pinned: changing one of them never invalidates it.
LINE_ONLY_CONVENTIONS = ('LOGSFR_PIV_HA', 'LOGSFR_PIV_RATIO', 'LOGSFR_PIV_DUST',
                         'CASE_B_DECREMENT', 'KAPPA_HA_LOG',
                         'CHABRIER_TO_SALPETER', 'LOGL_MAX', 'DEC_FRAC_ERR',
                         'SIGMA_LOGSFR_DEC', 'PHA_FIXED', 'NATT_FIXED',
                         'Z_RATIO_MAX', 'R3R2_SFRRANGE', 'NATT_PRIOR',
                         'A_HA_PRIOR', 'DKAPPA_PRIOR')


def conventions_for(sector: str) -> dict:
    """The frozen conventions a run of this sector depends on: what a manifest
    records (sector 'joint', i.e. all of them) and what run_guard and a pinned
    backbone compare."""
    conv = frozen_conventions()
    conv['DKAPPA_PRIOR'] = list(DKAPPA_PRIOR)
    assert set(LINE_ONLY_CONVENTIONS) <= set(conv), set(LINE_ONLY_CONVENTIONS) - set(conv)
    if sector == 'uvlf':
        conv = {k: v for k, v in conv.items() if k not in LINE_ONLY_CONVENTIONS}
    return conv


# ============================================================================
# 4. Flags, tag grammar, experiment sets
# ============================================================================
@dataclass(frozen=True)
class Flags:
    """Complete description of a run configuration.

    lens_uvlf and lens_half are SEPARATE, and the reason is COVERAGE. The lensed
    HaLF data (MAGNIF at z ~ 4.5) reach log10 Mh ~ 10.8, the same halo masses the
    blank-field UV LF constrains, so keeping them adds information an independent
    observable can check. The lensed UVLF data reach log10 Mh ~ 9.3-9.7, more
    than a decade below anything the line data test. They are not redundant:
    including them moves alphastar by +0.86 sigma, dlog10eps*/dz by +0.82 and
    log10eps* by +0.65, coherently. Excluding them is a choice with a stated
    consequence.
    """
    sector: str = 'joint'      # 'uvlf' | 'halpha' | 'joint'
    lens_uvlf: bool = True
    lens_half: bool = True
    dsig: bool = False         # the sigma_MUV(z) growth parameter is free
    sigma_z_model: str = 'acc'     # 'acc' | 'broken'
    #   'acc'    sigma^2 = sigma_MUV^2 + sigma_acc^2 [g(z)/g(Z_PIV)]^(2 eta).
    #            No break, no new redshift scale, frozen above z_uvlf_max().
    #            THE FIDUCIAL.
    #   'broken' an alternative, sigma + dsig max(0, z - sigma_break), not
    #            used in the paper. A run
    #            under one is NOT comparable with a run under the other, which
    #            is why the tag records the model.
    sigma_acc_index: float = SIGMA_ACC_INDEX   # eta_sigma, 'acc' only
    mcz: bool = False          # dlog10Mc_dz free: an evolving UV LF knee
    sigma_break: float = 0.0   # 'broken' ONLY: z above which sigma evolves.
    #   0.0 gives the linear form, which acts at every redshift and is therefore
    #   constrained by the HST block (r = -0.97 with dlog10eps*/dz). 8.0 gives
    #   the one-sided form, where the high-z data set the slope by themselves.
    aha_prior: bool = False    # external anchor on A_Halpha (see A_HA_PRIOR).
    #   Off in every Paper I run; kept so that older manifests still load.
    dkappa_prior: bool = False   # Gaussian prior on dkappa (see DKAPPA_PRIOR)
    #   Off: the decrement already breaks the dkappa-A1 degeneracy.
    dustz: bool = False        # undust the z > 8 UVLF by extrapolating beta(z)
    #   The beta tabulation (Bouwens+14) ends at z = 8, so with dustz = False the
    #   data are undusted below z = 8 and not above it while the model predicts
    #   intrinsic M_UV throughout -- a discontinuity landing on the JWST-era
    #   bins. dustz = True sets beta(z>8) = beta(z=8).
    dust_cullen: bool = True   # z > 8 undusting with the JWST beta of Cullen+24
    #   ON by default: the Paper I baseline. Normalised to False without dustz
    #   (no correction above z = 8 at all) and without the JWST UV LF: an
    #   HST-alone run stands for what was known BEFORE JWST, beta included.
    #   At z >= 9, beta = beta_19(z) - 0.15 (M_UV + 19), Cullen+24
    #   (MNRAS 531, 997) Table 5: beta(M_UV = -19) = -2.19, -2.45, -2.64 in their
    #   7.5-10, 10-11 and 11-12 bins, placed at z = 9.0, 10.4 and 11.6 (the last
    #   two the bin medians of their Table 3; 9.0 is where the Cullen relation is
    #   taken to start), linear in z between and held outside. Linear in z
    #   between Bouwens+14 at z = 8 and Cullen at z = 9; the two agree there,
    #   beta(-19) = -2.19. NOT their Eq. (1): fitted at 9 <= z <= 12, it is
    #   steepest at its lower edge and gives beta = -1.93 at z = 9, half a
    #   magnitude MORE dust than Bouwens+14 at z = 8 and their own binned value.
    #   A function of z and M_UV only, so it applies to EVERY dataset at a given
    #   z, HST z = 9-10 included. Tag token 'dustC'.
    hst_cullen: bool = False   # HST-ONLY runs: keep the Cullen+24 beta above z = 8.
    #   A run without the JWST UV LF is normalised to the Bouwens+14 beta held at
    #   z = 8 (what was known before JWST). True keeps dust_cullen there instead,
    #   to test whether the HST-alone sigma(z) depends on the z > 8 undusting
    #   (paper App. B). Normalised False wherever it cannot act (JWST UV LF in, or
    #   no Cullen beta at all). No token of its own: it acts through 'dustC'.
    aha_tie: str = ''          # '' fits A_Ha; 'C00' or 'eq' TIES it to A_UV
    #   (see AHA_TIE). A test of the fitted dust law (paper App. C): A1_dust,
    #   q_dust and r_dust leave the vector, the A1 anchor goes with them, and
    #   sigma_A stays as the scatter about the tied law. Tag token 'tie<conv>'.
    rdust: bool = True         # r_dust: redshift trend of A_Ha
    b1: bool = True            # beta1: redshift trend of the intrinsic decrement
    jwst_uvlf: bool = True     # include the JWST-era UVLF
    hst_uvlf: bool = True      # include the HST-era compilation
    hst_zle8: bool = False     # cut the HST compilation at z < HST_ZLE8_CUT even
    #   with no JWST block. `hstonly` is NOT a z <= 8 test: 10 of the 61 HST rows
    #   sit at z = 9-10 and carry high-z leverage of their own. Under the
    #   accretion form sigma_acc acts at every redshift, so whether its rise is
    #   measured in the low-z data or imposed by whatever sits above z = 9 is a
    #   question only a genuine z <= 8 fit answers.
    gallumi: bool = False      # run the original GALLUMI UVLF_HST_ST_model1
    decrement: bool = True     # halpha sector: include the Balmer decrement
    dec_tsujita: bool = True   # decrement: append Tsujita+25 to Sandles+24
    #   Sandles alone is a LOW-MASS sample and only a tenth of it sits above the
    #   dust switch-on, so A1_dust and q_dust rest on a handful of galaxies.
    #   Tsujita+25 (arXiv:2510.18248, Table 2) adds 17 usable rows in COSMOS,
    #   disjoint from JADES in sky and parent sample.
    #   ON in the baseline. The sample is ALPINE/CRISTAL main-sequence galaxies,
    #   biased to the massive end by the need for high-S/N spectra (Tsujita+25
    #   Sec. 2.1; not [CII]-selected). It DOMINATES q and sigma_A: without
    #   it q goes 0.70 -> 1.23 with a 2.5x larger error (paper App. C), so the paper
    #   states that the dust slope rests on these 17 rows.
    tsu_nonpara: bool = False  # decrement: Tsujita rows with their NON-PARAMETRIC SFRs
    #   The baseline uses their parametric (delayed-tau) SFR_100. Their resolved test (Fig. 4b) compares SFR_10, not SFR_100, and finds no offset for either SFH (+0.09 / -0.11 dex); the choice moves no parameter by more than 0.2 sigma (P4.5).
    #   True swaps in the continuity-prior column, to measure the SFH systematic
    #   on q and sigma_A (paper App. C). Tag token 'tsuNP' in place of 'tsu'.
    fix_natt: bool = False     # hold n_att at NATT_FIXED instead of sampling it
    #   The attenuation-curve index is NOT identifiable from a single Balmer
    #   ratio: it enters the decrement only through 0.4 (LAM^n - 1) A_Ha. Left
    #   free it opens a valley with q_dust and sigma_A whose volume drags every
    #   marginal away from the likelihood peak. Fixed for Paper I, where only
    #   Halpha and Hbeta are used; Paper II reaches [OII]3727 -- a factor 1.76
    #   in wavelength from Halpha against 1.35 for Hbeta -- and must sample it.
    #
    #   THE TAG TOKEN IS 'nattfix' AND CARRIES NO VALUE, deliberately: every run
    #   from here uses NATT_FIXED = NATT_CARDELLI. The one exception is the first
    #   exploratory fit at the Calzetti value. NATT_FIXED is in
    #   frozen_conventions(), so run_guard REFUSES to load a chain fitted at a
    #   different value -- dump that run before changing the constant, because
    #   afterwards it cannot be reloaded.
    fix_pHa: bool = False      # hold p_Ha at PHA_FIXED instead of sampling it
    #   The HaLF constrains p_eff = p_Ha - 0.4 q, and the decrement constrains q
    #   on its own, so p_Ha IS identifiable -- but only as well as q is, and q
    #   rests on the few decrement galaxies above the dust switch-on. Fixing it
    #   at Kennicutt's linear calibration asks what the Halpha LF costs without
    #   a superlinear intrinsic relation. Declared but held at sigma = 0, since
    #   the likelihood reads it either way.
    half_logl_max: float = LOGL_MAX   # Halpha LF: drop bins with log L above this
    #   LOGL_MAX is the cut notebook 01 applies when it writes HaLF.txt. A LOWER
    #   value drops more bright bins at load time in HaLF_JWST_Z21: the AGN-
    #   robustness variant (paper Sec. IV B) uses 42.5, asking whether p_Ha > 1 rests on the
    #   brightest bins. It cannot RAISE the cut: rows above LOGL_MAX are not in the
    #   file. A flag, not a change of LOGL_MAX, so the variant gets its own tag
    #   (token 'Lmax<value>') instead of colliding with the baseline's.
    fix_backbone: bool = True  # halpha sector: hold SFR(Mh,z) at the UVLF posterior
    backbone_from: str = 'uvlf'  # tag supplying those fixed values

    def __post_init__(self):
        assert self.sector in ('uvlf', 'halpha', 'joint'), self.sector
        assert self.aha_tie in ('',) + tuple(AHA_TIE), self.aha_tie
        assert self.half_logl_max <= LOGL_MAX, (
            f'half_logl_max = {self.half_logl_max} > LOGL_MAX = {LOGL_MAX}: the rows '
            'above LOGL_MAX are not in HaLF.txt, so the cut cannot be raised here')
        # Normalise flags that cannot affect this sector, so two configurations
        # differing only in an irrelevant flag produce one run and one tag.
        # run_guard compares the whole Flags object against the manifest, so
        # without this it would refuse to load the chain it was asked for.
        force = {}
        if self.sector == 'uvlf':               # no Halpha data in this run
            force.update(aha_prior=False, dkappa_prior=False,
                         lens_half=True, rdust=True, b1=True, decrement=True,
                         dec_tsujita=False, fix_pHa=False, fix_natt=False,
                         fix_backbone=True, backbone_from='uvlf',
                         half_logl_max=LOGL_MAX, aha_tie='')
        if not self.decrement:
            force['dec_tsujita'] = False
        if not (self.decrement and self.dec_tsujita) or self.sector == 'uvlf':
            force['tsu_nonpara'] = False   # no Tsujita rows, nothing to swap
        if self.jwst_uvlf:
            force['hst_zle8'] = False   # the zle8 module is used regardless

        # GALLUMI is a DIFFERENT MODEL, not an option on this one: it replaces
        # the backbone wholesale, so it is defined only against the HST UV LF it
        # was fitted to. ASSERTED rather than normalised, because these change
        # the run and forcing them silently would hide a configuration mistake.
        if self.gallumi:
            assert self.sector == 'uvlf', \
                f'gallumi needs sector=uvlf, not {self.sector!r}'
            assert self.hst_uvlf and not self.jwst_uvlf, (
                'gallumi is the HST-only module: hst_uvlf=True, jwst_uvlf=False '
                f'(got {self.hst_uvlf}, {self.jwst_uvlf})')
            assert not self.hst_zle8, (
                'gallumi with hst_zle8 selects UVLF_HST_zle8_ST_Z21 and would '
                'run the Z21 model with the GALLUMI parameter vector')
            assert not (self.dsig or self.mcz), (
                'the GALLUMI parametrisation has no sigma(z) or Mc(z) '
                'parameter: use_nuisance would name one varying() does not '
                'declare, and install() refuses that')
            force['dustz'] = False   # install() does not write use_dustz here
            force['dust_cullen'] = False

        if not self.jwst_uvlf:
            # The lensed UV LF rows live ONLY in the JWST-era file, so without it
            # lens_uvlf selects nothing. Normalised to FALSE, not True, so the
            # token is always present and every tag follows one grammar.
            force['lens_uvlf'] = False
            # HST alone = what was known before JWST: the Bouwens+14 beta held
            # at z = 8, not the JWST slopes -- unless hst_cullen asks for them
            if not self.hst_cullen:
                force['dust_cullen'] = False
        if self.sector == 'halpha':               # no UVLF data in this run
            force.update(lens_uvlf=True, jwst_uvlf=True, hst_uvlf=True,
                         sigma_break=0.0)
            # dustz is INHERITED, not forced. It cannot affect this sector's
            # likelihood -- there is no UVLF module -- but figures.uvlf_data
            # uses it to prepare the UV comparison rows, and preparing them
            # under a different dust treatment from the run that produced the
            # pinned backbone is simply wrong. The tag is unaffected: the dustz
            # token is emitted only for the uvlf and joint sectors.
            # Read off the source's TAG, the same pure-string trick growth_token
            # uses: no file IO, no dependence on definition order, and it cannot
            # go stale because the tag IS the run's identity.
            force['dustz'] = 'dustz' in self.backbone_from.split('_')
            force['dust_cullen'] = 'dustC' in self.backbone_from.split('_')
            if self.fix_backbone:
                force.update(dsig=False, mcz=False)
        if self.sector == 'joint':
            force.update(fix_backbone=True, backbone_from='uvlf')
        if self.aha_tie and self.sector != 'uvlf':
            # the tied law has no A1_dust and no r_dust: the A1 anchor and the
            # r_dust switch cannot affect the run
            force.update(aha_prior=False, rdust=True)
        for k, v in force.items():
            if getattr(self, k) != v:
                object.__setattr__(self, k, v)    # frozen dataclass
        # The sigma(z) fields describe a parameter that may not be sampled, and
        # must then not reach the tag or run_guard. Normalised AFTER the sector
        # blocks, against the EFFECTIVE dsig.
        if not self.dsig:
            for k, v in (('sigma_break', 0.0),
                         ('sigma_acc_index', SIGMA_ACC_INDEX),
                         ('sigma_z_model', 'acc')):
                if getattr(self, k) != v:
                    object.__setattr__(self, k, v)
        # dust_cullen replaces beta ABOVE z = 8, where dustz = False applies no
        # correction at all: normalised against the EFFECTIVE dustz (a pinned
        # Halpha run inherits both from its source's tag, above)
        if not self.dustz and self.dust_cullen:
            object.__setattr__(self, 'dust_cullen', False)
        # hst_cullen acts only on an HST-only run that keeps the Cullen beta:
        # elsewhere it is normalised away, so it never splits one run in two
        if self.hst_cullen and (self.jwst_uvlf or not self.dust_cullen):
            object.__setattr__(self, 'hst_cullen', False)


def growth_token(f: Flags) -> list:
    """The tag token naming the sigma(z) growth parameter, or [].

    A run that PINS the backbone inherits the growth parameter from its source,
    so the token is read off the source's TAG -- a pure string operation, which
    keeps make_tag a pure function of Flags. A run that samples it names its own
    model, because the parameter means a different thing under each form.
    """
    if f.sector == 'halpha' and f.fix_backbone:
        return [p for p in f.backbone_from.split('_') if p.startswith('dsig')]
    if not f.dsig:
        return []
    if f.sigma_z_model == 'acc':
        return ['dsigacc' + ('' if f.sigma_acc_index == 1.0
                             else f'{f.sigma_acc_index:g}')]
    if f.sigma_break > 0:
        return [f'dsigB{f.sigma_break:g}']
    return ['dsig']


def make_tag(f: Flags) -> str:
    """Deterministic and complete: two runs share a tag only if they share every
    flag. Defaults are suppressed; anything non-default appears explicitly."""
    parts = [f.sector]
    if f.sector == 'halpha':
        parts += growth_token(f)          # which backbone it is pinned to
        # ... and the UV dust correction of that backbone, inherited from the
        # source's tag: without it, Halpha runs pinned to the Cullen+24 and to
        # the Bouwens+14 backbone would share a tag
        parts += ['dustC'] if f.dust_cullen else []
    if f.sector in ('uvlf', 'joint'):
        parts += ['hstonly'] if not f.jwst_uvlf else []
        parts += ['zle8'] if f.hst_zle8 else []
        parts += ['gallumiMOD'] if f.gallumi else []
        parts += ['nohst'] if not f.hst_uvlf else []
        parts += [] if f.lens_uvlf else ['nolensUV']
        parts += growth_token(f)
        parts += ['mcz'] if f.mcz else []
        parts += ['dustz'] if f.dustz else []
        parts += ['dustC'] if f.dust_cullen else []
    if f.sector in ('halpha', 'joint'):
        parts += ['aha'] if f.aha_prior else []
        parts += [f'tie{f.aha_tie}'] if f.aha_tie else []
        parts += ['dkprior'] if f.dkappa_prior else []
        parts += [] if f.lens_half else ['nolensHa']
        parts += [] if f.rdust else ['nordust']
        parts += [] if f.b1 else ['nob1']
        parts += [('tsuNP' if f.tsu_nonpara else 'tsu')] if f.dec_tsujita else []
        parts += ['pHa1'] if f.fix_pHa else []
        parts += ['nattfix'] if f.fix_natt else []
        parts += [f'Lmax{f.half_logl_max:g}'] if f.half_logl_max != LOGL_MAX else []
        if f.sector == 'halpha' and not f.decrement:
            parts += ['nodec']
        if f.sector == 'halpha' and not f.fix_backbone:
            parts += ['freebb']
    return '_'.join(parts)


# dataset ids inside the likelihood modules
#   UVLF_JWST : 1 = Donnan+24 blank field, 2 = Bouwens+22 HFF (lensed),
#               3 = GLIMPSE (lensed)
#   HaLF      : 1 = Covelo-Paz+25 blank field, 2 = MAGNIF (lensed)
def dataset_ids(f: Flags) -> dict:
    return {'UVLF_JWST_ST_Z21': [1, 2, 3] if f.lens_uvlf else [1],
            'HaLF_JWST_Z21': [1, 2] if f.lens_half else [1]}


# Which dataset ids are lensed and therefore receive MIN_ERROR_LENSED. Defined
# here rather than only in the .data files: the ids and the floors are one
# convention.
LENSED_IDS = {'UVLF_JWST_ST_Z21': [2, 3],     # 2 = Bouwens+22 HFF, 3 = GLIMPSE
              'HaLF_JWST_Z21': [2]}           # 2 = MAGNIF (Fu+25)


def experiments(f: Flags) -> list:
    exp = []
    if f.sector in ('uvlf', 'joint'):
        if f.hst_uvlf:
            # the zle8 module cuts at HST_ZLE8_CUT so the two blocks do not
            # overlap; with no JWST block the full-z module is used instead,
            # unless hst_zle8 asks for the cut explicitly
            exp += (['UVLF_HST_ST_model1'] if f.gallumi
                    else ['UVLF_HST_zle8_ST_Z21'] if (f.jwst_uvlf or f.hst_zle8)
                    else ['UVLF_HST_ST_Z21'])
        if f.jwst_uvlf:
            exp += ['UVLF_JWST_ST_Z21']
        assert exp, 'no UVLF data selected: set hst_uvlf or jwst_uvlf'
    if f.sector in ('halpha', 'joint'):
        exp += ['HaLF_JWST_Z21']
        if f.decrement:
            exp += ['BalmerDec_JWST_Z21']
    return exp


# Sampled parameters: (start, min, max, proposal_sigma, scale).
# Switchable parameters are REMOVED from the vector when disabled, not fixed at
# zero, so no prior volume is spent on them and the proposal covariance is
# dimensioned correctly.
#
# betastar spans [-3, 0], matching Munoz et al., who also cannot constrain it.
# The data bound it from above and fill the box below, so it is quoted as a
# one-sided limit, never as an interval.
BACKBONE_PARS = {
    'alphastar':       (0.53, 0.0, 3.0, 0.1, 1),
    'betastar':        (-0.5, -3.0, 0.0, 0.2, 1),
    'log10_epsstar':   (-1.0, -4.0, 1.0, 0.1, 1),
    'dlog10epsstardz': (-0.05, -0.5, 0.5, 0.02, 1),
    'log10_Mc':        (12.0, 7.0, 15.0, 0.2, 1),
    'sigma_MUV':       (0.75, 0.001, 3.0, 0.1, 1),
}

# The original GALLUMI UVLF_HST_ST_model1 vector. alphastar and betastar carry
# the OPPOSITE sign convention and a different box from BACKBONE_PARS, which is
# why the .param file must not also emit the Z21 block.
GALLUMI_PARS = {
    'alphastar':          (-6.499906e-01, -3.0,  0.0, 0.2, 1),
    'betastar':           ( 5.830253e-01,  0.0,  3.0, 0.1, 1),
    'epsilonstar_slope':  (-1.250277e+00, -3.0,  3.0, 0.1, 1),
    'epsilonstar_icept':  (-2.065852e+00, -3.0,  3.0, 0.1, 1),
    'Mc_slope':           ( 1.241402e+00, -3.0,  3.0, 0.1, 1),
    'Mc_icept':           ( 1.191313e+01,  7.0, 15.0, 0.5, 1),
    'sigma_MUV':          ( 1.149963e-02, 0.001, 3.0, 0.1, 1),
}

# Mc(z) = Mc * 10^(dlog10Mc_dz (z - SFE_Z_PIV)), switchable. zeus21 holds Mc
# constant; a constant knee cannot follow the observed UV LF, since Donnan+24's
# own DPL fits need M* to brighten by 1.12 mag from z = 9 to 12.5 while phi*
# falls 24x. On the SAME pivot as the SFE evolution, so the two z-trends are
# directly comparable. Range: 0.15 dex per unit z moves the knee by 0.67 dex
# over z = 8-12.5, roughly what Donnan's fits imply.
MCZ_PAR = {'dlog10Mc_dz': (0.0, -0.4, 0.4, 0.03, 1)}

# ---------------------------------------------------------------------------
# sigma_MUV(z): the accretion-rate form (the paper's) and a broken-linear alternative
# ---------------------------------------------------------------------------
# The accretion rate g(z) = (1+z)H(z) is already in the backbone through
# Eq. (2), so the form asserts that the excess dispersion tracks the rate at
# which halos grow and introduces no new redshift scale. Over 4 < z < 20,
# g(z)/g(Z_PIV) equals [(1+z)/(1+Z_PIV)]^2.5 to 0.4 per cent, so the physical
# content is the INDEX, not the Hubble rate.
#
# sigma_acc is the EXCESS dispersion at Z_PIV, added in quadrature, so
# sigma(Z_PIV)^2 = sigma_MUV^2 + sigma_acc^2 exactly. Under this model
# sigma_MUV is the FLOOR, not "the scatter below z = 8" as under the broken
# form -- the same name, a different meaning, so a chain must be read with its
# own manifest's model.
#
# Upper edge 3.0 mag: sigma(Z_PIV) would then be 3.1 mag, a 1.24 dex spread in
# SFR at fixed halo mass, past the point where a log-normal describes a
# population rather than a tail. Lower edge 0: sigma_acc enters SQUARED, so
# negative values are meaningless, and 0 recovers constant scatter exactly --
# the null is nested and testable.
SIGACC_PAR = {'sigma_acc': (0.30, 0.0, 3.0, 0.05, 1)}

# The growth parameter of the broken-linear alternative.
DSIG_PAR = {'dsigma_MUV_dz': (0.0, -0.3, 0.6, 0.05, 1)}


def sigma_z_par(f) -> dict:
    """The sampled parameter for this configuration's sigma(z) model. ONE place
    mapping model -> parameter, so varying(), use_nuisance() and source_pars()
    cannot disagree about which name the .param file declares."""
    assert f.sigma_z_model in SIGMA_Z_MODELS, f.sigma_z_model
    return dict(SIGACC_PAR) if f.sigma_z_model == 'acc' else dict(DSIG_PAR)


def sigma_z_name(model: str) -> str:
    assert model in SIGMA_Z_MODELS, model
    return 'sigma_acc' if model == 'acc' else 'dsigma_MUV_dz'


# Radiation density of the fiducial CLASS run. The accretion ratio uses the SAME
# E(z) as Eq. (2), radiation included; h cancels in the ratio, the Omegas do not.
# Transcribed, not yet asserted against CLASS -- test_conventions runs without
# classy by design, so the check belongs in assert_cosmology().
OMEGA_R_FID = 9.1e-5
ACC_OMEGAS = (COSMO_DERIVED['Omega_m'], OMEGA_R_FID,
              1. - COSMO_DERIVED['Omega_m'] - OMEGA_R_FID)


def z_dust_max():
    """Last z_eff of the Halpha luminosity function. r_dust is frozen above it."""
    return data_fact('z_half_max')


def z_dec_max():
    """Last redshift of the Balmer-decrement sample. beta1 is frozen above it."""
    return data_fact('z_dec_max')


def z_uvlf_max():
    """Last z_eff of the UV LF. sigma_MUV(z) is frozen above it -- the fifth
    held-at-edge dependence, and the only one whose extrapolation diverges
    rather than merely being uncertain."""
    return data_fact('z_uvlf_max')


HA_PARS = {
    'dkappa': (0.015, -1.5, 1.5, 0.1, 1),
    'p_Ha':   (1.15, 0.3, 2.0, 0.15, 1),
    'f_Ha':   (1.0, 0.0, 5.0, 0.2, 1),
    # DUST: linear in logSFR, pivoted where dust acts.
    #   A_Ha = max(0, A1_dust + q_dust (logSFR - 1) + r_dust (z - 5))
    # A1_dust > 0 and q_dust > 0 make the fully-flat region EMPTY: reaching it
    # would need A1 < -0.9 q.
    #   A1_dust  attenuation at logSFR = 1 (Covelo-Paz+25: 0.47 mag at 1.26)
    #   q_dust   mag per dex: 0.56 at z = 5 for A_UV (Overzier), ~0.7 (Garn & Best 2010)
    #   r_dust   mag per unit z
    'A1_dust': (0.45, 0.0, 5.0, 0.12, 1),
    # q_dust ceiling at 5.0: a ceiling at 3.0 binds on the posterior. The turnover
    # condition 0.4 q > p_Ha is reachable for any p_Ha < 2, so the box never
    # excludes the turnover -- it is REPORTED as a finding rather than forbidden
    # by a prior.
    'q_dust':  (0.75, 0.0, 5.0, 0.15, 1),
    # r_dust range: +-1 mag per unit z is far beyond anything the z = 4.5-6.3
    # HaLF data support, and negative values stay reachable.
    'r_dust':  (0.0, -1.0, 1.0, 0.05, 1),
    'sigma_A': (0.4, 0.0, 2.0, 0.15, 1),
}
DEC_PARS = {
    'beta1': (0.0, -0.2, 0.2, 0.05, 1),
    # start at the fiducial curve; the box is generous.
    # 0.60 implies k(Hb)/k(Ha) = 1.20, greyer than any measured curve; 2.00
    # implies 1.82, steeper than SMC. The Gaussian prior above does the work.
    'n_att': (NATT_CARDELLI, 0.60, 2.00, 0.12, 1),
}
# Gaussian prior on the Halpha calibration offset, imposed inside the HaLF
# likelihood and switched by Flags.dkappa_prior. Off by default: against a
# dkappa posterior of width ~0.15 an N(0, 0.3) is BINDING, so applying it
# unconditionally conditioned every xi_ion statement on an unmentioned prior.
DKAPPA_PRIOR = (0.0, 0.3)          # (mean, sigma) on dkappa, in dex


# Nuisance parameters each likelihood module declares it needs. MontePython
# errors if use_nuisance names a parameter the .param file does not declare, so
# this must stay consistent with varying(); launch.write_switches() checks the
# subset relation.
LIK_NUISANCE = {
    'UVLF_HST_ST_Z21':      ['alphastar', 'betastar', 'log10_epsstar',
                             'dlog10epsstardz', 'log10_Mc', 'sigma_MUV'],
    'UVLF_HST_ST_model1':   ['alphastar', 'betastar', 'epsilonstar_slope',
                             'epsilonstar_icept', 'Mc_slope', 'Mc_icept',
                             'sigma_MUV'],
    'UVLF_HST_zle8_ST_Z21': ['alphastar', 'betastar', 'log10_epsstar',
                             'dlog10epsstardz', 'log10_Mc', 'sigma_MUV'],
    'UVLF_JWST_ST_Z21':     ['alphastar', 'betastar', 'log10_epsstar',
                             'dlog10epsstardz', 'log10_Mc', 'sigma_MUV'],
    'HaLF_JWST_Z21':        ['alphastar', 'betastar', 'log10_epsstar',
                             'dlog10epsstardz', 'log10_Mc', 'sigma_MUV',
                             'dkappa', 'p_Ha', 'f_Ha', 'A1_dust', 'q_dust',
                             'sigma_A'],
    'BalmerDec_JWST_Z21':   ['A1_dust', 'q_dust', 'sigma_A', 'n_att'],
}


# The parameters of the fitted A_Ha law, absent when it is tied to A_UV.
TIED_DUST_PARS = ('A1_dust', 'q_dust', 'r_dust')


def use_nuisance(f: Flags, name: str) -> list:
    """use_nuisance for one module under one configuration: switchable
    parameters appear only when their flag is on."""
    nu = list(LIK_NUISANCE[name])
    # A run that PINS a growth parameter must name THAT one, not whichever this
    # run's sigma_z_model would declare -- on a pinned halpha run the field is
    # the class default and says nothing about the source.
    _fx = fixed(f)
    _pin = [sigma_z_name(m) for m in SIGMA_Z_MODELS if sigma_z_name(m) in _fx]
    assert len(_pin) <= 1, f'two growth parameters pinned at once: {_pin}'
    _sg = _pin[0] if _pin else (sigma_z_name(f.sigma_z_model) if f.dsig else None)
    if _sg and (name.startswith('UVLF') or name == 'HaLF_JWST_Z21'):
        nu.append(_sg)
    if (f.mcz or 'dlog10Mc_dz' in fixed(f)) and (
            name.startswith('UVLF') or name == 'HaLF_JWST_Z21'):
        nu.append('dlog10Mc_dz')
    if f.rdust and name in ('HaLF_JWST_Z21', 'BalmerDec_JWST_Z21'):
        nu.append('r_dust')
    if f.b1 and name == 'BalmerDec_JWST_Z21':
        nu.append('beta1')
    if f.aha_tie:                       # the tied law has no A1, q, r
        nu = [p for p in nu if p not in TIED_DUST_PARS]
    return sorted(set(nu))


def backbone_is_fixed(f: Flags) -> bool:
    """The Halpha sector answers what the line data say GIVEN the star-formation
    history the UVLF determines. The two agree to <0.2 sigma when fitted
    separately, so refitting the backbone from Halpha data would re-derive it
    from weaker information. The parameters are still DECLARED -- the likelihood
    reads them -- but held at proposal sigma = 0."""
    return f.sector == 'halpha' and f.fix_backbone


def varying(f: Flags) -> dict:
    """The sampled parameter dict: the SINGLE source used to write the .param
    file AND to build the proposal covmat."""
    if f.gallumi:
        return dict(GALLUMI_PARS)
    p = {} if backbone_is_fixed(f) else dict(BACKBONE_PARS)
    if not backbone_is_fixed(f):
        if f.dsig:
            p.update(sigma_z_par(f))
        if f.mcz:
            p.update(MCZ_PAR)
    if f.sector in ('halpha', 'joint'):
        p.update({k: v for k, v in HA_PARS.items()
                  if not (k == 'r_dust' and not f.rdust)
                  and not (k == 'p_Ha' and f.fix_pHa)
                  and not (k in TIED_DUST_PARS and f.aha_tie)})
        if f.decrement or f.sector == 'joint':
            p.update({k: v for k, v in DEC_PARS.items()
                      if not (k == 'beta1' and not f.b1)
                      and not (k == 'n_att' and f.fix_natt)})
    return p


def source_flag(tag: str, name: str, default=0.0):
    """A flag value from the run named by backbone_from, read from its manifest.

    A pinned growth parameter is meaningless without the FORM it was fitted
    under: applying a pinned sigma_acc through the broken formula is a different
    model. A manifest without a sigma_z_model key predates the 'acc' form, so
    callers pass 'broken' as the default.
    """
    resolved = resolve_tag(tag)
    mf = f'{CHAIN_DIR}/{resolved}/manifest.json'
    if os.path.exists(mf):
        return json.load(open(mf)).get('flags', {}).get(name, default)
    return default


def source_has_par(tag: str, name: str) -> bool:
    """Did the run named by backbone_from sample this parameter?"""
    resolved = resolve_tag(tag)
    mf = f'{CHAIN_DIR}/{resolved}/manifest.json'
    if os.path.exists(mf):
        return name in json.load(open(mf)).get('varying', [])
    pf = f'{ANALYSIS_DIR}/{resolved}.param'
    if os.path.exists(pf):
        return f"data.parameters['{name}']" in open(pf).read()
    return False


def fixed(f: Flags) -> dict:
    """Parameters DECLARED in the .param file but held at sigma = 0: not
    sampled, yet read by the likelihood, so use_nuisance must name them and
    launch.write_inputs must give them a value.

    A growth parameter or dlog10Mc_dz sampled by the SOURCE run is pinned too;
    otherwise sigma_MUV would freeze at the source's pivot value and its fitted
    evolution be thrown away, which is a different model from the one inherited.
    """
    if not backbone_is_fixed(f):
        return {}
    pars = dict(BACKBONE_PARS)
    for _m in SIGMA_Z_MODELS:
        if source_has_par(f.backbone_from, sigma_z_name(_m)):
            pars.update(SIGACC_PAR if _m == 'acc' else DSIG_PAR)
    if source_has_par(f.backbone_from, 'dlog10Mc_dz'):
        pars.update(MCZ_PAR)
    return pars


def pinned_literals(f: Flags) -> dict:
    """Parameters declared at sigma = 0 with a LITERAL value.

    Distinct from fixed(), which pins the backbone at a SOURCE CHAIN's medians.
    Here the value is a convention, so it comes from config and no chain has to
    exist for the run to be launchable.
    """
    out = {}
    if f.fix_pHa:
        out['p_Ha'] = PHA_FIXED
    if f.fix_natt:
        out['n_att'] = NATT_FIXED
    return out


def declared(f: Flags) -> dict:
    """Everything the .param file declares: sampled, pinned at a source chain,
    and pinned at a literal.

    Values are PRIOR TUPLES throughout, including for the literals -- the .param
    needs a full (start, lo, hi, sigma, scale) row for every parameter, and
    _pin_fixed then rewrites the ones that are held. pinned_literals() returns
    the VALUE, which is a different thing and is what does the pinning.
    """
    _tables = {**BACKBONE_PARS, **HA_PARS, **DEC_PARS}
    lit = {k: _tables[k] for k in pinned_literals(f)}
    return {**fixed(f), **lit, **varying(f)}


# ============================================================================
# 4b. The baselines, defined once
# ============================================================================
BASELINE_UVLF = Flags(sector='uvlf', hst_uvlf=True, jwst_uvlf=True,
                      lens_uvlf=False, mcz=False, dsig=True,
                      sigma_z_model='acc', dustz=True)
# fix_natt=True is DECLARED on the Paper I baselines rather than made the
# dataclass default. A default would silently fix the index for any Flags built
# for Paper II, where [OII]3727 makes it identifiable and it must be sampled.
# dec_tsujita is already True by default, so it needs no mention here.
BASELINE_HALPHA = Flags(sector='halpha', lens_half=True, decrement=True,
                        rdust=True, b1=True, fix_backbone=True,
                        fix_natt=True,
                        backbone_from=make_tag(BASELINE_UVLF))
BASELINE_JOINT = Flags(sector='joint', hst_uvlf=True, jwst_uvlf=True,
                       lens_uvlf=False, lens_half=True, mcz=False, dsig=True,
                       sigma_z_model='acc', dustz=True, decrement=True,
                       rdust=True, b1=True, dkappa_prior=False,
                       fix_natt=True)

# The runs of Paper I (Table in App.), each ONE change from its baseline.
PAPER_RUNS = {
    'uvlf':        BASELINE_UVLF,
    'uvlf_hst':    replace(BASELINE_UVLF, jwst_uvlf=False),
    # App. B: the z > 8 undusting swapped in each UV run
    'uvlf_noC':    replace(BASELINE_UVLF, dust_cullen=False),       # Bouwens+14 beta held at z = 8
    'uvlf_hst_C':  replace(BASELINE_UVLF, jwst_uvlf=False, hst_cullen=True),   # HST alone, Cullen beta
    'halpha':      BASELINE_HALPHA,
    'halpha_natt': replace(BASELINE_HALPHA, fix_natt=False),
    'halpha_C00':  replace(BASELINE_HALPHA, aha_tie='C00'),
    'halpha_eq':   replace(BASELINE_HALPHA, aha_tie='eq'),
    'halpha_tsuNP': replace(BASELINE_HALPHA, tsu_nonpara=True),
    'halpha_L425': replace(BASELINE_HALPHA, half_logl_max=42.5),
    'joint':       BASELINE_JOINT,
    'joint_pHa1':  replace(BASELINE_JOINT, fix_pHa=True),
    'joint_lensUV': replace(BASELINE_JOINT, lens_uvlf=True),
}


# ============================================================================
# 5. Draws-file header grammar (one format for every decoupled sector)
# ============================================================================
def draws_header(names, **pivots) -> str:
    return ' '.join(f'{k}={v}' for k, v in pivots.items()) + ' ' + ' '.join(names)


def read_draws(path, **expect):
    """Load a draws file and ASSERT its pivots match what the caller expects."""
    import numpy as np
    hdr = open(path).readline().lstrip('# ').split()
    kv = dict(t.split('=') for t in hdr if '=' in t)
    for k, v in expect.items():
        assert k in kv, f'{path}: header has no {k} (stale file?)'
        assert abs(float(kv[k]) - v) < 1e-9, \
            f'{path}: {k}={kv[k]} but config expects {v} -- refit that sector'
    names = [t for t in hdr if '=' not in t]
    return np.loadtxt(path), names


# ============================================================================
# 6. Provenance and run guards
# ============================================================================
def module_hash(*paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(open(p, 'rb').read())
    return h.hexdigest()[:12]


def git_commit() -> str:
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       cwd=BASE, stderr=subprocess.DEVNULL
                                       ).decode().strip()
    except Exception:
        return 'nogit'


def write_manifest(tag: str, f: Flags, **extra):
    """Written at launch, so a chain's configuration never has to be
    reverse-engineered from log.param."""
    conv = conventions_for('joint')
    d = dict(tag=tag, flags=asdict(f), experiments=experiments(f),
             dataset_ids=dataset_ids(f), varying=list(varying(f)),
             # Full prior RANGES, not just names: two runs can share every flag
             # while differing in a prior box, and would otherwise be
             # indistinguishable on disk.
             priors={k: list(v) for k, v in varying(f).items()},
             fixed={k: list(v) for k, v in fixed(f).items()},
             pinned_literals=pinned_literals(f),
             conventions=conv,
             cosmo=COSMO, git=git_commit(), **extra)
    os.makedirs(f'{CHAIN_DIR}/{tag}', exist_ok=True)
    with open(f'{CHAIN_DIR}/{tag}/manifest.json', 'w') as fh:
        json.dump(d, fh, indent=1)
    return d


def run_guard(tag: str, f: Flags, force: bool = False,
              launch_if_absent: bool = True) -> str:
    """Return 'load' or 'launch'. NEVER launches unless force=True.

    A folder existing is not enough: it may be empty, hold a half-dead run, or
    hold chains written under a reused tag with different flags, priors or
    frozen conventions. Each is checked against the request and a mismatch
    raises rather than being silently analysed.
    """
    run_dir = f'{CHAIN_DIR}/{tag}'
    chains = sorted(glob.glob(f'{run_dir}/*__*.txt'))
    nonempty = [c for c in chains if os.path.getsize(c) > 0]
    if nonempty and not force:
        mf = f'{run_dir}/manifest.json'
        if os.path.exists(mf):
            m = json.load(open(mf))
            # A flag ADDED after a run was launched is absent from its manifest.
            # That run used the flag's DEFAULT, so it matches a request only at the
            # default (e.g. half_logl_max).
            req = asdict(f)
            dflt = {fl.name: fl.default for fl in fields(Flags)}
            newer = {k: v for k, v in req.items() if k not in m['flags']}
            assert all(v == dflt[k] for k, v in newer.items()), (
                f'{tag}: the manifest predates the flags {sorted(newer)}, so the run '
                f'used their defaults, but this notebook requests {newer}')
            assert m['flags'] == {k: v for k, v in req.items() if k in m['flags']}, (
                f'{tag}: existing chains were run with flags {m["flags"]}, '
                f'but this notebook requests {req}')
            if 'priors' in m:
                now = {k: list(v) for k, v in varying(f).items()}
                diff = {k: (m['priors'][k], now[k]) for k in now
                        if k in m['priors'] and m['priors'][k] != now[k]}
                assert not diff, (
                    f'{tag}: existing chains used different priors: {diff}. '
                    'A prior change is a DIFFERENT run: relaunch with force=True '
                    '(which archives), or use a new tag.')
            else:
                print(f'WARNING {tag}: manifest predates prior tracking; '
                      'priors NOT verified.')
            if 'conventions' in m:
                want = conventions_for(f.sector)
                bad = {k: (m['conventions'][k], want[k]) for k in want
                       if k in m['conventions'] and m['conventions'][k] != want[k]}
                assert not bad, (
                    f'{tag}: existing chains were run with different frozen '
                    f'conventions: {bad}. These change the MODEL without '
                    'changing any flag, so the chains are not comparable: '
                    'relaunch with force=True, or use a new tag.')
            else:
                print(f'WARNING {tag}: manifest predates convention tracking; '
                      'SFE_Z_PIV and the other frozen constants NOT verified.')
        else:
            print(f'WARNING {tag}: {len(nonempty)} chains but no manifest.json '
                  '(pre-dates provenance tracking). Flags NOT verified.')
        print(f'{tag}: found {len(nonempty)} chain files -> LOAD (set force=True '
              'to relaunch)')
        return 'load'
    if not nonempty and not force:
        assert launch_if_absent, (
            f'{tag}: no chains in {run_dir} and launch_if_absent=False. Either '
            'launch, or download the published chains.')
        print(f'{tag}: no chains found -> LAUNCH (nothing is overwritten; this '
              'is a first run)')
    return 'launch'


# ============================================================================
# 7. Reference values for the regression tests
# ============================================================================
# Only quantities FIXED by the data files and the transcription -- row counts,
# dataset splits, closure identities -- which are reproducible on a fresh clone
# with no chain and no fit. A posterior value quoted here is not a regression
# reference, and a reference value no test reads is worse than none.
REGRESSION = dict(
    nakajima_rows=183,
    uvlf_hst_points_all=61,      # the hstonly variant fits all z
    decrement_points=51,
    decrement_points_tsujita=68,   # 51 Sandles + 17 usable Tsujita rows
    zsfr_rows=122,
    nakajima_r23_closure_median=(0.014, 0.002),
    nakajima_flag_split=(109, 74),
    uvlf_hst_points=51, uvlf_jwst_points=53, half_points=21,
)


# ============================================================================
# 7b. Quantities measured FROM the data files by notebook 01
# ============================================================================
@functools.lru_cache(maxsize=None)
def data_fact(key: str):
    """A number notebook 01 measured from the data and recorded in its manifest.

    Three are recorded, each the last redshift of one dataset and each the freeze
    point of one trend:
        z_dec_max   Balmer-decrement sample    -> beta1
        z_half_max  Halpha luminosity function -> r_dust
        z_uvlf_max  ultraviolet luminosity function -> sigma_MUV(z)

    Deliberately a FUNCTION, not a module constant: config is imported by the
    convention tests, which must run on a clone where notebook 01 has not been
    executed. Reading at call time keeps that import safe while still failing
    loudly, with no fallback value, at the point of use.
    """
    mf = f'{DATA_DIR}/manifest_01.json'
    assert os.path.exists(mf), (
        f'{mf} missing: run 01_build_datasets before anything that needs '
        f'{key!r}. There is deliberately no default -- a hardcoded copy of a '
        'measured quantity is exactly the drift this file exists to prevent.')
    d = json.load(open(mf))
    assert key in d.get('facts', {}), (
        f'manifest_01.json has no facts[{key!r}]. Re-run 01_build_datasets: '
        'this manifest predates the facts block.')
    return d['facts'][key]


def assert_cosmology(cosmo):
    """Call at the top of any notebook that builds a CLASS object."""
    assert abs(cosmo.h() - COSMO['h']) < COSMO_TOL, cosmo.h()
    assert abs(cosmo.Omega_m() - COSMO_DERIVED['Omega_m']) < COSMO_TOL, cosmo.Omega_m()
    assert abs(cosmo.sigma8() - COSMO_DERIVED['sigma8']) < COSMO_TOL, cosmo.sigma8()
    return True


def resolve_tag(tag: str) -> str:
    """Directory name for a tag: the tag itself. The single place where a tag
    becomes a path; a missing directory is reported by run_guard."""
    return tag