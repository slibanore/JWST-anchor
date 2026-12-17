"""
src/model.py -- Zeus21-native SFR backbone and line model.

Every backbone formula is a verbatim duplication of the zeus21 v2 source
(inputs.py / cosmology.py / sfrd.py), so that released posterior draws plug into
an UNMODIFIED zeus21.Cosmo_Parameters with no runtime patches. That is why
SFE_Z_PIV must equal zeus21's AstroParams._zpivot.

The observational layer (dust/AUV, Alcock-Paczynski, kappaUV, the sigma_MUV
kernel, the Gauss-Legendre redshift windows) is taken unchanged from the
GALLUMI likelihoods.

WHICH OXYGEN ROUTE IS PRIMARY
  PRIMARY:  r3_direct / r2_direct -- the line ratios calibrated DIRECTLY against
            star-formation rate (notebook 05). These feed the forecast.
  RETAINED: Z_of_SFR + sanders_R3 / sanders_R2 / dsanders_R3_dZ -- the
            metallicity route, a reported physical result and an independent
            cross-check, NOT a forecast input. SANDERS_R3_INT_SCATTER belongs to
            that route only.

SIGN CONVENTION TRAP: zeus21 alphastar/betastar are the NEGATIVE of GALLUMI's,
with fstar ~ 1/[(M/Mc)^-alpha + (M/Mc)^-beta] and vanilla defaults alpha = +0.5,
beta = -0.5. Because betastar < -1, SFR(Mh) is NON-MONOTONIC: it peaks near Mc
and declines above, so every inversion of the mean relation must be done on the
rising branch only.

Constants come from config.py; there is exactly one definition of each.
"""
import numpy as np
from scipy.special import erf
from scipy.integrate import simpson as simps

from config import (ALPHA_ACCRETION, KAPPA_UV, MAG_ZP, KAPPA_HA_LOG,
                    CASE_B_DECREMENT, Z_PIV, SFE_Z_PIV,
                    CHABRIER_TO_SALPETER,
                    LOGSFR_PIV_HA as LOGSFR_PIV,
                    LOGSFR_PIV_RATIO as SFR_PIV_ZSFR,
                    R3R2_ZRANGE, R3R2_SFRRANGE, CLASS_ARGS, SIGMA_MUV_FLOOR,
                    LOGSFR_PIV_DUST, LAM, att_ratio,
                    SIGMA_ACC_INDEX, ACC_OMEGAS,
                    COSMO as Z21_COSMO_DEFAULTS,
                    AHA_TIE, K_1600_CALZETTI, MP_DIR)
from scipy.interpolate import PchipInterpolator

# Aliases read by src/forecast.py, the tests and notebook 00.
R3R2_SFR_PIV, R3R2_Z_PIV = SFR_PIV_ZSFR, Z_PIV
KAPPA_FID_LOG = KAPPA_HA_LOG

# ---------------- constants PINNED from the zeus21 source --------------------
FSTARMAX        = 1.0           # inputs.py: AstroParams.fstarmax, fixed
MC_DEFAULT      = 3e11          # inputs.py: Astro_Parameters.Mc default
MSUN_TO_KM  = 1.48              # constants.py
C_KMS       = 299792.458        # constants.py
MPC_TO_KM   = 3.086e13 * 1e6    # constants.py
YR_TO_S     = 3.154e7           # constants.py
RHOCRIT_Z21 = (3. * 100.**2     # inputs.py, verbatim: rhocrit/h^2, giving
    / (8. * np.pi * MSUN_TO_KM * C_KMS**2 * (1.0 / MPC_TO_KM)))
                                # 2.769231e11 Msun/Mpc^3*h^2. GALLUMI uses
                                # 2.775e11, a ~0.2% HMF amplitude difference.
AST_Z21, aST_Z21, pST_Z21, dST_Z21 = 0.3222, 0.707, 0.3, 1.686
DEPS_M      = 0.01              # cosmology.py: RELATIVE step for dsigma/dM

# Mass grid starts at 1e7: the fduty cutoff Matom(z=7) ~ 1.2e8 Msun would sit at
# a 1e8 edge and truncate the faint-end integrand.
MH_DEFAULT = np.geomspace(1e7, 1e14, 1000)

# A_Hb/A_Ha = LAM_RATIO**n_att, from the one wavelength table in config.
LAM_RATIO = LAM['Ha'] / LAM['Hb']

# Z-SFR sector
CEERS_TO_BEAGLE_DEX = 0.23   # dex, ADDITIVE in log10(SFR), applied to the
                             # Nakajima/CEERS Hbeta-based SFRs ONLY (never to
                             # Curti/JADES): Curti+24's own measured median
                             # offset between their Kennicutt-Evans Halpha SFRs
                             # and their fiducial BEAGLE SED SFRs, reused to
                             # move CEERS onto the BEAGLE scale BEFORE the
                             # generic CHABRIER_TO_SALPETER. Validated only for
                             # the flag=1 (Hbeta-SFR) subsample.
SANDERS_X_RANGE = (-0.6, 0.3)
ZSFR_FLOOR = 0.1             # dex; zsfr_posterior_draws.txt is generated
                             # with this value: do not retune


# ---------------- CLASS at the Zeus21-native (massless-nu) cosmology ---------
def run_CLASS_z21(**over):
    """CLASS run matching vanilla zeus21: massless neutrinos, so
    sigma == sigma_cb identically. kwargs override the defaults."""
    from classy import Class
    pars = dict(Z21_COSMO_DEFAULTS); pars.update(over)
    cc = Class()
    # Settings from config.CLASS_ARGS, the SAME dict written into the .param
    # file, so a standalone evaluation and the MCMC cannot use different CLASS
    # configurations.
    cc.set({'omega_b': pars['omega_b'], 'omega_cdm': pars['omega_cdm'],
            'h': pars['h'], 'A_s': pars['A_s'], 'n_s': pars['n_s'],
            **{k: v for k, v in CLASS_ARGS.items() if k != 'tau_reio'},
            'tau_reio': pars['tau_reio']})
    cc.compute()
    return cc


# ---------------- backbone: verbatim zeus21 formulas -------------------------
def Hub_kms_z21(z, OmegaM, OmegaR, OmegaL, h):
    """cosmology.py: analytic H(z) in km/s/Mpc, INCLUDING radiation. The Omegas
    must come from the same ClassyCosmo."""
    return h * 100. * np.sqrt(OmegaM * (1.+z)**3 + OmegaR * (1.+z)**4 + OmegaL)


def Hub_invyr_z21(z, cosmo):
    """cosmology.py Hubinvyr: Hub * KmToMpc * yrTos."""
    return (Hub_kms_z21(z, cosmo.Omega_m(), cosmo.Omega_r(),
                        cosmo.Omega_Lambda(), cosmo.h())
            / MPC_TO_KM * YR_TO_S)


def Matom_z21(z):
    """sfrd.py, verbatim."""
    return 3.3e7 * ((1. + z) / 21.) ** (-3. / 2)


def fduty_z21(z, Mh):
    """sfrd.py fduty with lower_cutoff='Matom' and no sharp cutoff -- the branch
    SFE_II selects under the vanilla FLAG_MTURN_FIXED = False."""
    return np.exp(-Matom_z21(z) / Mh)


def epsstar_ofz_z21(z, epsstar, dlog10epsstardz):
    """sfrd.py fstar_ofz: log-LINEAR in z about zeus21's AstroParams._zpivot.
    That pivot is an ARGUMENT there, not a literal, and its default is 8 -- which
    is what config.SFE_Z_PIV must equal for a draw to be usable in an unmodified
    zeus21."""
    return epsstar * 10. ** (dlog10epsstardz * (z - SFE_Z_PIV))


def Mc_ofz_z21(z, Mc, dlog10Mc_dz=0.):
    """Characteristic halo mass, optionally evolving:

        Mc(z) = Mc * 10^(dlog10Mc_dz (z - SFE_Z_PIV))

    zeus21 holds Mc CONSTANT. It is freed here because a fixed knee cannot
    reproduce the observed UV LF evolution: Donnan+24's own double-power-law
    fits require M* to brighten by 1.12 mag between z = 9 and 12.5 while phi*
    falls by 24x, so a constant-Mc model can only lower the normalisation and
    must under-predict wherever the knee has moved bright. On the SAME pivot as
    epsilon_*(z), so the two z-trends are directly comparable.
    dlog10Mc_dz = 0 reproduces the constant-Mc model exactly.
    """
    return Mc * 10**(dlog10Mc_dz * (z - SFE_Z_PIV))


def fstar_z21(z, Mh, a, OmB_over_OmM):
    """sfrd.py fstar_ofz, the GALLUMI-like branch (CosmoParams.
    Flag_emulate_21cmfast = False), verbatim: a single clip to fstarmax, with no
    separate fmin cap. `a` needs epsstar, dlog10epsstardz, Mc, alphastar,
    betastar in the Z21 sign convention."""
    eps = epsstar_ofz_z21(z, a['epsstar'], a['dlog10epsstardz'])
    Mc = Mc_ofz_z21(z, a['Mc'], a.get('dlog10Mc_dz', 0.))
    return OmB_over_OmM * np.clip(
        2.0 * eps / ((Mh / Mc) ** (-a['alphastar'])
                     + (Mh / Mc) ** (-a['betastar'])), 0, FSTARMAX)


def Mhdot_z21(z, Mh, cosmo):
    """sfrd.py dMh_dt, accretion_model='exp': dMhdz = 0.79 M, then
    Mhdot = dMhdz * Hubinvyr(z) * (1+z) in Msun/yr. Cosmology-only and analytic,
    so fully cacheable per z: no need for GALLUMI's Q nuisance or its per-step
    sigma pass."""
    return ALPHA_ACCRETION * Mh * (1. + z) * Hub_invyr_z21(z, cosmo)


def SFR_z21(z, Mh, a, cosmo, OmB_over_OmM):
    """SFR = dMh_dt * SFE_II, with SFE_II = fstar_ofz * fduty."""
    return (Mhdot_z21(z, Mh, cosmo)
            * fstar_z21(z, Mh, a, OmB_over_OmM) * fduty_z21(z, Mh))


def muUV_z21(z, Mh, a, cosmo, OmB_over_OmM):
    """<M_UV>(Mh): the same kappaUV and zero point as the GALLUMI likelihoods."""
    return MAG_ZP - 2.5 * np.log10(SFR_z21(z, Mh, a, cosmo, OmB_over_OmM) / KAPPA_UV)


# ---------------- HMF: Sheth-Tormen from CLASS sigma -------------------------
def sfr_cosmo_tables_z21(z, cosmo, Mh=MH_DEFAULT):
    """Everything cosmology-dependent and nothing astro-dependent: computed once
    per (z, cosmology) and reused for every astro evaluation."""
    h2 = cosmo.h() ** 2
    rhoM = cosmo.Omega_m() * RHOCRIT_Z21 * h2
    R = (3.0 * Mh / (4.0 * np.pi * rhoM)) ** (1. / 3)
    sig = np.array([cosmo.sigma(r, z) for r in R])
    # v2 dsigma/dM uses a RELATIVE central step, not GALLUMI's fixed 100 Msun
    Rp = (3.0 * Mh * (1 + DEPS_M) / (4.0 * np.pi * rhoM)) ** (1. / 3)
    Rm = (3.0 * Mh * (1 - DEPS_M) / (4.0 * np.pi * rhoM)) ** (1. / 3)
    dsigdM = (np.array([cosmo.sigma(r, z) for r in Rp])
              - np.array([cosmo.sigma(r, z) for r in Rm])) / (Mh * 2.0 * DEPS_M)
    nut = np.sqrt(aST_Z21) * dST_Z21 / sig
    H = (-AST_Z21 * np.sqrt(2. / np.pi) * nut * (1. + nut ** (-2. * pST_Z21))
         * np.exp(-nut ** 2 / 2.) * (rhoM / (Mh * sig)) * dsigdM)
    return dict(z=z, Mh=Mh, H=H, sig=sig,
                Mhdot=Mhdot_z21(z, Mh, cosmo),
                OmB_over_OmM=cosmo.Omega_b() / cosmo.Omega_m())


def muUV_from_tables_z21(tab, a):
    """<M_UV>(Mh) from precomputed tables; astro enters only through fstar."""
    fst = np.fmin(fstar_z21(tab['z'], tab['Mh'], a, tab['OmB_over_OmM']), FSTARMAX)
    SFR = tab['Mhdot'] * fst * fduty_z21(tab['z'], tab['Mh'])
    return MAG_ZP - 2.5 * np.log10(SFR / KAPPA_UV)


def logSFR_from_tables_z21(tab, a):
    """log10 SFR(Mh) on the cached cosmology tables. THE ONE implementation of
    the product Mhdot * fstar * fduty on a table -- every consumer of
    sfr_cosmo_tables_z21 should call this rather than write it out."""
    fst = fstar_z21(tab['z'], tab['Mh'], a, tab['OmB_over_OmM'])
    return np.log10(tab['Mhdot'] * fst * fduty_z21(tab['z'], tab['Mh']))


def phi_uvlf_z21(tab, MUV, dMUV, a):
    """UVLF at one data bin: the erf kernel over the HMF, the same observational
    layer as the GALLUMI likelihoods."""
    mu = muUV_from_tables_z21(tab, a)
    s = a['sigma_MUV'] * np.sqrt(2.)
    g = 0.5 * (erf((mu - (MUV - dMUV / 2)) / s) - erf((mu - (MUV + dMUV / 2)) / s))
    return simps(tab['H'] * g / dMUV, x=tab['Mh'])


# ---------------- GALLUMI -> Z21 seed mapping --------------------------------
def map_gallumi_row_to_z21(row, muUV_ref=None, tab8=None, Mh_ref=1e11):
    """Map a GALLUMI best-fit row to Z21 parameters, for SEEDING only.

    The accretion models differ, so posteriors will legitimately shift; the
    mapping matches value and derivative at z = SFE_Z_PIV = 8, which is also
    where GALLUMI's log10(1+z) power law is evaluated below.

      alpha/beta : sign flip.
      log10_Mc   : Mc(z=8) of the GALLUMI power law, frozen.
      dlog10epsstardz: d log10 eps_GAL/dz at z=8 = eps_slope / (9 ln10).
      epsstar    : solved in closed form so muUV_z21 matches muUV_ref exactly at
                   (8, Mh_ref) when muUV_ref and tab8 are given.
    """
    out = dict(alphastar=-row['alphastar'], betastar=-row['betastar'],
               Mc=10. ** (row['Mc_icept'] + row['Mc_slope'] * np.log10(9. / 7.)),
               dlog10epsstardz=row['epsilonstar_slope'] / (9. * np.log(10.)),
               sigma_MUV=row['sigma_MUV'])
    if muUV_ref is None or tab8 is None:
        print('map_gallumi_row_to_z21: no muUV_ref/tab8 -> epsstar left at '
              'the Zeus21 default 0.1; reseed properly before launching')
        out['epsstar'] = 0.1
        return out
    a0 = dict(out, epsstar=0.1)
    i = int(np.argmin(np.abs(tab8['Mh'] - Mh_ref)))
    mu0 = float(muUV_from_tables_z21(tab8, a0)[i])
    out['epsstar'] = 0.1 * 10. ** ((mu0 - muUV_ref) / 2.5)   # SFR linear in eps
    a1 = dict(out)
    fst = fstar_z21(SFE_Z_PIV, tab8['Mh'][i], a1, tab8['OmB_over_OmM'])
    if fst >= 0.99 * FSTARMAX:
        print(f'WARNING: fstar={fst:.3f} at the matching point -- clip active, '
              'linear-in-eps solve invalid there; pick a different Mh_ref')
    return out


# ---------------- Halpha sector: scatter, dust, LF conversion ----------------
def sigma_MUV_of_z(z, sigma_MUV, dsigma_MUV_dz=0., sigma_break=0.,
                   floor=SIGMA_MUV_FLOOR, *, model='broken', sigma_acc=0.,
                   index=SIGMA_ACC_INDEX, z_freeze=None):
    """sigma_MUV(z), floored and frozen above z_freeze, matching the likelihood.

    model='acc' (the paper's form): sigma^2 = sigma_MUV^2 + sigma_acc^2 g^(2 index)
    with g = acc_ratio(z); it requires z_freeze.
    model='broken': sigma_break = 0 gives the linear form about Z_PIV, which acts
    at all z, so the low-z data constrain the slope and drag it negative;
    sigma_break > 0 gives the one-sided form, where the high-z data set the slope
    alone.

    The floor applies under BOTH forms and also when no growth parameter is
    active, so that a constant-scatter run and a growth run agree in the limit.
    """
    z = np.asarray(z, dtype=float)
    zf = z if z_freeze is None else np.minimum(z, z_freeze)
    if model == 'acc':
        assert z_freeze is not None, (
            "model='acc' requires z_freeze: the accretion form grows without "
            "bound and oLIMpus evaluates it on the zeus21 grid to z ~ 35. Pass "
            'C.z_uvlf_max(). There is deliberately no default -- a silent None '
            'here is the unbounded extrapolation this form exists to remove.')
        g = acc_ratio(zf)
        return np.maximum(floor, np.sqrt(sigma_MUV**2
                                         + sigma_acc**2 * g**(2. * index)))
    assert model == 'broken', f'unknown sigma(z) model {model!r}'
    dz = np.maximum(0., zf - sigma_break) if sigma_break > 0 else (zf - Z_PIV)
    return np.maximum(floor, sigma_MUV + dsigma_MUV_dz * dz)


def acc_ratio(z, z_ref=Z_PIV, omegas=ACC_OMEGAS):
    """g(z)/g(z_ref) with g = (1 + z) H(z), the specific halo accretion rate.

    The SAME E(z) as Hub_kms_z21, radiation included, so the scatter model and
    the accretion rate cannot drift apart; h cancels in the ratio. Over
    4 < z < 20 this equals [(1+z)/(1+z_ref)]^2.5 to 0.4 per cent, so the Hubble
    rate does no work over the fitted range and the physical content is the
    INDEX.
    """
    Om, Or, OL = omegas
    E = lambda x: np.sqrt(Om * (1. + x)**3 + Or * (1. + x)**4 + OL)
    return ((1. + np.asarray(z, dtype=float)) * E(np.asarray(z, dtype=float))
            / ((1. + z_ref) * E(z_ref)))


def tied_A_Ha_table(z, betainterp, dbetainterp, mag_zp, kappaUV, k_ha, k_1600, es_eg):
    """A_Ha TIED to the UV dust correction (Flags.aha_tie), on a
    grid of log10 SFR at redshift z:

        A_Ha = k(Ha) / k(1600) * A_UV(z, MUV_obs) / (E_s/E_g),

    with A_UV the Overzier relation at the Bouwens+14 beta(z, MUV_obs) -- the
    expression the UVLF modules undust the data with -- and MUV_obs the observed
    magnitude of a galaxy of that SFR, from MUV_int = MUV_obs - A_UV(MUV_obs) and
    MUV_int = mag_zp - 2.5 log10(SFR / kappaUV). Returns (logSFR, A_Ha,
    dA_Ha/dlogSFR), increasing in logSFR, for np.interp. A_Ha >= 0 everywhere,
    so there is no pre-floor argument: the tied law is its own mean.
    """
    MUV = np.linspace(-26., -12., 561)                 # OBSERVED magnitudes
    bi, dbi = float(betainterp(z)), float(dbetainterp(z))
    beta = np.where(MUV < -19.5, dbi * (MUV + 19.5) + bi,
                    (bi + 2.33) * np.exp((dbi * (MUV + 19.5)) / (bi + 2.33)) - 2.33)
    sigmabeta = 0.34
    A_UV = np.maximum(0.0, 4.54 + 0.2 * np.log(10) * (2.07**2) * (sigmabeta**2)
                      + 2.07 * beta)
    logsfr = np.log10(kappaUV) + (mag_zp - (MUV - A_UV)) / 2.5
    A_tie = k_ha / (k_1600 * es_eg) * A_UV
    return logsfr[::-1], A_tie[::-1], np.gradient(A_tie[::-1], logsfr[::-1])


# Tables of the tied law, one per (z, convention): they depend on nothing sampled.
_TIE = {}


def tied_A_Ha(z, logsfr, conv):
    """A_Ha and its LOCAL slope dA_Ha/dlogSFR for the law TIED to A_UV
    (config.Flags.aha_tie = conv), at any (z, logSFR), broadcast together.

    The same tabulation as the Halpha likelihood modules (tied_A_Ha_table above,
    whose text a convention test pins to theirs), read from the same Bouwens+14
    table as figures.AUV. The tie is defined inside that table only, so z is held
    at its z = 8 end above it; callers that freeze the dust above the Halpha data
    (forecast.py, freeze_z='data') never reach it."""
    zb, sb = np.broadcast_arrays(np.asarray(z, dtype=float), np.asarray(logsfr, dtype=float))
    A, dA = np.empty(zb.shape), np.empty(zb.shape)
    for zz in np.unique(zb):
        key = (float(zz), conv)
        if key not in _TIE:
            b = np.loadtxt(f'{MP_DIR}/data/UVLF/Beta_parameters.txt', unpack=True)
            es, kha = AHA_TIE[conv]
            _TIE[key] = tied_A_Ha_table(min(float(zz), float(b[0][-1])),
                                        PchipInterpolator(b[0], b[1]),
                                        PchipInterpolator(b[0], b[2]),
                                        MAG_ZP, KAPPA_UV, kha, K_1600_CALZETTI, es)
        s_t, A_t, dA_t = _TIE[key]
        m = zb == zz
        A[m] = np.interp(sb[m], s_t, A_t)
        dA[m] = np.interp(sb[m], s_t, dA_t)
    return A, dA


def logD_model_tied(z, logsfr, conv, b1, n):
    """logD_model for the tied law: the same intrinsic decrement, with A_Ha from
    tied_A_Ha instead of A1, q, r."""
    fac = LAM_RATIO**n - 1.
    return (np.log10(CASE_B_DECREMENT + b1 * (z - Z_PIV))
            + 0.4 * tied_A_Ha(z, logsfr, conv)[0] * fac)


def A_Ha(z, logsfr, A1, q, r, freeze_z=None):
    """Halpha attenuation in magnitudes, floored at zero:

        A_Ha = max(0, A1 + q (logSFR - LOGSFR_PIV_DUST) + r (z - Z_PIV))

    freeze_z clips z ABOVE before the redshift term is evaluated, holding the
    trend constant beyond the last redshift the Halpha data constrain. The
    argument exists because the two uses genuinely differ: the FORECAST must
    freeze (r_dust is a ~1 sigma parameter and oLIMpus evaluates the model far
    beyond z = 6.3), while the appendix comparison must NOT, since its point is
    to show the extrapolation and then show it flattening at r_dust = 0.

    A1 is the attenuation at logSFR = LOGSFR_PIV_DUST = 1, the same pivot as the
    Halpha relation. Covelo-Paz+25 measure 0.47 mag at logSFR = 1.26 on our
    scale (config.A_HA_PRIOR_LOGSFR), so A1 is NOT their number: the optional
    prior acts on A1 + 0.26 q. q is in magnitudes per dex; comparable values
    are 0.56 at z = 5 (dA_UV/dlogSFR of the Overzier relation used to undust
    the UVLF) and ~0.7 (Garn & Best 2010, in log M*).

    Linear rather than a power law: dA/dlogSFR is then constant, so the law can
    never turn the observed luminosity function over -- that needs
    dA/dlogSFR > p_Ha/0.4. Pivoted where dust ACTS, because at logSFR ~ 0.2 the
    fitted attenuation is essentially zero and the normalisation could run
    arbitrarily negative at no likelihood cost.
    """
    z_eff = z if freeze_z is None else np.minimum(np.asarray(z, dtype=float),
                                                  freeze_z)
    return np.maximum(0., A1 + q * (logsfr - LOGSFR_PIV_DUST)
                      + r * (z_eff - Z_PIV))


def logLHa_logSFR(z, logsfr, A1, q, r, dkappa, pHa, freeze_z=None):
    """OBSERVED log10 L_Ha in erg/s: a power-law conversion about LOGSFR_PIV_HA,
    minus dust. pHa = 1, dkappa = 0 recovers the linear Kennicutt conversion."""
    return (KAPPA_FID_LOG + dkappa + LOGSFR_PIV + pHa * (logsfr - LOGSFR_PIV)
            - 0.4 * A_Ha(z, logsfr, A1, q, r, freeze_z))


# ---------------- Balmer decrement: Case B, dust scatter ---------------------
def sd_A_trunc(x, sigma_A):
    """Standard deviation of A = max(0, X) with X ~ N(x, sigma_A):

        sd(A)/sigma_A = sqrt[(a^2+1) Phi(a) + a phi(a) - (a Phi(a) + phi(a))^2],
        a = x / sigma_A

    The attenuation cannot be negative, so the realised A is a Gaussian TRUNCATED
    at zero and its scatter is NOT sigma_A: it tends to sigma_A well above the
    switch-on, equals 0.584 sigma_A at it, and falls to zero below, where the
    model says every galaxy is dust-free. `x` is the PRE-floor argument.

    Using sigma_A flat over-states the scatter wherever the mean attenuation is
    zero, which is where most of the Balmer-decrement sample sits; the fit then
    compensates by pushing sigma_A down against its positivity boundary.

    The MEAN is still max(0, x) rather than the truncated mean
    x Phi(a) + sigma_A phi(a). Using both consistently would redefine A1 and
    every fitted value; it is recorded as a known approximation.

    The two likelihood modules keep their own copies -- they run inside the
    MontePython process and cannot import this package -- and
    tests/test_conventions.py asserts all copies agree.
    """
    s = np.maximum(sigma_A, 1e-8)
    a = x / s
    P = 0.5 * (1. + erf(a / np.sqrt(2.)))
    p = np.exp(-0.5 * a * a) / np.sqrt(2. * np.pi)
    return s * np.sqrt(np.maximum((a * a + 1.) * P + a * p - (a * P + p)**2, 0.))


def logD_model(z, logsfr, A1, q, r, b1, n):
    """log10 of the observed Balmer decrement at a galaxy's (z, logsfr).

    The intrinsic decrement is fixed at CASE_B_DECREMENT plus a small z-trend b1;
    dkappa and p_Ha cancel exactly in the ratio and do not appear, which is what
    decouples this likelihood from the backbone.
    """
    fac = LAM_RATIO**n - 1.
    return (np.log10(CASE_B_DECREMENT + b1 * (z - Z_PIV))
            + 0.4 * A_Ha(z, logsfr, A1, q, r) * fac)


def barlow_chi2(model, data, sp, sm):
    """chi^2 of one point with asymmetric errors: the dimidiated Gaussian of
    Barlow (2004, arXiv:physics/0406120), sigma = s+ where the model lies above
    the point and s- where it lies below. Chosen over Barlow's variable-width
    form, whose sigma(m) = s + s'(m - d) reaches zero and changes sign at
    m = d + s/|s'| when s- > s+ (two Covelo-Paz bins at z ~ 6.15, at ~2.3 and ~3.1
    times the data), after which chi^2 tends to a finite plateau 1/s'^2. Here
    sigma > 0 everywhere, chi^2 = 1 at d + s+ and d - s-, and chi^2 and its first
    derivative are continuous at m = d. Works element-wise on arrays."""
    sig = np.where(model > data, sp, sm)
    return ((model - data) / sig) ** 2


def dlogD_dlogsfr(x, q, n, sigA, sigma_logsfr):
    """d log10 D / d log10 SFR = 0.4 (LAM_RATIO^n - 1) q P(X > 0).

    A = max(0, X) bends at the switch-on: the slope is 0.4 (LAM_RATIO^n - 1) q
    above it and zero below. A galaxy whose logSFR is uncertain by sigma_logsfr
    straddles the bend, so the slope is weighted by P(X > 0), with X dispersed by
    q sigma_logsfr in quadrature with sigma_A. Identical to BalmerDec_JWST_Z21.
    `x` is the PRE-floor argument."""
    s_X = np.hypot(q * sigma_logsfr, sigA)
    frac = 0.5 * (1. + erf(np.asarray(x) / (s_X * np.sqrt(2.))))
    return 0.4 * (LAM_RATIO**n - 1.) * q * frac

def sigma_logD_int(x, sigA, n):
    """Intrinsic decrement scatter in dex, from the dust scatter.

    d logD/dA = 0.4 (LAM_RATIO^n - 1) exactly, so the propagation is linear. What
    matters is the scatter IN A, which is the TRUNCATED one: below the switch-on
    it is smaller than sigma_A, and most of the decrement sample sits there.

    Unlike the HaLF, the decrement carries no star-formation-rate propagation
    through the halo mass function -- each galaxy is evaluated at its own
    measured logSFR -- so the p_Ha - 0.4 q slope correction does not arise here.
    The measurement error on that logSFR is a separate term, sigma_logD_sfr.
    """
    return 0.4 * (LAM_RATIO**n - 1.) * sd_A_trunc(x, sigA)


def sigma_logD_sfr(x, q, n, sigA, sigma_logsfr):
    """Scatter in log10 D induced by the measurement error on the galaxy's own
    logSFR, propagated through the dust law.

    The decrement likelihood evaluates the model at each galaxy's observed
    logSFR, which carries an error of its own (0.3 dex for Sandles+24). Left out,
    that error has to be absorbed into an inflated flat measurement error, which
    cannot scale with the sampled q -- so it is carried here instead.
    """
    return np.abs(dlogD_dlogsfr(x, q, n, sigA, sigma_logsfr)) * sigma_logsfr

# ---------------- Z-SFR relation: the retained cross-check -------------------
def Z_of_SFR(z, logsfr, Z0, Z1, Z2):
    return Z0 + Z1 * (logsfr - SFR_PIV_ZSFR) + Z2 * (z - Z_PIV)


def sanders_R3(Z):
    x = np.clip(np.asarray(Z) - 8.0, *SANDERS_X_RANGE)
    return 0.834 - 0.072 * x - 0.453 * x**2


def sanders_R2(Z):
    x = np.clip(np.asarray(Z) - 8.0, *SANDERS_X_RANGE)
    return 0.067 + 1.069 * x


LAM_OIII_HA = LAM['OIII'] / LAM['Ha']   # NOT LAM_RATIO, which is Ha/Hb
SANDERS_R3_INT_SCATTER = 0.09    # Sanders+24 calibration scatter, used ONLY by
                                 # the metallicity-route comparison. The forecast
                                 # takes sigma_int from the direct fit, which is
                                 # scatter at fixed SFR, not at fixed metallicity.


def dsanders_R3_dZ(Z):
    """d(log10 R3)/dZ, zero outside the clip window to match sanders_R3."""
    x = np.asarray(Z) - 8.0
    lo, hi = SANDERS_X_RANGE
    return np.where((x > lo) & (x < hi), -0.072 - 2 * 0.453 * x, 0.)


# ---------------- direct line-ratio calibration: the PRIMARY route -----------
# Fitted jointly on Nakajima+23 Table D1 ratios against MUV-derived SFR, with
# censoring (R3 lower limits, R2 upper limits) and a free intrinsic covariance.
#
# There is exactly ONE parameter vector, src.ratios.PAR_NAMES, with ten entries
# and aq at index 3. Positional access to the draws is forbidden: every consumer
# goes through figures.RIX or forecast.RIX, and
# tests/test_likelihood.py::test_no_positional_access_to_the_draws guards it.

def r3_direct(logsfr, z, a0, a1, a2, aq=0.):
    """log10 R3 = log10([OIII]5007/Hbeta), INTRINSIC (dereddened):

        log10 R3 = a0 + a1 u + aq u^2 + a2 (z - Z_PIV),   u = logSFR - 0.6

    aq defaults to zero only so a linear comparison can be written explicitly;
    the fitted model always passes it.

    TRAP 1: R3 is the 5007 line ALONE. Consumers must add config.LOG_OIII_DOUBLET
    where both lines are meant.
    TRAP 2: LINEAR in z with no boundary freeze, unlike sanders_R3 which clips in
    metallicity. Callers evaluating outside R3R2_ZRANGE MUST clip z first.
    """
    u = logsfr - R3R2_SFR_PIV
    return a0 + a1 * u + aq * u * u + a2 * (z - R3R2_Z_PIV)


def dr3_dlogsfr(logsfr, a1, aq=0.):
    """LOCAL slope d(log10 R3)/d(log10 SFR) = a1 + 2 aq u. It is this, not a1,
    that enters the effective luminosity-SFR slope and the line-scatter budget."""
    return a1 + 2. * aq * (logsfr - R3R2_SFR_PIV)


def r2_direct(logsfr, z, b0, b1, b2):
    """log10 R2 = log10([OII]3727/Hbeta), INTRINSIC (dereddened):

        log10 R2 = b0 + b1 u + b2 (z - Z_PIV),   u = logSFR - 0.6

    LINEAR by construction: Sanders+24 give log R2 as linear in metallicity, so
    composing with a near-linear Z(SFR) leaves it straight. The calibration data
    already sum the 3726/3729 pair, so no doublet factor applies here. Same
    z-clipping requirement as r3_direct.
    """
    return b0 + b1 * (logsfr - R3R2_SFR_PIV) + b2 * (z - R3R2_Z_PIV)


# Calibration validity: the fit spans config.R3R2_ZRANGE and R3R2_SFRRANGE. Beyond
# z ~ 9 the b2 term is EXTRAPOLATED and is the dominant model uncertainty on
# [OII]. R3R2_ZRANGE and R3R2_SFRRANGE are imported from config; do not
# re-assign them here.