# =============================================================================
# src/model.py -- Zeus21-native SFR backbone and line model
# (was modeling_tools_z21.py)
# =============================================================================
# Every formula here is a verbatim duplication of the zeus21 v2 source
# (inputs.py / cosmology.py / sfrd.py / constants.py, zeus21 v2 collaboration,
# June 2026), so that released posterior draws plug into an UNMODIFIED
# zeus21.Cosmo_Parameters with no runtime patches. Notebook 02 is the arbiter:
# it re-verifies every function below against the *installed* zeus21 at machine
# precision, and nothing launches before it passes.
#
# The observational layer (dust/AUV, Alcock-Paczynski, kappaUV, the sigma_MUV
# kernel, the Gauss-Legendre redshift windows) is unchanged from the certified
# GALLUMI-derived likelihoods.
#
# --- WHICH OXYGEN ROUTE IS PRIMARY -------------------------------------------
# PRIMARY:  r3_direct / r2_direct -- the line ratios calibrated DIRECTLY against
#           star-formation rate (notebook 05). These feed the forecast.
# RETAINED: Z_of_SFR + sanders_R3 / sanders_R2 / dsanders_R3_dZ -- the
#           metallicity route. It is a reported physical result and the
#           independent cross-check, NOT a forecast input. SANDERS_R3_INT_SCATTER
#           belongs to that route only; the forecast uses the fitted sigma_int.
#
# Sign convention TRAP (encoded once, here): zeus21 alphastar/betastar are the
# NEGATIVE of GALLUMI's:  fstar ~ 1/[(M/Mc)^-alpha + (M/Mc)^-beta], with vanilla
# defaults alpha=+0.5 (faint end), beta=-0.5 (bright end). Because betastar < -1,
# SFR(Mh) is NON-MONOTONIC: it peaks near Mc and declines above, so every
# inversion of the mean relation must be done on the rising branch only.
#
# Constants shared with the rest of the pipeline are imported from config.py --
# there is exactly ONE definition of each number in the repository.
# =============================================================================
import numpy as np
from scipy.special import erf
from scipy.integrate import simpson as simps

from config import (ALPHA_ACCRETION, KAPPA_UV, MAG_ZP, KAPPA_HA_LOG,
                    CASE_B_DECREMENT, Z_PIV, SFE_Z_PIV,
                    LOGSFR_PIV_HA as LOGSFR_PIV,
                    LOGSFR_PIV_RATIO as SFR_PIV_ZSFR,
                    R3R2_ZRANGE, R3R2_SFRRANGE, CLASS_ARGS, SIGMA_MUV_FLOOR,
                    LOGSFR_PIV_DUST, LAM, att_ratio,
                    SIGMA_ACC_INDEX, ACC_OMEGAS,
                    COSMO as Z21_COSMO_DEFAULTS)

# Backwards-compatible aliases (old code imported these names from this module).
R3R2_SFR_PIV, R3R2_Z_PIV = SFR_PIV_ZSFR, Z_PIV
ZPIVOT_Z21 = SFE_Z_PIV
KAPPA_FID_LOG = KAPPA_HA_LOG

# ---------------- constants PINNED from zeus21 source (commit 9f2d210) -------
FSTARMAX        = 1.0           # inputs.py: AstroParams.fstarmax, fixed
MC_DEFAULT      = 3e11          # inputs.py: Astro_Parameters.Mc default
MSUN_TO_KM  = 1.48              # constants.py
C_KMS       = 299792.458        # constants.py
MPC_TO_KM   = 3.086e13 * 1e6    # constants.py
YR_TO_S     = 3.154e7           # constants.py
RHOCRIT_Z21 = (3. * 100.**2     # inputs.py L322 VERBATIM: rhocrit/h^2 from
    / (8. * np.pi * MSUN_TO_KM * C_KMS**2 * (1.0 / MPC_TO_KM)))
                                # constants = 2.769231e11 Msun/Mpc^3*h^2
                                # (NOT 2.78e11 as in old GitHub main; GALLUMI
                                # uses 2.775e11 -- ~0.2% HMF amplitude, G6)
AST_Z21, aST_Z21, pST_Z21, dST_Z21 = 0.3222, 0.707, 0.3, 1.686
                                # inputs.py L389-392 -- IDENTICAL to GALLUMI's
DEPS_M      = 0.01              # cosmology.py L461: relative step for dsigma/dM


MH_DEFAULT = np.geomspace(1e7, 1e14, 1000)
# NOTE: extended down to 1e7 (old likelihoods: 1e8) because the new fduty
# cutoff Matom(z=7)~1.2e8 Msun sits right AT the old grid edge; starting at
# 1e8 would truncate a non-negligible part of the faint-end integrand.

# ---- Halpha-sector conventions ----
# A_Hb/A_Ha = LAM_RATIO**n. Derived from config.LAM, which is the ONE
# wavelength table; this used to be a hardcoded ratio, and the [OIII] one below
# was hardcoded to a different rounding than src/forecast.py used.
LAM_RATIO     = LAM['Ha'] / LAM['Hb']

# Z-SFR sector
CHABRIER_TO_SALPETER = 0.2   # dex, ADDITIVE in log10(SFR): Chabrier/Kroupa -> Salpeter
                             # (generic conversion, e.g. MD14; applied to ALL external SFRs
                             # entering any likelihood: Curti/Nakajima SED SFRs, Sandles
                             # continuum SFRs). NOT the CoveloPaz-specific exact factor
                             # 1.8 (+0.255 dex) used only in the dustcomp comparison.
CEERS_TO_BEAGLE_DEX = 0.23   # dex, ADDITIVE in log10(SFR), applied to Nakajima/CEERS
                             # Hbeta-based SFRs ONLY (never to Curti/JADES): Curti+24's
                             # own measured median offset between their KennicuttEvans
                             # Halpha SFRs and their fiducial BEAGLE SED SFRs, reused
                             # verbatim (their procedure) to move CEERS onto the BEAGLE
                             # scale BEFORE the generic CHABRIER_TO_SALPETER (+0.2).
                             # Validated only for the flag=1 (Hbeta-SFR) subsample --
                             # the reason step5 restricts to flag=1.
SANDERS_X_RANGE = (-0.6, 0.3)


ZSFR_FLOOR = 0.1 # dex; value the existing zsfr_posterior_draws.txt were generated with -- do not retune

# ---------------- CLASS at the Zeus21-native (massless-nu) cosmology ---------
def run_CLASS_z21(**over):
    """CLASS run matching vanilla Zeus21 runclass: massless nu (sigma=sigma_cb
    identically -- retires the old CBProxy patch). kwargs override defaults."""
    from classy import Class
    pars = dict(Z21_COSMO_DEFAULTS); pars.update(over)
    cc = Class()
    # settings from config.CLASS_ARGS, the SAME dict written into the .param
    # file, so a standalone evaluation and the MCMC cannot use different CLASS
    # configurations. tau_reio comes from the cosmology dict, which may be
    # overridden by the caller.
    cc.set({'omega_b': pars['omega_b'], 'omega_cdm': pars['omega_cdm'],
            'h': pars['h'], 'A_s': pars['A_s'], 'n_s': pars['n_s'],
            **{k: v for k, v in CLASS_ARGS.items() if k != 'tau_reio'},
            'tau_reio': pars['tau_reio']})
    cc.compute()
    return cc


# ---------------- backbone: verbatim Zeus21 formulas -------------------------
def Hub_kms_z21(z, OmegaM, OmegaR, OmegaL, h):
    """cosmology.py L120: analytic H(z) in km/s/Mpc, INCLUDING radiation.
    Omega's must come from the SAME ClassyCosmo (inputs.py L126-130)."""
    return h * 100. * np.sqrt(OmegaM * (1.+z)**3 + OmegaR * (1.+z)**4 + OmegaL)


def Hub_invyr_z21(z, cosmo):
    """cosmology.py L126-128: Hub * KmToMpc * yrTos."""
    return (Hub_kms_z21(z, cosmo.Omega_m(), cosmo.Omega_r(),
                        cosmo.Omega_Lambda(), cosmo.h())
            / MPC_TO_KM * YR_TO_S)


def Matom_z21(z):
    """sfrd.py L723-725, verbatim."""
    return 3.3e7 * ((1. + z) / 21.) ** (-3. / 2)


def fduty_z21(z, Mh):
    """sfrd.py L828 (FLAG_MTURN_FIXED == False branch, the vanilla default)."""
    return np.exp(-Matom_z21(z) / Mh)


def epsstar_ofz_z21(z, epsstar, dlog10epsstardz):
    """sfrd.py L755: log-LINEAR in z, pivot hardcoded at z=8."""
    return epsstar * 10. ** (dlog10epsstardz * (z - ZPIVOT_Z21))


def Mc_ofz_z21(z, Mc, dlog10Mc_dz=0.):
    """Characteristic halo mass, optionally evolving:

        Mc(z) = Mc * 10^(dlog10Mc_dz (z - SFE_Z_PIV))

    zeus21 holds Mc CONSTANT, and so did this model until v7. It was added
    because the constant-Mc model cannot reproduce the observed evolution of the
    UV LF knee: Donnan+24's own double-power-law fits require M* to BRIGHTEN by
    1.12 mag between z = 9 and z = 12.5 (-19.70 to -20.82) while phi* falls by a
    factor 24. With Mc fixed the model can only lower the normalisation, so it
    necessarily under-predicts wherever the observed knee has moved bright --
    which is exactly the residual pattern seen at z = 11-12.5 (mean pulls -1.1
    and -0.8, surviving removal of the Poisson-dominated bins).

    GALLUMI carried this freedom as two parameters (Mc_slope, Mc_icept about
    z = 6); we use one slope about the same pivot as the SFE evolution, so the
    two z-trends share a pivot and their correlation is interpretable.

    dlog10Mc_dz = 0 reproduces the constant-Mc model EXACTLY.
    """
    return Mc * 10**(dlog10Mc_dz * (z - SFE_Z_PIV))


def fstar_z21(z, Mh, a, OmB_over_OmM):
    """sfrd.py fstar_ofz (Flag_emulate_21cmfast=False branch), v2 VERBATIM:
    single clip to fstarmax (v2 has NO separate fmin cap -- that was the old
    GitHub-main structure). `a` needs: epsstar, dlog10epsstardz, Mc,
    alphastar, betastar (Z21 SIGNS)."""
    eps = epsstar_ofz_z21(z, a['epsstar'], a['dlog10epsstardz'])
    Mc = Mc_ofz_z21(z, a['Mc'], a.get('dlog10Mc_dz', 0.))
    return OmB_over_OmM * np.clip(
        2.0 * eps / ((Mh / Mc) ** (-a['alphastar'])
                     + (Mh / Mc) ** (-a['betastar'])), 0, FSTARMAX)


def Mhdot_z21(z, Mh, cosmo):
    """sfrd.py dMh_dt, exp model (accretion_model="exp", the vanilla default):
    dMhdz = M * 0.79;  Mhdot = dMhdz * Hubinvyr(z) * (1+z)   [Msun/yr].
    Cosmology-only, analytic -- no sigma pass, so fully cacheable per z
    (this is what retires GALLUMI's Q nuisance and its per-step sigma_cb cost)."""
    return ALPHA_ACCRETION * Mh * (1. + z) * Hub_invyr_z21(z, cosmo)


def SFR_z21(z, Mh, a, cosmo, OmB_over_OmM):
    """sfrd.py v2: SFR = dMh_dt * SFE, SFE_II = fstar_ofz * fduty
    (lower_cutoff='Matom', no upper cutoff, exponential -- the vanilla
    defaults FLAG_MTURN_FIXED=False, FLAG_MTURN_SHARP=False). The cap lives
    INSIDE fstar (clip to fstarmax); no extra fmin in v2."""
    return (Mhdot_z21(z, Mh, cosmo)
            * fstar_z21(z, Mh, a, OmB_over_OmM) * fduty_z21(z, Mh))


def muUV_z21(z, Mh, a, cosmo, OmB_over_OmM):
    """UVLFs.py L29-33 convention == GALLUMI convention (same kappaUV, same ZP)."""
    return MAG_ZP - 2.5 * np.log10(SFR_z21(z, Mh, a, cosmo, OmB_over_OmM) / KAPPA_UV)


# ---------------- HMF: ST from CLASS sigma (GALLUMI structure, Z21 constants)
def sfr_cosmo_tables_z21(z, cosmo, Mh=MH_DEFAULT):
    """Everything cosmology-dependent, NOTHING astro-dependent -- compute once
    per (z, cosmology) and reuse for every astro-parameter evaluation.
    Mirrors GALLUMI's per-z structure; sigma == sigma_cb (massless nu)."""
    h2 = cosmo.h() ** 2
    rhoM = cosmo.Omega_m() * RHOCRIT_Z21 * h2          # rho_M0, inputs.py L326
    R = (3.0 * Mh / (4.0 * np.pi * rhoM)) ** (1. / 3)
    sig = np.array([cosmo.sigma(r, z) for r in R])
    # v2 dsigma/dM: RELATIVE central step _depsM=0.01 (cosmology.py L461-462),
    # not GALLUMI's fixed deltaM=100 Msun
    Rp = (3.0 * Mh * (1 + DEPS_M) / (4.0 * np.pi * rhoM)) ** (1. / 3)
    Rm = (3.0 * Mh * (1 - DEPS_M) / (4.0 * np.pi * rhoM)) ** (1. / 3)
    dsigdM = (np.array([cosmo.sigma(r, z) for r in Rp])
              - np.array([cosmo.sigma(r, z) for r in Rm])) / (Mh * 2.0 * DEPS_M)
    nut = np.sqrt(aST_Z21) * dST_Z21 / sig              # cosmology.py ST_HMF
    H = (-AST_Z21 * np.sqrt(2. / np.pi) * nut * (1. + nut ** (-2. * pST_Z21))
         * np.exp(-nut ** 2 / 2.) * (rhoM / (Mh * sig)) * dsigdM)
    return dict(z=z, Mh=Mh, H=H, sig=sig,
                Mhdot=Mhdot_z21(z, Mh, cosmo),
                OmB_over_OmM=cosmo.Omega_b() / cosmo.Omega_m())


def muUV_from_tables_z21(tab, a):
    """<MUV>(Mh) using precomputed tables; astro enters only through fstar."""
    fst = np.fmin(fstar_z21(tab['z'], tab['Mh'], a, tab['OmB_over_OmM']), FSTARMAX)
    SFR = tab['Mhdot'] * fst * fduty_z21(tab['z'], tab['Mh'])
    return MAG_ZP - 2.5 * np.log10(SFR / KAPPA_UV)


def logSFR_from_tables_z21(tab, a):
    """log10 SFR(Mh) using the precomputed cosmology tables.

    THE ONE IMPLEMENTATION of the product Mhdot * fstar * fduty on a cached
    table. src/figures.py wrote it out in seven places, which is how a figure
    comes to show a different backbone from the one that was fitted.
    SFR_z21 is the same quantity computed from scratch; this is the cached
    form, and it is what every consumer of sfr_cosmo_tables_z21 should call.
    """
    fst = fstar_z21(tab['z'], tab['Mh'], a, tab['OmB_over_OmM'])
    return np.log10(tab['Mhdot'] * fst * fduty_z21(tab['z'], tab['Mh']))


def phi_uvlf_z21(tab, MUV, dMUV, a):
    """UVLF at one data bin: erf kernel over the HMF -- the SAME observational
    layer as the certified GALLUMI likelihoods (scatter sigma_MUV in `a`)."""
    mu = muUV_from_tables_z21(tab, a)
    s = a['sigma_MUV'] * np.sqrt(2.)
    g = 0.5 * (erf((mu - (MUV - dMUV / 2)) / s) - erf((mu - (MUV + dMUV / 2)) / s))
    return simps(tab['H'] * g / dMUV, x=tab['Mh'])


# ---------------- v7 (GALLUMI) -> Z21 seed mapping ---------------------------
def map_gallumi_row_to_z21(row, muUV_ref=None, tab8=None, Mh_ref=1e11):
    """Map a GALLUMI-parametrization best-fit row (dict with alphastar,
    betastar, epsilonstar_slope/icept, Mc_slope/Mc_icept, sigma_MUV) to Z21
    parameters, for SEEDING only (accretion model differs -> posteriors will
    legitimately shift; the mapping matches value+derivative at z=8).

      alpha/beta : sign flip.
      log10_Mc   : Mc(z=8) of the GALLUMI power law, frozen.
      dlog10epsstardz: d log10 eps_GAL/dz at z=8 = eps_slope / (9 ln10).
      epsstar    : if muUV_ref (GALLUMI-model <MUV> at z=8, Mh_ref) and tab8
                   (sfr_cosmo_tables_z21 at z=8) are given, solved in closed
                   form so muUV_z21 matches muUV_ref exactly at (8, Mh_ref);
                   else Zeus21 default 0.1 with a warning."""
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
    fst = fstar_z21(8.0, tab8['Mh'][i], a1, tab8['OmB_over_OmM'])
    if fst >= 0.99 * FSTARMAX:
        print(f'WARNING: fstar={fst:.3f} at the matching point -- clip active, '
              'linear-in-eps solve invalid there; pick a different Mh_ref')
    return out


# ---------------- Halpha sector: dust, LF conversion, decrement ----------------
def sigma_MUV_of_z(z, sigma_MUV, dsigma_MUV_dz=0., sigma_break=0.,
                   floor=SIGMA_MUV_FLOOR, *, model='broken', sigma_acc=0.,
                   index=SIGMA_ACC_INDEX, z_freeze=None):
    """sigma_MUV(z), matching the likelihood exactly.

    sigma_break = 0 -> linear about Z_PIV (acts at all z, so the low-z data
        constrain the slope and drag it negative).
    sigma_break > 0 -> one-sided: no effect below the break, so the slope is
        set by the high-z data alone.

    VECTORISED IN z since 2026-08-24. It used the builtin max(), which is
    scalar-only, and that was the reason src/forecast.py could not evaluate the
    line scatter on the zeus21 redshift grid -- the forecast had to freeze the
    scatter at one redshift instead. np.maximum returns np.float64 for scalar
    input, so every existing scalar call is unchanged.

    THE ONE IMPLEMENTATION. figures.astro_at_z wrote this out again (a fifth
    copy, counting the two likelihood modules and forecast.sigma_MUV_of) and
    now calls this function.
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
    Eq. (2) cannot drift apart; h cancels in the ratio. Over 4 < z < 20 this
    equals [(1+z)/(1+z_ref)]^2.5 to 0.4 per cent -- stated because it means the
    Hubble rate is doing no work over the fitted range and the physical content
    of the form is the INDEX."""
    Om, Or, OL = omegas
    E = lambda x: np.sqrt(Om * (1. + x)**3 + Or * (1. + x)**4 + OL)
    return ((1. + np.asarray(z, dtype=float)) * E(np.asarray(z, dtype=float))
            / ((1. + z_ref) * E(z_ref)))


def A_Ha(z, logsfr, A1, q, r, freeze_z=None):
    """Halpha attenuation (mag), floored at 0.

        A_Ha = max(0, A1 + q (logSFR - LOGSFR_PIV_DUST) + r (z - 5))

    freeze_z : float or None
        If given, z is clipped ABOVE at freeze_z before the redshift term is
        evaluated, so the trend is held constant beyond the last redshift the
        Halpha data constrain. None (the default) leaves it unfrozen.

        THIS ARGUMENT EXISTS BECAUSE THE TWO USES ARE GENUINELY DIFFERENT, and
        they were previously implemented as two separate functions that
        disagreed by construction with nothing saying so:
          - the FORECAST must freeze (r_dust is a ~1 sigma parameter and
            oLIMpus evaluates the model far beyond z = 6.3; extrapolating it
            produced a spurious redshift trend in the predicted [OIII]
            luminosity function);
          - the APPENDIX comparison against COSMOS-3D must NOT freeze, because
            the whole point of that figure is to SHOW the extrapolated trend and
            then show it flattening when r_dust is set to zero.
        Passing the choice explicitly makes each call site state which it wants.

    PARAMETRIZATION (v7, 2026-08-21). Linear in logSFR, pivoted at
    LOGSFR_PIV_DUST = 1.0, with A1 > 0 enforced by the prior.

    A1  attenuation at logSFR = 1, z = 5, in magnitudes. Chosen to BE the
        quantity Covelo-Paz+25 publish (median A_Ha = 0.47 mag for their
        Halpha emitters), so an external anchor is a prior on a sampled
        parameter with no conversion.
    q   slope in magnitudes per dex of star formation. Comparable published
        values: 0.83 (the dA_UV/dlogSFR of the Overzier relation already used
        to undust the UVLF) and ~0.7 (Garn & Best 2010, in log M*).
    r   redshift slope, magnitudes per unit z.

    WHY THIS, after three earlier forms. The functional shape was never the
    problem -- linear in logSFR is what Garn & Best and the A_UV relation both
    show, and unlike a power law A ~ SFR^q it can never turn the observed
    luminosity function over (that needs dA/dlogSFR > p_Ha/0.4 = 2.75 mag/dex).
    The problem was the PIVOT. With A_piv defined at logSFR = 0.2, where the
    fitted attenuation is essentially zero, the normalisation could run
    arbitrarily negative at no cost; reparametrising to the threshold position
    s_on made it worse, since s_on could roam above the data. Sampling the
    priors, the fraction giving A_Ha = 0 for EVERY galaxy was 7 per cent for
    A_piv at 0.2, 42 per cent for s_on, and is ZERO here: reaching it would
    need A1 < -0.9 q, which A1 > 0 and q > 0 forbid. "No dust" is a boundary
    point, not a half-space, so it carries no prior-volume advantage.

    That mattered because the earlier posterior was bimodal with a
    zero-gradient barrier between the modes: the best fit sat at A_Ha = 0.37
    mag while the median sat at 0, the two separated by only Delta chi2 ~ 1.5
    in the data, and a chain seeded in the low branch drifted back out.
    """
    z_eff = z if freeze_z is None else np.minimum(np.asarray(z, dtype=float),
                                                 freeze_z)
    return np.maximum(0., A1 + q * (logsfr - LOGSFR_PIV_DUST)
                      + r * (z_eff - Z_PIV))


def logLHa_logSFR(z, logsfr, A1, q, r, dkappa, pHa, freeze_z=None):
    """OBSERVED log10 L_Ha: power-law conversion at the frozen pivot, minus dust.
    pHa=1, dkappa=0 recovers the linear Kennicutt conversion exactly.
    freeze_z is passed straight through to A_Ha; see there."""
    return (KAPPA_FID_LOG + dkappa + LOGSFR_PIV + pHa * (logsfr - LOGSFR_PIV)
            - 0.4 * A_Ha(z, logsfr, A1, q, r, freeze_z))

# ---------- metallicity sector: Balmer decrement, Case B, dust scatter ----------

def sd_A_trunc(x, sigma_A):
    """Standard deviation of A = max(0, X) with X ~ N(x, sigma_A).

        sd(A)/sigma_A = sqrt[(a^2+1) Phi(a) + a phi(a) - (a Phi(a) + phi(a))^2],
        a = x / sigma_A

    The attenuation cannot be negative, so the realised A is a Gaussian
    TRUNCATED at zero and its scatter is NOT sigma_A: it tends to sigma_A well
    above the switch-on, equals 0.584 sigma_A at it, and falls to zero below,
    where the model says every galaxy is dust-free and there is nothing left to
    scatter. `x` is the PRE-floor argument, not max(0, x).

    Using sigma_A flat instead over-states the scatter wherever the mean
    attenuation is zero, which is where most of the Balmer-decrement sample
    sits; the fit then compensates by pushing sigma_A down, so its pile-up
    against the positivity boundary was partly this rather than the data.

    NOTE the MEAN is still max(0, x) rather than the truncated mean
    x Phi(a) + sigma_A phi(a). Using the truncated mean as well would be fully
    self-consistent but changes the definition of A1 and every fitted value; it
    is recorded as a known approximation rather than made silently.

    LIVES HERE, in the model layer, since 2026-08-24. It was defined in
    src/figures.py and imported from there by src/forecast.py, which meant the
    forecast pulled in matplotlib and CLASS to obtain one piece of algebra --
    and could not be unit-tested on a clone without a CLASS build. The two
    likelihood modules keep their own embedded copies (they run inside the
    MontePython process and may not import this package); a convention test
    asserts all copies agree.
    """
    s = np.maximum(sigma_A, 1e-8)
    a = x / s
    P = 0.5 * (1. + erf(a / np.sqrt(2.)))
    p = np.exp(-0.5 * a * a) / np.sqrt(2. * np.pi)
    return s * np.sqrt(np.maximum((a * a + 1.) * P + a * p - (a * P + p)**2, 0.))


def logD_model(z, logsfr, A1, q, r, b1, n):
    """log10 of the observed Balmer decrement at a galaxy's (z, logsfr). Intrinsic
    (dust-free) decrement fixed at CASE_B_DECREMENT plus a small z-trend (b1);
    dkappa and pHa cancel exactly in the ratio (tex Sec. 6) and do not appear."""
    fac = LAM_RATIO**n - 1.
    return np.log10(CASE_B_DECREMENT + b1 * (z - 5.)) + 0.4 * A_Ha(z, logsfr, A1, q, r) * fac

def sigma_logD_int(sigA, n):
    """Intrinsic decrement scatter (dex) from the dust scatter sigma_A; enters the
    per-galaxy variance, so the Gaussian NORMALIZATION term must be kept in the
    likelihood (tex Sec. 8: omitting it makes sigma_A inflation monotonically
    favorable)."""
    return 0.4 * (LAM_RATIO**n - 1.) * sigA

# ---- Z-SFR relation: RETAINED for the physical result and the two-route
# cross-check. NOT a forecast input -- see the module header. ----
def Z_of_SFR(z, logsfr, Z0, Z1, Z2):
    return Z0 + Z1 * (logsfr - SFR_PIV_ZSFR) + Z2 * (z - 5.)

def sanders_R3(Z):
    x = np.clip(np.asarray(Z) - 8.0, *SANDERS_X_RANGE)
    return 0.834 - 0.072 * x - 0.453 * x**2

def sanders_R2(Z):
    x = np.clip(np.asarray(Z) - 8.0, *SANDERS_X_RANGE)
    return 0.067 + 1.069 * x

LAM_OIII_HA = LAM['OIII'] / LAM['Ha']   # NOT LAM_RATIO, which is Ha/Hb --
                                        # separate ratio, do not confuse
SANDERS_R3_INT_SCATTER = 0.09    # Sanders+24 calibration scatter -- USED ONLY BY
                                 # THE METALLICITY-ROUTE COMPARISON. The forecast
                                 # takes sigma_int from the step4c fit (0.120 R3,
                                 # 0.238 R2), which is scatter at fixed SFR, not
                                 # at fixed metallicity.
def dsanders_R3_dZ(Z):
    """d(log10 R3)/dZ, analytic derivative of sanders_R3 -- zero outside the clip
    window (boundary-freeze convention, matching sanders_R3 itself)."""
    x = np.asarray(Z) - 8.0
    lo, hi = SANDERS_X_RANGE
    return np.where((x > lo) & (x < hi), -0.072 - 2 * 0.453 * x, 0.)


# ---- DIRECT line-ratio calibration (step4c) -- PRIMARY route ----------------
# Fitted jointly on Nakajima+23 Table D1 ratios vs MUV-derived SFR, with
# censoring (R3 lower limits, R2 upper limits) and a free intrinsic covariance.
# Supersedes Z_of_SFR -> sanders_R3/R2 for the forecast; those are retained
# below for the metallicity result and the two-route comparison.

# PARAMETER VECTOR: there is exactly ONE, src.ratios.PAR_NAMES, and it has TEN
# entries with aq at index 3. The nine-entry tuple R3R2_NAMES that used to sit
# here, together with the positional dispatchers logR_direct() and
# sigma_int_direct(), were DELETED on 2026-08-24. They predated aq and indexed
# the draws by number: under the real PAR_NAMES, rr[3:6] is (aq, b0, b1) passed
# as (b0, b1, b2), and rr[6], rr[7] are b2 and sigma_int_R3 returned as the two
# intrinsic scatters. Nothing called them -- every live consumer goes through
# ratios.PAR_NAMES via figures.RIX or forecast.RIX -- but this is the fourth
# time a positional access to this vector has silently read the wrong
# parameter, so the loaded gun is removed rather than left on the table.
# tests/test_likelihood.py::test_no_positional_access_to_the_draws guards it.


def r3_direct(logsfr, z, a0, a1, a2, aq=0.):
    """log10 R3 = log10([OIII]5007/Hbeta), INTRINSIC (dereddened).

        log10 R3 = a0 + a1 u + aq u^2 + a2 (z - Z_PIV),   u = logSFR - 0.6

    aq is the QUADRATIC term. It defaults to zero only so a linear comparison
    can be written explicitly; the fitted model always passes it. It used to be
    absent from this function and bolted on by each caller -- src/figures.py
    added `+ rr[RIX['aq']] * u**2` to the return value while src/forecast.py
    wrote the whole quadratic inline -- so log R3 had two implementations that
    happened to agree.

    TRAP 1: R3 is the 5007 line ALONE. Consumers must add the unresolved
    pair factor (config.LOG_OIII_DOUBLET) where both lines are meant.
    TRAP 2: LINEAR in z with no boundary freeze, unlike sanders_R3 which
    clips in metallicity. Callers evaluating outside R3R2_ZRANGE (zeus21 goes
    to z ~ 35) MUST clip z first.
    """
    u = logsfr - R3R2_SFR_PIV
    return a0 + a1 * u + aq * u * u + a2 * (z - R3R2_Z_PIV)


def dr3_dlogsfr(logsfr, a1, aq=0.):
    """LOCAL slope d(log10 R3)/d(log10 SFR) = a1 + 2 aq u.

    It is this, not a1, that enters the effective luminosity-SFR slope and the
    line-scatter budget. Exported so the three former call sites cannot each
    write it out slightly differently.
    """
    return a1 + 2. * aq * (logsfr - R3R2_SFR_PIV)


def r2_direct(logsfr, z, b0, b1, b2):
    """log10 R2 = log10([OII]3727/Hbeta), INTRINSIC (dereddened).

        log10 R2 = b0 + b1 u + b2 (z - Z_PIV),   u = logSFR - 0.6

    LINEAR by construction: Sanders+24 give log R2 as linear in metallicity, so
    composing with a Z(SFR) relation close to linear leaves it straight. The
    calibration data already sum the 3726/3729 pair, so no extra factor is
    applied here -- unlike R3, which is the 5007 line alone. Same z-clipping
    requirement as r3_direct.
    """
    return b0 + b1 * (logsfr - R3R2_SFR_PIV) + b2 * (z - R3R2_Z_PIV)


# Calibration validity: the fit spans z = 3.8-8.9 and logSFR = -1.5..2.5 for the
# flag==1 sample. Beyond z ~ 9 the b2 term is EXTRAPOLATED and is the dominant
# model uncertainty on [OII] (0.2 dex at z=8 vs the metallicity route, growing).
#
# R3R2_ZRANGE and R3R2_SFRRANGE are IMPORTED FROM config at the top of this
# module. They used to be re-assigned HERE as well, shadowing the import with
# equal values -- so a change in config would silently not reach any consumer
# that imported them from model. The duplicate assignment was removed
# 2026-08-24; do not add it back.