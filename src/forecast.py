"""Line luminosities and scatter for the zeus21/oLIMpus forecast.

Notebooks 07 and 09 both need the mapping from parameters to line luminosity.
Defining it twice is how a model paper and a forecast paper come to disagree
about what model is being forecast.

Everything here is a pure function of a parameter dict: no zeus21 object is
built, no chain is read. The notebooks supply the parameters.

CONVENTIONS, matching config.py: the Halpha pivot LOGSFR_PIV_HA and the dust
pivot LOGSFR_PIV_DUST are both 1.0, the ratio pivot LOGSFR_PIV_RATIO = 0.6.
Always read them from config, never write the numbers here.

THREE INDEPENDENT REDSHIFT FREEZES, not interchangeable. oLIMpus evaluates this
model over the full zeus21 grid, to z ~ 35, so every redshift trend must be safe
far outside the window it was fitted in. Each freezes at the last redshift ITS
OWN data reach:

  dust      z_dust_max()   last z_eff of the Halpha LF. Extrapolating r_dust
                           produces a spurious redshift trend in the predicted
                           [OIII] luminosity function.
  ratios    Z_RATIO_MAX    last z of the Nakajima+23 calibration. Continuing b2
                           to z ~ 35 would drop R2 by four decades.
  decrement z_dec_max()    last z of the Sandles+24 sample.

`make_logL_of` and `sigma_line_dex` apply all three. `figures.py` deliberately
does NOT freeze the dust, because the appendix figure exists to display that
extrapolation; the difference is explicit in `model.A_Ha(freeze_z=...)` rather
than implicit in two separate functions.
"""
import numpy as np
from scipy.special import erf

import config as C
from . import model as mz
from . import ratios as R

RIX = {n: i for i, n in enumerate(R.PAR_NAMES)}

LAM = C.LAM
LOG_LSUN_ERG = np.log10(3.826e33)

# All three freeze points are DEFINED IN config.py and only forwarded here, so a
# reader looking for any of them finds all three in one place.
Z_RATIO_MAX = C.Z_RATIO_MAX
z_dust_max = C.z_dust_max
z_dec_max = C.z_dec_max
z_uvlf_max = C.z_uvlf_max


def A_Ha(th, logsfr, z, freeze_z='data'):
    """Attenuation in magnitudes, floored at zero, frozen in z above the data.
    Thin wrapper over model.A_Ha so the freeze is visible at the call site.
    A run with the law TIED to A_UV (th['aha_tie'], paper App. C) has no A1, q,
    r: its law is model.tied_A_Ha, frozen above the data the same way."""
    if th.get('aha_tie'):
        return mz.tied_A_Ha(_z_frozen(z, freeze_z), logsfr, th['aha_tie'])[0]
    return mz.A_Ha(z, logsfr, th['A1_dust'], th['q_dust'], th['r_dust'],
                   freeze_z=_resolve_freeze(freeze_z))


def _z_frozen(z, freeze_z):
    """z held at the freeze point of _resolve_freeze, for the tied law."""
    fz = _resolve_freeze(freeze_z)
    return np.asarray(z, dtype=float) if fz is None else np.minimum(np.asarray(z, dtype=float), fz)


def _q_local(th, logsfr, z, freeze_z):
    """dA_Ha/dlogSFR: q for the fitted law, the local slope for the tied one."""
    if th.get('aha_tie'):
        return mz.tied_A_Ha(_z_frozen(z, freeze_z), logsfr, th['aha_tie'])[1]
    return th['q_dust']


def sigma_MUV_of(th, z):
    """sigma_MUV AT REDSHIFT z, through the same function the likelihood uses.

    `th` must carry the sigma(z) model and its parameter, both asserted rather
    than defaulted: a missing key would silently reinstate a redshift-independent
    scatter, while the headline result of the model paper is that the scatter
    grows with redshift. SPHEREx reaches z = 9.3 (Hbeta), 9.0 ([OIII]) and 12.4
    ([OII]), well into the regime where that matters.
    """
    assert 'sigma_z_model' in th, (
        "th must carry 'sigma_z_model' ('acc' or 'broken'). It is a property of "
        'the RUN, recorded in its manifest, and defaulting it would silently '
        'evaluate one model with the other one\'s parameter.')
    if th['sigma_z_model'] == 'acc':
        assert 'sigma_acc' in th, "th must carry 'sigma_acc' under model 'acc'"
        return mz.sigma_MUV_of_z(z, th['sigma_MUV'], model='acc',
                                 sigma_acc=th['sigma_acc'],
                                 index=th.get('sigma_acc_index',
                                              C.SIGMA_ACC_INDEX),
                                 z_freeze=C.z_uvlf_max())
    assert 'dsigma_MUV_dz' in th and 'sigma_break' in th, (
        "th must carry 'dsigma_MUV_dz' and 'sigma_break' (0.0 and 0.0 for a run "
        "that did not sample the slope). Defaulting them would silently restore "
        "a redshift-independent scatter.")
    return mz.sigma_MUV_of_z(z, th['sigma_MUV'], th['dsigma_MUV_dz'],
                             th['sigma_break'], z_freeze=C.z_uvlf_max())


def _att_ratio(th, line):
    """C.att_ratio with a message that says how to fix a missing n_att.

    ASSERTS rather than falling back. n_att is PINNED, not sampled, in a
    fix_natt run, so a theta built from the chain columns alone
    ({n: run.med(n) for n in run.cols}) will not contain it. Substituting
    C.NATT_FIXED silently would also fire for a run that DID sample n_att if
    anything else went wrong, and would then evaluate the forecast at a curve
    the chain never used. figures.th_of() resolves it correctly via run.pinned.
    """
    assert 'n_att' in th, (
        "th must carry 'n_att'. Under Flags.fix_natt it is pinned rather than "
        "sampled, so it is absent from run.cols: build theta with "
        "figures.th_of(run, z, row), or add `theta.update(run.pinned)`.")
    return C.att_ratio(line, th['n_att'])


def _p_eff(th, line, rr, logsfr, x_dust, z, freeze_z='data'):
    """d log10 L_line / d log10 SFR, the FULL derivative of the mean relation:

        p_eff = p_Ha + (local slope of log R_line) - 0.4 q r_ell 1[A > 0]

    Three things are easy to get wrong and are handled once, here.
      * The ratio term. For [OIII] the local slope is a1 + 2 aq u, not a1: the
        quadratic makes it depend on SFR. For [OII] it is b1. For the Balmer
        lines there is no ratio and the term is zero.
      * The attenuation ratio r_ell multiplies the dust bend, because a line
        other than Halpha bends through ITS OWN attenuation.
      * The switch-on. A = max(0, X) is not differentiable there, so the
        DERIVATIVE dlogL/dlogSFR genuinely jumps by 0.4 q r_ell. Using that jump
        as a hard step inside sigma_line_dex is what is NOT legitimate, and the
        smoothing below is why.
    """
    # if/elif, not a dict: a dict literal evaluates EVERY branch, so the Balmer
    # lines -- which need no ratio -- would still require a draws row. Halpha
    # and Hbeta are callable with rr=None, which is what lets figures.py route
    # its Halpha luminosity function through this one function.
    if line in ('Ha', 'Hb'):
        add = 0.
    else:
        # The ratio is HELD at the edge of R3R2_SFRRANGE outside it (see
        # make_logL_of), so its slope there is ZERO, not the slope of the
        # extrapolated polynomial. It never fires at the points the paper quotes.
        s_in = np.asarray(logsfr, dtype=float)
        s_r = np.clip(s_in, *C.R3R2_SFRRANGE)
        inside = (s_r == s_in)
        if line in ('OIII', 'OIII5007'):
            add = mz.dr3_dlogsfr(s_r, rr[RIX['a1']], rr[RIX['aq']]) * inside
        elif line == 'OII':
            add = rr[RIX['b1']] * inside
        else:
            raise ValueError(f'unknown line {line!r}')
    rat = _att_ratio(th, line)
    # SMOOTH indicator, not 1[X > 0].
    #
    # sigma_line_dex is a FIRST-ORDER propagation, sigma_logL =
    # |dlogL/dlogSFR| sigma_logSFR, which is valid only where the derivative is
    # roughly constant across the scatter. At the switch-on it changes by
    # 0.4 q r_ell over ZERO width while sigma_logSFR is 0.3-0.5 dex, so the
    # galaxies contributing at any mass near it STRADDLE it. A hard step would
    # put a discontinuity into sigma_ell and, through the log-normal boost
    # exp[(ln10 sigma)^2/2], into the MEAN luminosity: 0.09 dex at z = 5 and
    # 0.20 dex at z = 9, a visible step in dndot_ion/dlogMh.
    #
    # P(X > 0) -- the probability that a galaxy at this halo mass is above the
    # switch-on -- is the expectation a step would approximate. It is smooth, and
    # reduces to the step as the scatter goes to zero. The
    # scale is the dispersion of X itself: the SFR scatter propagated through q,
    # in quadrature with the intrinsic scatter of A.
    #
    # On the integrated emissivity the two differ by only 0.0003 dex at z = 5 and
    # 0.0058 at z = 9, but a discontinuous mean luminosity is wrong.
    # the SFR scatter itself follows the UV at every z (paper App. D), so
    # the dispersion of X uses sigma_MUV(z), not a frozen value
    q = _q_local(th, logsfr, z, freeze_z)       # q, or the tied law's local slope
    s_X = np.hypot(q * sigma_MUV_of(th, z) / 2.5, th['sigma_A'])
    frac = 0.5 * (1. + erf(x_dust / (s_X * np.sqrt(2.))))
    return th['p_Ha'] + add - 0.4 * q * rat * frac



def _sigma_int(line, rr):
    """Intrinsic scatter of the line ratio. Zero for the Balmer lines, and
    evaluated lazily so they need no draws row."""
    if line in ('Ha', 'Hb'):
        return 0.
    if line in ('OIII', 'OIII5007'):
        return rr[RIX['sigma_int_R3']]
    if line == 'OII':
        return rr[RIX['sigma_int_R2']]
    raise ValueError(f'unknown line {line!r}')

def _resolve_freeze(freeze_z):
    """Turn the freeze_z argument into a number or None.

        'data'  -> z_dust_max(), the last redshift the Halpha LF reaches
        None    -> no freeze; the trend is extrapolated
        float   -> that redshift

    An explicit three-way choice rather than a bare default, because the two live
    call sites want OPPOSITE things: the forecast must freeze, and the appendix
    figure must not, since it exists to display the extrapolation and then show
    it flattening when r_dust is set to zero.
    """
    if freeze_z == 'data':
        return z_dust_max()
    return freeze_z

def _z_scatter(z, freeze_z):
    """The redshift capped at the last Halpha-LF redshift (or not capped, for
    freeze_z = None): where the part of the line scatter that only the Halpha
    data measure is evaluated (paper App. D)."""
    fz = _resolve_freeze(freeze_z)
    z = np.asarray(z, dtype=float)
    return z if fz is None else np.minimum(z, fz)


def _sfr_scatter_dex(th, z, freeze_z, excess='frozen'):
    """f_Ha-amplified SFR scatter of the lines [dex], the factor that multiplies
    p_eff in sigma_line_dex (paper App. D, option ii):

        sigma^2 = sigma_s(z)^2 + (f_Ha^2 - 1) sigma_s(z_f)^2,  sigma_s = sigma_MUV / 2.5,

    with z_f = min(z, last Halpha-LF redshift). At and below that redshift it is
    f_Ha sigma_s(z), exactly the fitted model. Above it, the part the lines SHARE
    with the UV keeps following sigma_s(z), which the UV LF measures to z = 12.5,
    and only the EXCESS f_Ha^2 - 1, which the Halpha data alone measure, is held.
    Freezing all of it would leave Halpha LESS scattered than the UV at high z,
    although it traces star formation on the shorter timescale; letting f_Ha
    multiply sigma_s(z) would extrapolate the excess beyond the data.

    excess = 'grows' is that last extrapolation, f_Ha sigma_s(z) at every z: the
    SENSITIVITY test of App. D and Sec. VII B, never the baseline."""
    assert excess in ('frozen', 'grows'), excess
    s = sigma_MUV_of(th, z) / 2.5
    if excess == 'grows':
        return th['f_Ha'] * s
    s_f = sigma_MUV_of(th, _z_scatter(z, freeze_z)) / 2.5
    return np.sqrt(s**2 + (th['f_Ha']**2 - 1.) * s_f**2)

def _x_dust(th, logsfr, z, freeze_z='data'):
    """The PRE-FLOOR dust argument. Needed separately from A_Ha because the
    truncated scatter and the p_eff indicator both depend on the sign of X, not
    on max(0, X). The tied law is >= 0 everywhere: it is its own argument."""
    if th.get('aha_tie'):
        return A_Ha(th, logsfr, z, freeze_z)
    fz = _resolve_freeze(freeze_z)
    z_d = (np.asarray(z, dtype=float) if fz is None
           else np.minimum(np.asarray(z, dtype=float), fz))
    return (th['A1_dust'] + th['q_dust'] * (np.asarray(logsfr)
                                            - C.LOGSFR_PIV_DUST)
            + th['r_dust'] * (z_d - C.Z_PIV))


def make_logL_of(th, rr, freeze_z='data'):
    """Return logL_of(line, log10 SFR, z) -> observed log10 L in SOLAR units.

    freeze_z is passed through to the DUST term only: 'data' freezes it at the
    last redshift the Halpha LF reaches, which is what the forecast must do;
    None leaves it unfrozen, which is what the appendix figures want. The ratio
    and decrement clips are properties of their own calibrations and always
    apply.
    """
    def logL_of(line, log10_dotM, z):
        s = np.asarray(log10_dotM, dtype=float)
        z_r = np.clip(np.asarray(z, dtype=float), C.R3R2_ZRANGE[0], Z_RATIO_MAX)
        z_d = np.minimum(np.asarray(z, dtype=float), z_dec_max())
        A = A_Ha(th, s, z, freeze_z)
        logLHa_obs = (mz.KAPPA_FID_LOG + th['dkappa'] + C.LOGSFR_PIV_HA
                      + th['p_Ha'] * (s - C.LOGSFR_PIV_HA) - 0.4 * A)
        if line == 'Ha':
            return logLHa_obs - LOG_LSUN_ERG
        # Intrinsic decrement: Case B plus the fitted trend, frozen at the
        # DECREMENT sample's own redshift limit.
        R0 = mz.CASE_B_DECREMENT + th['beta1'] * (z_d - C.Z_PIV)
        logLHb_int = logLHa_obs + 0.4 * A - np.log10(R0)
        rat = _att_ratio(th, line)
        if line == 'Hb':
            return logLHb_int - 0.4 * A * rat - LOG_LSUN_ERG
        # THE SFR CLIP, symmetric with the z clip above. oLIMpus integrates this
        # closure over the whole halo mass table, where logSFR runs far below the
        # range the ratios were fitted over -- and log R3 carries a QUADRATIC
        # term, so an extrapolation there does not merely drift, it accelerates:
        # a single draw with |aq| ~ 0.1 gives 2 dex at logSFR = -4. Holding
        # R3/R2 at the edge value is the same conservative choice made for the
        # three redshift trends. _p_eff carries the matching indicator so the
        # slope is zero where the ratio is held.
        s_r = np.clip(s, *C.R3R2_SFRRANGE)
        if line in ('OIII', 'OIII5007'):
            logR = mz.r3_direct(s_r, z_r, rr[RIX['a0']], rr[RIX['a1']],
                                rr[RIX['a2']], rr[RIX['aq']])
        elif line == 'OII':
            logR = mz.r2_direct(s_r, z_r, rr[RIX['b0']], rr[RIX['b1']],
                                rr[RIX['b2']])
        else:
            raise ValueError(f'unknown line {line!r}')
        return logLHb_int + logR - 0.4 * A * rat - LOG_LSUN_ERG
    return logL_of


def sigma_line_dex(th, line, rr, logsfr=1.0, z=5.3, freeze_z='data', excess='frozen'):
    """Scatter in log10 L at fixed halo mass, in dex:

        sigma_ell^2 = (f_Ha p_eff sigma_MUV(z) / 2.5)^2
                    + (0.4 r_ell sd(A))^2
                    + sigma_int_ell^2

    f_Ha multiplies the STANDARD DEVIATION, so the variance carries f_Ha^2. That
    is the convention every chain was sampled with.

    sd(A) is the dispersion of A = max(0, X), a Gaussian truncated at zero -- not
    sigma_A. VECTORISED IN z, which is what oLIMpus needs to apply a
    redshift-dependent sigma_LMh on its own grid.
    """
    x = _x_dust(th, logsfr, z, freeze_z)
    p_eff = _p_eff(th, line, rr, logsfr, x, z, freeze_z)
    rat = _att_ratio(th, line)
    # f_Ha sigma_s(z) as fitted; above the Halpha data only the excess is held
    sfr_term = p_eff * _sfr_scatter_dex(th, z, freeze_z, excess)
    dust_term = 0.4 * rat * mz.sd_A_trunc(x, th['sigma_A'])
    return np.sqrt(sfr_term**2 + dust_term**2 + _sigma_int(line, rr)**2)


def sigma_LMh_dex_of_z(th, line, rr, logsfr=1.0, freeze_z='data'):
    """A CALLABLE z -> sigma_line_dex(z) [dex], for oLIMpus Line_Parameters.

    Used only as the comparison in S1 (a scatter fixed at one SFR against the
    per-halo one); the forecast uses sigma_LMh_dex_of_zsfr. Native oLIMpus takes
    the scatter of ln L at fixed halo mass as a SINGLE number per line, applied at
    every redshift. Ours is not constant: sigma_MUV(z) grows
    with redshift while the dust term SHRINKS wherever r_dust < 0, up to the dust
    freeze. The two compete, so the redshift dependence is not monotonic and not
    the same for every line.

    logsfr is a FIXED evaluation point, so the SFR dependence of the scatter
    (through p_eff and the dust switch) is not propagated here.
    """
    def f(z):
        return sigma_line_dex(th, line, rr, logsfr=logsfr, z=z,
                              freeze_z=freeze_z)
    return f

def sigma_LMh_dex_of_zsfr(th, line, rr, freeze_z='data', excess='frozen'):
    """A CALLABLE (z, log10 SFR) -> sigma_line_dex [dex], for oLIMpus
    Line_Parameters.sigma_LMh_dex_of_zsfr: the scatter of each halo at its own
    SFR, i.e. exactly the scatter the likelihood constrains."""
    def f(z, logsfr):
        return sigma_line_dex(th, line, rr, logsfr=logsfr, z=z, freeze_z=freeze_z, excess=excess)
    return f

def cov_ln_pair(th, l1, l2, rr, logsfr=1.0, z=5.3, freeze_z='data', excess='frozen'):
    """Covariance of ln L between two lines, for the cross-spectrum.

    Three sources correlate them: the shared star-formation stochasticity, the
    shared attenuation, and the intrinsic correlation rho between R3 and R2. rho
    is consistent with zero in our fit, so the third term nearly vanishes -- but
    its posterior WIDTH should be propagated as a systematic rather than the term
    dropped.

    CONSISTENT WITH sigma_line_dex ON THE DIAGONAL, which a convention test
    asserts: cov_ln_pair(L, L) must equal sigma_line_dex(L)^2 ln10^2.
    """
    x = _x_dust(th, logsfr, z, freeze_z)
    ln10 = np.log(10.)
    # fully correlated SFR term: p_eff(l1) p_eff(l2) times the SAME
    # f_Ha-amplified SFR variance as sigma_line_dex, so the diagonal matches it
    sfr_term = (_p_eff(th, l1, rr, logsfr, x, z, freeze_z) * _p_eff(th, l2, rr, logsfr, x, z, freeze_z)
                * _sfr_scatter_dex(th, z, freeze_z, excess)**2)
    r1, r2 = _att_ratio(th, l1), _att_ratio(th, l2)
    dust_term = 0.16 * r1 * r2 * mz.sd_A_trunc(x, th['sigma_A'])**2
    oxy = {'OIII', 'OIII5007', 'OII'}
    if l1 == l2:
        int_term = _sigma_int(l1, rr)**2
    elif l1 in oxy and l2 in oxy:
        int_term = (rr[RIX['rho']] * rr[RIX['sigma_int_R3']]
                    * rr[RIX['sigma_int_R2']])
    else:
        int_term = 0.
    return (sfr_term + dust_term + int_term) * ln10**2


def cov_ln_pair_of_z(th, l1, l2, rr, logsfr=1.0, freeze_z='data'):
    """A CALLABLE z -> cov_ln_pair(z), for oLIMpus's cov_ln_cross. The cross shot
    noise carries exp(Cov(ln L1, ln L2)), which inherits the same redshift growth
    through sigma_MUV(z) as the diagonal does."""
    def f(z):
        return cov_ln_pair(th, l1, l2, rr, logsfr=logsfr, z=z,
                           freeze_z=freeze_z)
    return f