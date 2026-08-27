"""Line luminosities and scatter for the zeus21/oLIMpus forecast.

WHY THIS MODULE EXISTS. Notebooks 07 and 09 both need the mapping from
parameters to line luminosity. Defining it twice is how the model paper and the
forecast paper come to disagree about what model is being forecast, and having
09 execute 07 to obtain it is worse: it reruns every figure to get four
functions, and couples the two notebooks so that neither can be edited safely.

Everything here is a pure function of a parameter dict. No zeus21 object is
built, no chain is read. The notebooks supply the parameters; zeus21 and
oLIMpus supply the physics.

CONVENTION, matching config.py:
  the dust pivot is LOGSFR_PIV_DUST = 1.0, the Halpha pivot LOGSFR_PIV_HA = 0.2,
  and the ratio pivot LOGSFR_PIV_RATIO = 0.6. They are different on purpose.

THREE INDEPENDENT REDSHIFT FREEZES, and they are NOT interchangeable. oLIMpus
evaluates this model over the full zeus21 grid, to z ~ 35, so every redshift
trend must be safe far outside the window it was fitted in. Each is frozen at
the last redshift ITS OWN data reach:

  dust      z_dust_max()   last z_eff of the Halpha LF. Extrapolating r_dust
                           produced a spurious redshift trend in the predicted
                           [OIII] luminosity function (paper App. D).
  ratios    Z_RATIO_MAX    last z of the Nakajima+23 calibration. Continuing b2
                           to z ~ 35 would drop R2 by four decades.
  decrement z_dec_max()    last z of the Sandles+24 sample. beta1 was
                           previously frozen at the RATIO ceiling instead, which
                           is a different sector's data range and about two
                           units of redshift too far.

`make_logL_of` and `sigma_line_dex` both apply them. `figures.py` deliberately
does NOT freeze the dust, because the appendix figure exists to display the
extrapolation; that difference is now explicit in `model.A_Ha(freeze_z=...)`
rather than implicit in two separate functions.
"""
import numpy as np

import config as C
from . import model as mz
from . import ratios as R

RIX = {n: i for i, n in enumerate(R.PAR_NAMES)}

# ONE wavelength table, in config. This module used to carry its own LAM with
# [OIII] at 5006.84 while figures.tab_derived carried another at 5007. and the
# convention tests a third; see config.LAM.
LAM = C.LAM
LOG_LSUN_ERG = np.log10(3.826e33)

# All three freeze points are DEFINED IN config.py and only forwarded here, so
# that a reader looking for any of them finds all three in the same place. The
# forwarding exists because the call sites below read better with a local name.
Z_RATIO_MAX = C.Z_RATIO_MAX
z_dust_max = C.z_dust_max
z_dec_max = C.z_dec_max
z_uvlf_max = C.z_uvlf_max

def A_Ha(th, logsfr, z, freeze_z='data'):
    """Attenuation in magnitudes, floored at zero, frozen in z above the data.

    Thin wrapper over model.A_Ha so that there is one implementation of the
    attenuation law and this module's freeze is visible at the call site.
    See _resolve_freeze for the freeze_z convention.
    """
    return mz.A_Ha(z, logsfr, th['A1_dust'], th['q_dust'], th['r_dust'],
                   freeze_z=_resolve_freeze(freeze_z))


def sigma_MUV_of(th, z):
    """sigma_MUV AT REDSHIFT z, through the same function the likelihood uses.

    This module previously read th['sigma_MUV'] directly, i.e. the value
    sampled at the pivot, and used z only for the dust term -- so the forecast's
    line scatter did not grow with redshift at all, while the headline result of
    the model paper is that it grows by ~0.22 per unit z above z = 8. SPHEREx
    reaches z = 9.3 (Hbeta), 9.0 ([OIII]) and 12.4 ([OII]), well into the regime
    where that matters.

    `th` must therefore carry `dsigma_MUV_dz` and `sigma_break` whenever the run
    it came from sampled them. Both are asserted rather than defaulted: a
    missing key here would silently reinstate the flat-sigma behaviour, which is
    the bug this function exists to remove.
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


def _p_eff(th, line, rr, logsfr, x_dust):
    """d log10 L_line / d log10 SFR, the FULL derivative of the mean relation.

        p_eff = p_Ha + (local slope of log R_line) - 0.4 q r_ell * 1[A > 0]

    Three things are easy to get wrong and are handled once, here.

      * The ratio term. For [OIII] the local slope is a1 + 2 aq u, not a1: the
        quadratic makes it depend on SFR. For [OII] it is b1. For Halpha and
        Hbeta there is no ratio and the term is zero. Both documents now write
        the full term; this note used to say they did not, and it was stale.
      * The attenuation ratio r_ell multiplies the dust bend, because the mean
        relation of a line other than Halpha bends through ITS OWN attenuation.
      * The indicator. A = max(0, X) is not differentiable at the switch-on, and
        below it the mean relation does not bend at all, so p_eff jumps by
        0.4 q r_ell there. That discontinuity is a property of the floored dust
        law, not an approximation.
    """
    # if/elif, not a dict: a dict literal evaluates EVERY branch, so the
    # Balmer lines -- which need no ratio at all -- would still require a draws
    # row. Halpha and Hbeta are now callable with rr=None, which is what lets
    # src/figures.py route its Halpha luminosity function through this one
    # function instead of writing the slope out again.
    if line in ('Ha', 'Hb'):
        add = 0.
    else:
        # The ratio is HELD at the edge of R3R2_SFRRANGE outside it (see
        # make_logL_of), so its slope there is ZERO -- not the slope of the
        # extrapolated polynomial. Writing the indicator out keeps p_eff the
        # exact derivative of the mean relation that make_logL_of evaluates.
        # It never fires at the points the paper quotes (logSFR = 0.5-1.5).
        s_in = np.asarray(logsfr, dtype=float)
        s_r = np.clip(s_in, *C.R3R2_SFRRANGE)
        inside = (s_r == s_in)
        if line in ('OIII', 'OIII5007'):
            add = mz.dr3_dlogsfr(s_r, rr[RIX['a1']], rr[RIX['aq']]) * inside
        elif line == 'OII':
            add = rr[RIX['b1']] * inside
        else:
            raise ValueError(f'unknown line {line!r}')
    rat = C.att_ratio(line, th['n_att'])
    return th['p_Ha'] + add - 0.4 * th['q_dust'] * rat * (x_dust > 0.)


def _sigma_int(line, rr):
    """Intrinsic scatter of the line ratio. Zero for the Balmer lines, which
    carry no ratio -- and evaluated lazily so they need no draws row."""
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

    An explicit three-way choice rather than a bare default, because the two
    live call sites want OPPOSITE things and used to express that by being two
    different functions: the forecast must freeze, and the appendix figure must
    not, since it exists to display the extrapolation and then show it
    flattening when r_dust is set to zero.
    """
    if freeze_z == 'data':
        return z_dust_max()
    return freeze_z


def _x_dust(th, logsfr, z, freeze_z='data'):
    """The PRE-FLOOR dust argument. Needed separately from A_Ha because the
    truncated scatter and the p_eff indicator both depend on the sign of X, not
    on max(0, X)."""
    fz = _resolve_freeze(freeze_z)
    z_d = (np.asarray(z, dtype=float) if fz is None
           else np.minimum(np.asarray(z, dtype=float), fz))
    return (th['A1_dust'] + th['q_dust'] * (np.asarray(logsfr)
                                            - C.LOGSFR_PIV_DUST)
            + th['r_dust'] * (z_d - C.Z_PIV))


def make_logL_of(th, rr, freeze_z='data'):
    """Return logL_of(line, log10 SFR, z) -> observed log10 L in SOLAR units.

    freeze_z is passed through to the DUST term only (see _resolve_freeze):
    'data' freezes it at the last redshift the Halpha LF reaches, which is what
    the forecast must do; None leaves it unfrozen, which is what the appendix
    figures want, since they exist to display that extrapolation. The ratio and
    decrement clips are properties of their own calibrations and always apply.
    It is an argument rather than two functions because two functions is how
    src/figures.py came to carry a second, slightly different copy of this.
    """
    def logL_of(line, log10_dotM, z):
        s = np.asarray(log10_dotM, dtype=float)
        # np.clip keeps arrays as arrays: this was float(np.clip(...)), which
        # raised on a vector z rather than clipping it.
        z_r = np.clip(np.asarray(z, dtype=float), C.R3R2_ZRANGE[0], Z_RATIO_MAX)
        z_d = np.minimum(np.asarray(z, dtype=float), z_dec_max())
        A = A_Ha(th, s, z, freeze_z)
        logLHa_obs = (mz.KAPPA_FID_LOG + th['dkappa'] + C.LOGSFR_PIV_HA
                      + th['p_Ha'] * (s - C.LOGSFR_PIV_HA) - 0.4 * A)
        if line == 'Ha':
            return logLHa_obs - LOG_LSUN_ERG
        # Intrinsic decrement: Case B plus the fitted trend, frozen at the
        # DECREMENT sample's own redshift limit. It used to be frozen at the
        # ratio limit (8.9) and then clipped to [2.7, 3.05]; the clip was an
        # undocumented model ingredient and the freeze was the wrong sector's.
        R0 = mz.CASE_B_DECREMENT + th['beta1'] * (z_d - C.Z_PIV)
        logLHb_int = logLHa_obs + 0.4 * A - np.log10(R0)
        rat = C.att_ratio(line, th['n_att'])
        if line == 'Hb':
            return logLHb_int - 0.4 * A * rat - LOG_LSUN_ERG
        # THE SFR CLIP, symmetric with the z clip above. oLIMpus integrates this
        # closure over the whole halo mass table, where logSFR runs far below
        # the range the ratios were fitted over -- and log R3 carries a
        # QUADRATIC term, so an extrapolation there does not merely drift, it
        # accelerates. At the posterior median aq = -0.006 and the effect is
        # -0.14 dex at logSFR = -4, but a single draw with |aq| ~ 0.1 gives
        # 2 dex, which is what the 50-draw calibration bands sample. Holding
        # R3/R2 at the edge value is the same conservative choice made for the
        # three redshift trends: keep the last calibrated value, do not
        # continue a trend nothing supports. _p_eff carries the matching
        # indicator so the slope is zero where the ratio is held.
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


def sigma_line_dex(th, line, rr, logsfr=1.0, z=5.3, freeze_z='data'):
    """Scatter in log10 L at fixed halo mass, in dex (paper Eq. for sigma_ell).

        sigma_ell^2 = (f_Ha p_eff sigma_MUV(z) / 2.5)^2
                    + (0.4 r_ell sd(A))^2
                    + sigma_int_ell^2

    f_Ha multiplies the STANDARD DEVIATION, so the variance carries f_Ha^2.
    That is the convention every chain was sampled with.

    sd(A) is the dispersion of A = max(0, X), a Gaussian truncated at zero --
    not sigma_A. It tends to sigma_A well above the switch-on, equals
    0.584 sigma_A at it, and falls to zero below, where the model says every
    galaxy is dust-free.

    VECTORISED IN z. The float() cast is gone: a scalar z still returns a
    np.float64 (so `f'{s:.3f}'` and float(s) both work), and an array z returns
    an array, which is what oLIMpus needs to apply a redshift-dependent
    sigma_LMh on its own grid. See sigma_LMh_dex_of_z below.
    """
    x = _x_dust(th, logsfr, z, freeze_z)
    p_eff = _p_eff(th, line, rr, logsfr, x)
    rat = C.att_ratio(line, th['n_att'])
    sfr_term = th['f_Ha'] * p_eff * sigma_MUV_of(th, z) / 2.5
    dust_term = 0.4 * rat * mz.sd_A_trunc(x, th['sigma_A'])
    return np.sqrt(sfr_term**2 + dust_term**2 + _sigma_int(line, rr)**2)


def sigma_LMh_dex_of_z(th, line, rr, logsfr=1.0, freeze_z='data'):
    """A CALLABLE z -> sigma_line_dex(z) [dex], for oLIMpus Line_Parameters.

    oLIMpus took the scatter of ln L at fixed halo mass as a SINGLE number per
    line, applied at every redshift. Ours is not constant: sigma_MUV(z) grows
    above the break, while the dust term SHRINKS with z wherever r_dust < 0 --
    up to the dust freeze, above which it stops changing. The two compete, so
    the redshift dependence is not monotonic and is not the same for every line;
    the notebook prints it rather than this docstring asserting a number.
    SPHEREx reaches z = 9.3 (Hbeta), 9.0 ([OIII]) and 12.4 ([OII]), so a scalar
    evaluated at the calibration redshift is wrong over most of the window.
    Hand this to Line_Parameters(sigma_LMh_dex_of_z=...); the oLIMpus side of
    the change is in apply_olimpus_patch.py.

    logsfr stays a FIXED evaluation point, and that is an approximation, not an
    oversight: the scatter also depends on SFR through p_eff and the dust
    switch, and oLIMpus carries no mass-dependent scatter, so that part cannot
    be propagated. It must be stated in the forecast paper rather than hidden.
    """
    def f(z):
        return sigma_line_dex(th, line, rr, logsfr=logsfr, z=z,
                              freeze_z=freeze_z)
    return f


def cov_ln_pair(th, l1, l2, rr, logsfr=1.0, z=5.3, freeze_z='data'):
    """Covariance of ln L between two lines, for the cross-spectrum.

    Three sources correlate them: the shared star-formation stochasticity, the
    shared attenuation, and the intrinsic correlation rho between R3 and R2.
    rho is consistent with zero in our fit, so the third term nearly vanishes --
    but its posterior WIDTH should be propagated as a systematic rather than
    the term dropped.

    CONSISTENT WITH sigma_line_dex ON THE DIAGONAL. This function previously
    omitted the intrinsic scatter entirely -- rho_term fired only for l1 != l2 --
    so cov_ln_pair(L, L) was short of sigma_line_dex(L)^2 ln10^2 by
    sigma_int_L^2 ln10^2, which for [OIII] is the largest non-dust term. The
    diagonal is now the same quantity computed the same way, and
    tests/test_likelihood.py asserts it.
    """
    x = _x_dust(th, logsfr, z, freeze_z)
    ln10 = np.log(10.)
    sfr_term = 1.
    for L in (l1, l2):
        sfr_term = sfr_term * (th['f_Ha'] * _p_eff(th, L, rr, logsfr, x)
                               * sigma_MUV_of(th, z) / 2.5)
    r1 = C.att_ratio(l1, th['n_att'])
    r2 = C.att_ratio(l2, th['n_att'])
    dust_term = 0.16 * r1 * r2 * mz.sd_A_trunc(x, th['sigma_A'])**2
    oxy = {'OIII', 'OIII5007', 'OII'}
    if l1 == l2:
        int_term = _sigma_int(l1, rr)**2
    elif l1 in oxy and l2 in oxy:
        int_term = (rr[RIX['rho']] * rr[RIX['sigma_int_R3']]
                    * rr[RIX['sigma_int_R2']])
    else:
        int_term = 0.
    # no float() cast, for the same reason as sigma_line_dex: oLIMpus applies
    # cov_ln inside an integrand evaluated on the (nz, nM) grid, so a vector z
    # must come back as a vector.
    return (sfr_term + dust_term + int_term) * ln10**2


def cov_ln_pair_of_z(th, l1, l2, rr, logsfr=1.0, freeze_z='data'):
    """A CALLABLE z -> cov_ln_pair(z), for oLIMpus's cov_ln_cross.

    The counterpart of sigma_LMh_dex_of_z: the cross shot noise carries
    exp(Cov(ln L1, ln L2)), and that covariance inherits the same redshift
    growth through sigma_MUV(z) as the diagonal does."""
    def f(z):
        return cov_ln_pair(th, l1, l2, rr, logsfr=logsfr, z=z,
                           freeze_z=freeze_z)
    return f