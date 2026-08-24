"""Line luminosities and scatter for the zeus21/oLIMpus forecast.

WHY THIS MODULE EXISTS. Notebooks 07 and 09 both need the mapping from
parameters to line luminosity. Defining it twice is how the model paper and the
forecast paper come to disagree about what model is being forecast, and having
09 execute 07 to obtain it is worse: it reruns every figure to get four
functions, and couples the two notebooks so that neither can be edited safely.

Everything here is a pure function of a parameter dict. No zeus21 object is
built, no chain is read, nothing is cached. The notebooks supply the parameters;
zeus21 and oLIMpus supply the physics.

CONVENTION, matching config.py:
  the dust pivot is LOGSFR_PIV_DUST = 1.0, the Halpha pivot LOGSFR_PIV_HA = 0.2,
  and the ratio pivot LOGSFR_PIV_RATIO = 0.6. They are different on purpose.
"""
import numpy as np

import config as C
from . import model as mz
from . import figures as F
from . import ratios as R

RIX = {n: i for i, n in enumerate(R.PAR_NAMES)}

LAM = {'Ha': 6562.8, 'Hb': 4861.35, 'OIII': 5006.84, 'OIII5007': 5006.84,
       'OII': 3727.29}
LOG_LSUN_ERG = np.log10(3.826e33)

# The last redshift each sector's data constrain. Above these the corresponding
# trend is FROZEN, not continued: extrapolating the dust redshift slope produces
# a spurious trend in the predicted [OIII] luminosity function (paper App. D),
# and continuing the [OII] redshift slope to the end of the zeus21 grid at
# z ~ 35 would drop R2 by four decades.
Z_DUST_MAX = 6.3
Z_RATIO_MAX = 8.9


def A_Ha(th, logsfr, z):
    """Attenuation in magnitudes, floored at zero, frozen in z above the data."""
    z_d = np.minimum(np.asarray(z, dtype=float), Z_DUST_MAX)
    return np.maximum(0., th['A1_dust']
                      + th['q_dust'] * (np.asarray(logsfr) - C.LOGSFR_PIV_DUST)
                      + th['r_dust'] * (z_d - C.Z_PIV))


def make_logL_of(th, rr):
    """Return logL_of(line, log10 SFR, z) -> observed log10 L in SOLAR units.

    oLIMpus evaluates this over the FULL zeus21 grid, to z ~ 35, so every
    redshift dependence must be safe far outside the window it was fitted in.
    """
    def logL_of(line, log10_dotM, z):
        s = np.asarray(log10_dotM, dtype=float)
        z_r = float(np.clip(z, mz.R3R2_ZRANGE[0], Z_RATIO_MAX))
        A = A_Ha(th, s, z)
        logLHa_obs = (mz.KAPPA_FID_LOG + th['dkappa'] + C.LOGSFR_PIV_HA
                      + th['p_Ha'] * (s - C.LOGSFR_PIV_HA) - 0.4 * A)
        if line == 'Ha':
            return logLHa_obs - LOG_LSUN_ERG
        R0 = np.clip(mz.CASE_B_DECREMENT + th['beta1'] * (z_r - 5.), 2.7, 3.05)
        logLHb_int = logLHa_obs + 0.4 * A - np.log10(R0)
        rat = (LAM[line] / LAM['Ha'])**(-th['n_att'])
        if line == 'Hb':
            return logLHb_int - 0.4 * A * rat - LOG_LSUN_ERG
        u = s - C.LOGSFR_PIV_RATIO
        if line in ('OIII', 'OIII5007'):
            logR = (rr[RIX['a0']] + rr[RIX['a1']] * u + rr[RIX['aq']] * u**2
                    + rr[RIX['a2']] * (z_r - 5.))
        elif line == 'OII':
            logR = (rr[RIX['b0']] + rr[RIX['b1']] * u
                    + rr[RIX['b2']] * (z_r - 5.))
        else:
            raise ValueError(f'unknown line {line!r}')
        return logLHb_int + logR - 0.4 * A * rat - LOG_LSUN_ERG
    return logL_of


def sigma_line_dex(th, line, rr, logsfr=1.0, z=5.3):
    """Scatter in log10 L at fixed halo mass (paper Eq. for sigma_ell).

    Two features are easy to get wrong and are handled here. The effective slope
    is the FULL derivative of the mean relation, p_Ha + a1 - 0.4 q r_l, which
    differs from p_Ha wherever the attenuation has switched on. And the
    attenuation cannot be negative, so the dispersion of A = max(0, X) is that
    of a Gaussian truncated at zero, not sigma_A.
    """
    x = (th['A1_dust'] + th['q_dust'] * (logsfr - C.LOGSFR_PIV_DUST)
         + th['r_dust'] * (min(float(z), Z_DUST_MAX) - C.Z_PIV))
    rat = (LAM[line] / LAM['Ha'])**(-th['n_att'])
    u = logsfr - C.LOGSFR_PIV_RATIO
    add = {'Ha': 0., 'Hb': 0.,
           'OIII': rr[RIX['a1']] + 2. * rr[RIX['aq']] * u,
           'OIII5007': rr[RIX['a1']] + 2. * rr[RIX['aq']] * u,
           'OII': rr[RIX['b1']]}[line]
    sint = {'Ha': 0., 'Hb': 0., 'OIII': rr[RIX['sigma_int_R3']],
            'OIII5007': rr[RIX['sigma_int_R3']],
            'OII': rr[RIX['sigma_int_R2']]}[line]
    p_eff = th['p_Ha'] + add - 0.4 * th['q_dust'] * rat * (x > 0.)
    return float(np.sqrt((th['f_Ha'] * p_eff * th['sigma_MUV'] / 2.5)**2
                         + (0.4 * rat * F.sd_A_trunc(x, th['sigma_A']))**2
                         + sint**2))


def cov_ln_pair(th, l1, l2, rr, logsfr=1.0, z=5.3):
    """Covariance of ln L between two lines, for the cross-spectrum.

    Three sources correlate them: the shared star-formation stochasticity, the
    shared attenuation, and the intrinsic correlation rho between R3 and R2.
    rho is consistent with zero in our fit, so the third term nearly vanishes --
    but its posterior WIDTH should be propagated as a systematic rather than
    the term dropped.
    """
    x = (th['A1_dust'] + th['q_dust'] * (logsfr - C.LOGSFR_PIV_DUST)
         + th['r_dust'] * (min(float(z), Z_DUST_MAX) - C.Z_PIV))
    ln10 = np.log(10.)
    out = 1.
    for L in (l1, l2):
        rat = (LAM[L] / LAM['Ha'])**(-th['n_att'])
        u = logsfr - C.LOGSFR_PIV_RATIO
        add = {'Ha': 0., 'Hb': 0.,
               'OIII': rr[RIX['a1']] + 2. * rr[RIX['aq']] * u,
               'OIII5007': rr[RIX['a1']] + 2. * rr[RIX['aq']] * u,
               'OII': rr[RIX['b1']]}[L]
        out = out * (th['f_Ha'] * (th['p_Ha'] + add
                                   - 0.4 * th['q_dust'] * rat * (x > 0.))
                     * th['sigma_MUV'] / 2.5)
    sfr_term = out
    r1 = (LAM[l1] / LAM['Ha'])**(-th['n_att'])
    r2 = (LAM[l2] / LAM['Ha'])**(-th['n_att'])
    dust_term = 0.16 * r1 * r2 * F.sd_A_trunc(x, th['sigma_A'])**2
    oxy = {'OIII', 'OIII5007', 'OII'}
    rho_term = 0.
    if l1 in oxy and l2 in oxy and l1 != l2:
        rho_term = (rr[RIX['rho']] * rr[RIX['sigma_int_R3']]
                    * rr[RIX['sigma_int_R2']])
    return float((sfr_term + dust_term + rho_term) * ln10**2)