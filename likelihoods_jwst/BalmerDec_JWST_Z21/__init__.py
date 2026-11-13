"""
BalmerDec_JWST_Z21 -- per-galaxy Balmer-decrement likelihood.

Cosmology-free by construction: the model is evaluated at each galaxy's OBSERVED
(logSFR, z), never through SFR(Mh, z), and dkappa and p_Ha cancel exactly in the
line ratio. The intrinsic decrement is fixed at Case B with a small fitted
z-trend (beta1).

Error model, per row:
  sigma^2 = sigma_meas^2 + sigma_int(sigma_A, n_att)^2 + sigma_sfr(q, n_att)^2
  - sigma_meas is the published per-row error from column 6 where use_row_sigma
    is on and that column is > 0, and the flat self.frac_err otherwise. That is
    how an input publishing real per-object errors (Tsujita+25) is read without
    changing anything for one that does not (Sandles+24, digitized).
  - sigma_int is the scatter of the TRUNCATED dust distribution.
  - sigma_sfr propagates the uncertainty on the galaxy's own logSFR through the
    dust law. It scales with the sampled q, which a flat inflation of
    sigma_meas cannot, so it is carried explicitly.
The log-D Gaussian keeps its NORMALIZATION term, since sigma_logD depends on the
sampled parameters and omitting it makes inflating sigma_A monotonically
favourable.

SELF-CONTAINED: the module runs inside the MontePython process and cannot import
src/. The Halpha-sector functions below are duplicates of src/model.py and
tests/test_conventions.py asserts every copy agrees. All conventions come from
the .data file, written at launch from config.py -- nothing here is hardcoded.
"""
import os
import numpy as np
from scipy.special import erf
from scipy.interpolate import PchipInterpolator
from montepython.likelihood_class import Likelihood

LAM_RATIO = 6562.8 / 4861.35                # A_Hb/A_Ha = LAM_RATIO**n_att


def A_Ha(z, logsfr, A1, q, r, logsfr_piv=1.0, z_piv=5.0):
    """Halpha attenuation (mag): max(0, A1 + q (logSFR - piv) + r (z - z_piv)).
    A1 is the attenuation at logSFR = logsfr_piv, the quantity Covelo-Paz+25
    publish. See src/model.py for why the pivot sits there and why A1 > 0."""
    return np.maximum(0., A1 + q * (logsfr - logsfr_piv) + r * (z - z_piv))


def sd_A_trunc(x, sigma_A):
    """Standard deviation of A = max(0, X) with X ~ N(x, sigma_A). With
    a = x/sigma_A,

        sd(A)/sigma_A = sqrt[(a^2+1) Phi(a) + a phi(a) - (a Phi(a) + phi(a))^2]

    which tends to 1 well above the switch-on, is 0.584 at it, and falls to zero
    below, where the model says every galaxy is dust-free. Using sigma_A flat
    over-states the scatter wherever the mean attenuation is zero, which is where
    most of this sample sits.

    The MEAN is still max(0, x), not the truncated mean -- a known approximation,
    since using both would redefine A1 and every fitted value.
    """
    s = np.maximum(sigma_A, 1e-8)
    a = x / s
    P = 0.5 * (1. + erf(a / np.sqrt(2.)))
    p = np.exp(-0.5 * a * a) / np.sqrt(2. * np.pi)
    v = (a * a + 1.) * P + a * p - (a * P + p)**2
    return s * np.sqrt(np.maximum(v, 0.))


def tied_A_Ha_table(z, betainterp, dbetainterp, mag_zp, kappaUV, k_ha, k_1600, es_eg):
    """A_Ha TIED to the UV dust correction (Flags.aha_tie, paper App. C), on a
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


def logD_model(z, logsfr, A1, q, r, b1, n, case_b=2.86,
               logsfr_piv=1.0, z_piv=5.0):
    """log10 of the observed Balmer decrement at (z, logsfr)."""
    fac = LAM_RATIO**n - 1.
    return (np.log10(case_b + b1 * (z - z_piv))
            + 0.4 * A_Ha(z, logsfr, A1, q, r, logsfr_piv, z_piv) * fac)


def dlogD_dlogsfr(x, q, n, sigA, sigma_logsfr):
    """d log10 D / d log10 SFR = 0.4 (LAM_RATIO^n - 1) q P(X > 0).

    A = max(0, X) bends at the switch-on, so the slope is 0.4 (LAM_RATIO^n - 1) q
    above it and zero below. A galaxy whose SFR is uncertain by sigma_logsfr
    straddles the bend, so the slope is weighted by P(X > 0), with X dispersed
    by q sigma_logsfr in quadrature with sigma_A (P2.9; same form as the Halpha
    switch). Reduces to the hard step as both go to zero.
    `x` is the PRE-floor argument."""
    s_X = np.hypot(q * sigma_logsfr, sigA)
    frac = 0.5 * (1. + erf(np.asarray(x) / (s_X * np.sqrt(2.))))
    return 0.4 * (LAM_RATIO**n - 1.) * q * frac

def sigma_logD_int(x, sigA, n):
    """Intrinsic decrement scatter (dex) from the dust scatter. d logD/dA is
    exactly 0.4 (LAM_RATIO^n - 1), so the propagation is linear; what matters is
    that the scatter in A is the TRUNCATED one."""
    return 0.4 * (LAM_RATIO**n - 1.) * sd_A_trunc(x, sigA)


def sigma_logD_sfr(x, q, n, sigA, sigma_logsfr):
    """Scatter in log10 D induced by the measurement error on the galaxy's own
    logSFR, propagated through the dust law."""
    return np.abs(dlogD_dlogsfr(x, q, n, sigA, sigma_logsfr)) * sigma_logsfr

class BalmerDec_JWST_Z21(Likelihood):

    def __init__(self, path, data, command_line):
        Likelihood.__init__(self, path, data, command_line)
        folder = os.path.dirname(os.path.abspath(__file__))
        dec = np.loadtxt(os.path.join(folder, self.data_file))
        self.z = dec[:, 0]
        self.logsfr = dec[:, 1] + self.salpeter_shift       # Chabrier -> Salpeter
        self.logD_obs = np.log10(dec[:, 4])                 # D_mean column

        # Rows carrying no published uncertainty get the flat fraction. Column 5
        # is the digitization provenance flag; it is NOT used to change the
        # error. It once selected a second, identical value, so the "inflation"
        # was a no-op -- and with frac_err free to move it would have inverted,
        # giving the flagged rows a SMALLER error than the clean ones.
        self.sig_logD = np.full(len(dec), self.frac_err / np.log(10.))

        # PER-ROW ERRORS, for inputs that publish them. Column 6 carries
        # sigma(log10 D), ZERO meaning "use the flat rule". Sandles rows are zero
        # there, so a default run is byte-identical to before this switch
        # existed. Asserted rather than defaulted: a 6-column file with the
        # switch on is a configuration mistake, not a case to paper over.
        if self.use_row_sigma:
            assert dec.shape[1] >= 7, (
                f'use_row_sigma is on but {self.data_file} has '
                f'{dec.shape[1]} columns: no per-row sigma to read')
            row_sig = dec[:, 6]
            assert np.all(row_sig >= 0.), 'negative per-row sigma in column 6'
            self.sig_logD = np.where(row_sig > 0., row_sig, self.sig_logD)

        # A_Ha tied to A_UV (Flags.aha_tie): fixed per galaxy, since it depends
        # only on the galaxy's z and SFR. Inside the Bouwens+14 beta table only.
        if self.use_aha_tie:
            betadata = np.loadtxt(
                data.path["data"] + "/UVLF/Beta_parameters.txt", unpack=True)
            self.betainterp = PchipInterpolator(betadata[0], betadata[1])
            self.dbetadMUVinterp = PchipInterpolator(betadata[0], betadata[2])
            self.zmax_beta = float(betadata[0][-1])
            assert self.z.max() <= self.zmax_beta, 'decrement data above the beta table'
            self.A_tie, self.dA_tie = np.zeros(len(self.z)), np.zeros(len(self.z))
            for i in range(len(self.z)):
                s_t, A_t, dA_t = tied_A_Ha_table(
                    self.z[i], self.betainterp, self.dbetadMUVinterp, self.mag_zp,
                    self.kappaUV, self.aha_tie_kha, self.aha_tie_k1600, self.aha_tie_es)
                self.A_tie[i] = np.interp(self.logsfr[i], s_t, A_t)
                self.dA_tie[i] = np.interp(self.logsfr[i], s_t, dA_t)

    def loglkl(self, cosmo, data):
        q = lambda n: (data.mcmc_parameters[n]['current']
                       * data.mcmc_parameters[n]['scale'])
        sigA, natt = q('sigma_A'), q('n_att')
        # switchable z-trends: when a flag is off the parameter is absent from
        # the .param file and its term is exactly zero
        b1 = q('beta1') if self.use_beta1 else 0.0

        if self.use_aha_tie:
            # A_Ha tied to A_UV: per-galaxy law and LOCAL slope, from __init__.
            # A_Ha >= 0 is its own pre-floor argument.
            x_dust, qd = self.A_tie, self.dA_tie
            logD_m = (np.log10(self.case_b + b1 * (self.z - self.z_piv))
                      + 0.4 * x_dust * (LAM_RATIO**natt - 1.))
        else:
            A1, qd = q('A1_dust'), q('q_dust')
            rd = q('r_dust') if self.use_rdust else 0.0
            logD_m = logD_model(self.z, self.logsfr, A1, qd, rd, b1, natt,
                                self.case_b, self.logsfr_piv_dust, self.z_piv)
            # pre-floor dust argument, per galaxy: the truncated scatter and the
            # slope indicator both depend on its sign, not on max(0, x)
            x_dust = (A1 + qd * (self.logsfr - self.logsfr_piv_dust)
                      + rd * (self.z - self.z_piv))
        var = (self.sig_logD**2
               + sigma_logD_int(x_dust, sigA, natt)**2
               + sigma_logD_sfr(x_dust, qd, natt, sigA, self.sigma_logsfr)**2)
        r = self.logD_obs - logD_m
        return (-0.5 * np.sum(r**2 / var + np.log(2 * np.pi * var))
                - 0.5 * ((natt - self.natt_prior_mean) / self.natt_prior_sigma)**2)