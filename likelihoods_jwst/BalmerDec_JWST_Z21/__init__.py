"""
BalmerDec_JWST_Z21 -- per-galaxy Balmer-decrement likelihood (Sandles+24, 51
galaxies digitized; methodology tex Secs. 6 and 8).

PHYSICALLY IDENTICAL to the certified v5 BalmerDec_JWST: cosmology-free by
construction (model evaluated at each galaxy's OBSERVED (logSFR, z), never
through SFR(Mh, z)); dkappa and p_Ha cancel exactly in the line ratio; beta0
fixed at CASE_B_DECREMENT = 2.86; per-row error inflation by digitization flag
(flag==0 -> nominal frac_err, flag!=0 -> flat 20%), OVERRIDDEN row by row from
column 6 when use_row_sigma is set and that column is > 0 -- which is how an
input that publishes real per-object errors (Tsujita+25) is read without
changing anything for one that does not (Sandles+24); log-D Gaussian WITH the
normalization term; Gaussian prior on n_att inside the likelihood.

ONLY packaging changed for the Z21 pipeline: SELF-CONTAINED -- the Ha-dust
functions (A_Ha, logD_model, sigma_logD_int; LOGSFR_PIV = 0.2) are embedded
verbatim from modeling_tools instead of imported via the modeling_dir sys.path
hack. The step5 launch notebook asserts embedded == modeling_tools_z21.
"""
import os
import numpy as np
from scipy.special import erf
from montepython.likelihood_class import Likelihood

# ---- Ha-sector conventions (FROZEN; verbatim from modeling_tools) ----
LOGSFR_PIV = 0.2                            # pivot at the data's actual median
LAM_RATIO = 6562.8 / 4861.35                # A_Hb/A_Ha = LAM_RATIO**n
CASE_B_DECREMENT = 2.86                     # intrinsic Ha/Hb, Case B (Te=1e4 K)


def A_Ha(z, logsfr, A1, q, r):
    """Halpha attenuation (mag): A_Ha = max(0, A1 + q (logSFR - 1) + r (z-5)).
    A1 is the attenuation at logSFR = 1, the quantity Covelo-Paz+25 publish.
    See src/model.py for why the pivot sits there and why A1 > 0 is required."""
    return np.maximum(0., A1 + q * (logsfr - 1.0) + r * (z - 5.))


def sd_A_trunc(x, sigma_A):
    """Standard deviation of A = max(0, X) with X ~ N(x, sigma_A).

    The attenuation cannot be negative, so the realised A is a Gaussian
    TRUNCATED at zero and its scatter is NOT sigma_A. With a = x/sigma_A,

        sd(A)/sigma_A = sqrt[(a^2+1) Phi(a) + a phi(a) - (a Phi(a) + phi(a))^2]

    which tends to 1 well above the threshold, is 0.584 at it, and falls to
    zero well below -- where the model says every galaxy is dust-free and there
    is nothing left to scatter.

    Using sigma_A flat instead OVER-states the intrinsic scatter wherever the
    mean attenuation is zero. Most of the Balmer-decrement sample sits there,
    so the fit compensated by pushing sigma_A down: the pile-up of sigma_A
    against its positivity boundary was partly this, not only the data.

    NOTE the MEAN is still max(0, x) rather than the truncated mean
    x Phi(a) + sigma_A phi(a). Using the truncated mean as well would be fully
    self-consistent but changes the definition of A1 and every fitted value; it
    is recorded here as a known approximation rather than made silently.
    """
    s = np.maximum(sigma_A, 1e-8)
    a = x / s
    P = 0.5 * (1. + erf(a / np.sqrt(2.)))
    p = np.exp(-0.5 * a * a) / np.sqrt(2. * np.pi)
    v = (a * a + 1.) * P + a * p - (a * P + p)**2
    return s * np.sqrt(np.maximum(v, 0.))


def logD_model(z, logsfr, A1, q, r, b1, n):
    """log10 observed Balmer decrement at (z, logsfr); intrinsic decrement fixed
    at CASE_B_DECREMENT plus a small z-trend (b1); dkappa and pHa cancel exactly
    in the ratio and do not appear."""
    fac = LAM_RATIO**n - 1.
    return (np.log10(CASE_B_DECREMENT + b1 * (z - 5.))
            + 0.4 * A_Ha(z, logsfr, A1, q, r) * fac)


def sigma_logD_int(x, sigA, n):
    """Intrinsic decrement scatter (dex) from the dust scatter.

    d logD/dA = 0.4 (LAM_RATIO^n - 1) exactly, so the propagation is linear and
    correct as it stands. What was wrong is the scatter IN A: it was taken as
    sigma_A everywhere, but A is truncated at zero, so below the switch-on its
    scatter is smaller (0.584 sigma_A at the threshold, tending to zero well
    below). Most of this sample sits there, so the flat version over-stated the
    predicted scatter and the fit pushed sigma_A down to compensate.

    Unlike the HaLF, the decrement carries NO star-formation-rate propagation:
    each galaxy is evaluated at its OWN measured logSFR, not convolved over the
    halo mass function, so the p_Ha - 0.4 q slope correction does not arise.
    """
    return 0.4 * (LAM_RATIO**n - 1.) * sd_A_trunc(x, sigA)


class BalmerDec_JWST_Z21(Likelihood):

    def __init__(self, path, data, command_line):
        Likelihood.__init__(self, path, data, command_line)
        folder = os.path.dirname(os.path.abspath(__file__))
        dec = np.loadtxt(os.path.join(folder, self.data_file))
        self.z = dec[:, 0]
        self.logsfr = dec[:, 1] + self.salpeter_shift       # Chabrier -> Salpeter
        self.logD_obs = np.log10(dec[:, 4])                 # D_mean column

        # error model: flag==0 -> nominal self.frac_err; flag!=0 (digitization-
        # affected, not data-quality) -> flat 20% fractional error. All rows kept.
        flag = dec[:, 5].astype(int)
        frac_err_row = np.where(flag == 0, self.frac_err, 0.20)
        self.sig_logD = frac_err_row / np.log(10.)

        # PER-ROW ERRORS, for inputs that publish them (use_row_sigma).
        #
        # The flat rule above is right for Sandles+24: those errors were
        # digitized off a figure, so a flat 20 per cent is the honest statement
        # of what is recoverable. It is WRONG for a source that publishes real
        # per-object uncertainties. Tsujita+25 span 0.028-0.389 dex, a factor
        # 14, and the widest row (DC-842313a, A_V = 2.78 +3.06/-2.53) sits at
        # the highest logSFR in the sample. Under the flat rule that single
        # object -- which measures nothing -- would carry 21 per cent of the
        # sample's Fisher information on q_dust instead of 2 per cent, and the
        # sample I(q) would be inflated 1.9x.
        #
        # Column 6 carries sigma(log10 D) per row, ZERO meaning "use the flat
        # rule". Sandles rows are zero there, so a default run is byte-identical
        # to before this switch existed. Asserted rather than defaulted: a
        # 6-column file with the switch on is a configuration mistake, not a
        # case to paper over.
        if self.use_row_sigma:
            assert dec.shape[1] >= 7, (
                f'use_row_sigma is on but {self.data_file} has '
                f'{dec.shape[1]} columns: no per-row sigma to read')
            row_sig = dec[:, 6]
            assert np.all(row_sig >= 0.), 'negative per-row sigma in column 6'
            self.sig_logD = np.where(row_sig > 0., row_sig, self.sig_logD)

    def loglkl(self, cosmo, data):
        q = lambda n: (data.mcmc_parameters[n]['current']
                       * data.mcmc_parameters[n]['scale'])
        A1, qd, sigA, natt = q('A1_dust'), q('q_dust'), q('sigma_A'), q('n_att')
        # switchable z-trends: when a flag is off the parameter is absent from the
        # .param file and its term is exactly zero (v1 = both flags on).
        rd = q('r_dust') if self.use_rdust else 0.0
        b1 = q('beta1') if self.use_beta1 else 0.0
        
        logD_m = logD_model(self.z, self.logsfr, A1, qd, rd, b1, natt)
        # pre-floor dust argument, per galaxy, for the truncated scatter
        x_dust = A1 + qd * (self.logsfr - 1.0) + rd * (self.z - 5.)
        var = self.sig_logD**2 + sigma_logD_int(x_dust, sigA, natt)**2
        r = self.logD_obs - logD_m
        return (-0.5 * np.sum(r**2 / var + np.log(2 * np.pi * var))
                - 0.5 * ((natt - self.natt_prior_mean) / self.natt_prior_sigma)**2)