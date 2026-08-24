"""
src/ratios.py -- direct calibration of the nebular line ratios on SFR.

Fits, jointly and with censoring,

    log10 R3 = a0 + a1 u + aq u^2 + a2 (z - Z_PIV)      [OIII]5007 / Hbeta
    log10 R2 = b0 + b1 u          + b2 (z - Z_PIV)      [OII]3727  / Hbeta

with u = logSFR - SFR_PIV. R3 CARRIES A QUADRATIC TERM AND R2 DOES NOT, and
that asymmetry is not a modelling preference: it follows from the strong-line
calibrations themselves. Sanders+24 give log R3 as a QUADRATIC in x = Z - 8 and
log R2 as LINEAR in the same variable, and the mass-metallicity relation is
close to linear in log SFR over this range, so composing them makes R3 curve
and leaves R2 straight. Propagating our own Z(SFR) fit through Sanders predicts
aq = -0.037 per dex^2 -- reaching -0.03 dex at logSFR = 1.5 and -0.13 at 2.5,
which is not negligible where the sample has galaxies.

Whether the data can SEE it is a separate question from whether it should be
there. The curvature exceeds the intrinsic scatter of 0.12 dex only beyond
logSFR ~ 2, where the sample thins out, so aq may well come back consistent
with zero. That is a useful result either way: it either measures the turnover
or bounds it, and both are better than assuming a straight line because the
straight line was easier.

with free intrinsic scatters and a free intrinsic correlation.

This module exists so that the notebook and tests/test_likelihood.py exercise
the SAME code. The likelihood previously lived in notebook cells, where it could
not be imported and therefore could not be tested.

Four things this does that a least-squares fit cannot
-----------------------------------------------------
1. CENSORING, WITH OPPOSITE SIGNS PER LINE. An undetected Hbeta makes R3 a
   LOWER limit. An undetected [OII] makes O32 a lower limit and hence
   R2 = R3/O32 an UPPER limit. Dropping either biases the faint end, in
   opposite directions -- on synthetic data (see the tests) discarding them
   biases the R2 normalisation by +0.16 dex and inflates its intrinsic scatter
   from 0.20 to 0.29.
2. JOINT FIT WITH A FREE CORRELATION. log R2 = log R3 - log O32 shares R3
   algebraically and Hbeta physically, so the residuals are correlated. That
   correlation is what cov_ln_pair(OIII, OII) needs for the cross-spectrum.
3. EXACT MEASUREMENT COVARIANCE. Because log R2 = log R3 - log O32 with an
   independent O32 error, the measurement off-diagonal is e3**2 ANALYTICALLY.
   Only the intrinsic correlation rho is fitted.
4. X-ERRORS. log SFR carries muv_err/2.5, propagated through the slopes by the
   effective-variance method (exact to first order).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

PAR_NAMES = ['a0', 'a1', 'a2', 'aq', 'b0', 'b1', 'b2',
             'sigma_int_R3', 'sigma_int_R2', 'rho']
# theta is sampled with ln(sigma) for the two scatters, so they stay positive
# without a hard boundary; PAR_NAMES describes the TRANSFORMED output.
N_PAR = 10

# LaTeX label per parameter, kept HERE beside PAR_NAMES so the two cannot drift.
# Hand-written label lists in the notebook went stale the moment aq was added:
# one had nine entries for a ten-parameter vector, another had them in the wrong
# order, and neither failure raises -- the plot simply mislabels its axes.
PAR_TEX = {'a0': r'$a_0$', 'a1': r'$a_1$', 'a2': r'$a_2$', 'aq': r'$a_q$',
           'b0': r'$b_0$', 'b1': r'$b_1$', 'b2': r'$b_2$',
           'sigma_int_R3': r'$\sigma_{{\rm int},3}$',
           'sigma_int_R2': r'$\sigma_{{\rm int},2}$', 'rho': r'$\rho$'}
assert list(PAR_TEX) == PAR_NAMES, 'PAR_TEX must cover PAR_NAMES, in order'


@dataclass
class RatioData:
    """Everything the likelihood needs, with the four groups precomputed.

    y3, y2   : log10 R3 and log10 R2 (the latter NaN where O32 is absent)
    sfr, zz  : regressors, already pivoted
    sx       : 1-sigma error on logSFR
    e3, e2   : measurement errors on y3, y2 (dex)
    gA       : both measured            -> bivariate normal
    gB       : R3 measured, R2 censored ABOVE -> exact conditional term
    gC       : R3 measured, no O32      -> R3 marginal only
    gD       : R3 censored BELOW        -> P(R3 > limit); R2 carries no information
    """
    y3: np.ndarray
    y2: np.ndarray
    sfr: np.ndarray
    zz: np.ndarray
    sx: np.ndarray
    e3: np.ndarray
    e2: np.ndarray
    gA: np.ndarray
    gB: np.ndarray
    gC: np.ndarray
    gD: np.ndarray

    def __post_init__(self):
        n = len(self.y3)
        for g in (self.gA, self.gB, self.gC, self.gD):
            assert g.dtype == bool and len(g) == n
        # NOTE: `.all()` with parentheses. `.all` alone is a bound method and is
        # always truthy -- a check written that way asserted nothing for weeks.
        assert (self.gA | self.gB | self.gC | self.gD).all(), 'a row is in no group'
        assert int(self.gA.sum() + self.gB.sum() + self.gC.sum()
                   + self.gD.sum()) == n, 'groups overlap'

    def __len__(self):
        return len(self.y3)

    def census(self) -> dict:
        return {'A both measured': int(self.gA.sum()),
                'B R2 upper limit': int(self.gB.sum()),
                'C R3 only': int(self.gC.sum()),
                'D R3 lower limit': int(self.gD.sum())}


def covariance(th: np.ndarray, d: RatioData):
    """Total 2x2 covariance per galaxy: intrinsic + measurement + x-error.

    The measurement off-diagonal is e3**2 exactly (log R2 = log R3 - log O32,
    independent O32 error), NOT a free parameter -- only rho is fitted.
    """
    # the effective R3 slope at the pivot is a1; the quadratic term contributes
    # 2 aq u, which varies per galaxy. Using the LOCAL slope is what the
    # effective-variance method requires.
    a1, aq, b1 = th[1], th[3], th[5]
    a1_eff = a1 + 2. * aq * d.sfr
    s3, s2, rho = np.exp(th[7]), np.exp(th[8]), th[9]
    c00 = s3**2 + d.e3**2 + (a1_eff * d.sx)**2
    c11 = s2**2 + d.e2**2 + (b1 * d.sx)**2
    c01 = rho * s3 * s2 + d.e3**2 + a1_eff * b1 * d.sx**2
    return c00, c11, c01


def loglike(th: np.ndarray, d: RatioData) -> float:
    a0, a1, a2, aq, b0, b1, b2 = th[:7]
    mu3 = a0 + a1 * d.sfr + aq * d.sfr**2 + a2 * d.zz
    mu2 = b0 + b1 * d.sfr + b2 * d.zz
    c00, c11, c01 = covariance(th, d)
    if np.any(c00 <= 0) or np.any(c11 <= 0) or np.any(c00 * c11 - c01**2 <= 0):
        return -np.inf
    ll = 0.

    gA = d.gA
    det = c00[gA] * c11[gA] - c01[gA]**2
    r3, r2 = d.y3[gA] - mu3[gA], d.y2[gA] - mu2[gA]
    ll += float(np.sum(-0.5 * (c11[gA] * r3**2 - 2 * c01[gA] * r3 * r2
                               + c00[gA] * r2**2) / det
                       - 0.5 * np.log(det) - np.log(2 * np.pi)))

    # R3 measured, R2 known only to be BELOW a limit: the exact term is the
    # conditional probability given the observed R3, not the marginal.
    gB = d.gB
    r3 = d.y3[gB] - mu3[gB]
    ll += float(np.sum(norm.logpdf(r3, 0., np.sqrt(c00[gB]))))
    mu2c = mu2[gB] + c01[gB] / c00[gB] * r3
    s2c = np.sqrt(c11[gB] - c01[gB]**2 / c00[gB])
    ll += float(np.sum(norm.logcdf((d.y2[gB] - mu2c) / s2c)))

    gC = d.gC
    ll += float(np.sum(norm.logpdf(d.y3[gC] - mu3[gC], 0., np.sqrt(c00[gC]))))

    # R3 known only to be ABOVE a limit
    gD = d.gD
    ll += float(np.sum(norm.logcdf((mu3[gD] - d.y3[gD]) / np.sqrt(c00[gD]))))
    return ll


# aq is centred on zero and wide enough to contain both the Sanders-implied
# -0.037 and a null result comfortably
PRIOR = dict(a0=(0.2, 1.4), a1=(-1., 1.), a2=(-0.3, 0.3), aq=(-0.4, 0.4),
             b0=(-1.5, 1.0), b1=(-1.5, 1.5), b2=(-0.3, 0.3),
             ln_s3=(np.log(0.01), np.log(1.)), ln_s2=(np.log(0.01), np.log(1.)),
             rho=(-0.98, 0.98))


def logprob(th: np.ndarray, d: RatioData) -> float:
    for v, (lo, hi) in zip(th, PRIOR.values()):
        if not (lo < v < hi):
            return -np.inf
    return loglike(th, d)


def transform(chain: np.ndarray) -> np.ndarray:
    """ln(sigma) -> sigma, so columns match PAR_NAMES."""
    out = chain.copy()
    out[:, 7:9] = np.exp(chain[:, 7:9])
    return out


def fit(d: RatioData, p0=None, nwalkers: int = 40, nstep: int = 15000,
        nburn: int = 2000, seed: int = 7, progress: bool = True):
    """Run emcee and return (draws, sampler). draws has PAR_NAMES columns."""
    import emcee
    if p0 is None:
        # aq starts at the Sanders-implied value, not at zero: a start point
        # that is a special case of the model can stall a walker on it
        p0 = np.array([0.78, 0.10, 0.0, -0.037, -0.10, 0.30, 0.0,
                       np.log(0.11), np.log(0.20), 0.3])
    assert np.isfinite(logprob(p0, d)), 'start point has zero probability'
    rng = np.random.default_rng(seed)
    sam = emcee.EnsembleSampler(nwalkers, N_PAR, logprob, args=(d,))
    sam.run_mcmc(p0 + 1e-3 * rng.normal(size=(nwalkers, N_PAR)), nstep,
                 progress=progress)
    tau = sam.get_autocorr_time(quiet=True)
    assert nstep / tau.max() > 50, (
        f'chain too short: length/tau = {nstep/tau.max():.0f}, want > 50')
    assert nburn > 10 * tau.max(), f'burn-in too short for tau = {tau.max():.0f}'
    chain = sam.get_chain(discard=nburn, thin=max(int(tau.max() / 2), 1), flat=True)
    return transform(chain), sam