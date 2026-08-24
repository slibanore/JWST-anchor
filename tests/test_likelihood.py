"""
tests/test_likelihood.py -- does the censored ratio likelihood recover truth?

Run with either:
    pytest tests/test_likelihood.py -v
    python tests/test_likelihood.py

Why this exists
---------------
The R3/R2 fit treats censored data with OPPOSITE signs per line (R3 lower
limits from undetected Hbeta, R2 upper limits from undetected [OII]) and carries
a free intrinsic covariance. Nothing about that is checkable by eye: a sign
error in the censoring term produces a perfectly plausible posterior that is
simply wrong.

So: simulate data from known parameters, censor it the way the real data are
censored, and check the fit recovers the truth. The second test then shows what
DISCARDING the censored rows would do -- which is the quantitative argument for
the censored likelihood being worth its complexity.

A note on getting the simulation right. The first version of this test censored
by marking the LOWEST R3 values as lower limits, which is self-contradictory: a
lower limit says the true value lies ABOVE the quoted bound. Simulated that way,
the fit "failed" to recover parameters that the data did not actually contain.
Censoring must place the quoted bound BELOW the true value for a lower limit and
ABOVE it for an upper limit, which is what _simulate does.
"""
import os
import re
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.ratios import RatioData, loglike, N_PAR          # noqa: E402

# aq = -0.037 is the value the Sanders R3(Z) quadratic implies once our own
# Z(SFR) fit is substituted; the test asks whether a curvature of that size is
# recoverable at all with a sample like the real one.
TRUTH = dict(a0=0.78, a1=0.12, a2=0.0, aq=-0.037, b0=-0.10, b1=0.35, b2=0.0,
             s3=0.11, s2=0.20, rho=0.4)
# aq has a LOOSE tolerance on purpose. The curvature is -0.037 per dex^2 and
# the intrinsic scatter is 0.11 dex, so a sample of this size cannot pin it
# tightly; the test asks that the fit not be BIASED, not that it be precise.
TOL = dict(a0=0.05, a1=0.06, aq=0.05, b0=0.10, b1=0.10, s3=0.03, s2=0.05,
           rho=0.15)


def _theta(d):
    return np.array([d['a0'], d['a1'], d['a2'], d['aq'],
                     d['b0'], d['b1'], d['b2'],
                     np.log(d['s3']), np.log(d['s2']), d['rho']])


def _simulate(n=130, seed=2, f_cens3=0.29, f_cens2=0.37):
    """Draw from the model, then censor CORRECTLY.

    A lower limit lies BELOW the true value; an upper limit lies ABOVE it. The
    censored fractions match the real sample (34 per cent of R3 rows, 47 per
    cent of the R2-informative rows).
    """
    rng = np.random.default_rng(seed)
    sfr = rng.normal(0.4, 0.5, n)
    zz = rng.uniform(-1.2, 3.9, n)
    t = TRUTH
    cov = np.array([[t['s3']**2, t['rho'] * t['s3'] * t['s2']],
                    [t['rho'] * t['s3'] * t['s2'], t['s2']**2]])
    mu = np.column_stack([t['a0'] + t['a1'] * sfr + t['aq'] * sfr**2
                          + t['a2'] * zz,
                          t['b0'] + t['b1'] * sfr + t['b2'] * zz])
    e3 = np.full(n, 0.03)
    eo = np.full(n, 0.04)
    e2 = np.sqrt(e3**2 + eo**2)
    sx = np.full(n, 0.05)

    true = mu + rng.multivariate_normal([0, 0], cov, n)
    y3 = true[:, 0] + rng.normal(0, e3)
    y2 = true[:, 1] + rng.normal(0, e2)

    cens3 = rng.random(n) < f_cens3
    cens2 = (~cens3) & (rng.random(n) < f_cens2)
    y3 = np.where(cens3, y3 - rng.exponential(0.15, n), y3)   # limit BELOW truth
    y2 = np.where(cens2, y2 + rng.exponential(0.20, n), y2)   # limit ABOVE truth

    return RatioData(y3=y3, y2=y2, sfr=sfr, zz=zz, sx=sx, e3=e3, e2=e2,
                     gA=(~cens3 & ~cens2), gB=cens2,
                     gC=np.zeros(n, bool), gD=cens3)


def _mle(d, start=None):
    p0 = _theta(TRUTH) if start is None else start
    r = minimize(lambda th: -loglike(th, d), p0, method='Nelder-Mead',
                 options=dict(maxiter=60000, maxfev=60000, fatol=1e-9, xatol=1e-7))
    out = dict(zip(['a0', 'a1', 'a2', 'aq', 'b0', 'b1', 'b2'], r.x[:7]))
    out.update(s3=np.exp(r.x[7]), s2=np.exp(r.x[8]), rho=r.x[9])
    return out


def test_r3_quadratic_is_in_the_model_and_r2_is_not():
    """R3 curves and R2 does not, and the asymmetry is forced by the
    calibrations rather than chosen. Sanders+24 give log R3 as a QUADRATIC in
    x = Z - 8 and log R2 as LINEAR in it, so composing either with a Z(SFR)
    relation that is close to linear leaves R3 curved and R2 straight.

    Guarding it because a later reader is likely to see one quadratic term and
    'tidy up' by adding the matching one to R2."""
    from src.ratios import PAR_NAMES, N_PAR, PRIOR
    assert 'aq' in PAR_NAMES and N_PAR == len(PAR_NAMES)
    assert 'bq' not in PAR_NAMES, (
        'R2 must stay LINEAR: Sanders R2(Z) is linear in Z, so a quadratic '
        'term there has no calibration behind it')
    assert list(PRIOR) == [n if n not in ('sigma_int_R3', 'sigma_int_R2')
                           else {'sigma_int_R3': 'ln_s3',
                                 'sigma_int_R2': 'ln_s2'}[n]
                           for n in PAR_NAMES], (
        'PRIOR is zipped against theta POSITIONALLY in logprob, so its order '
        'must match PAR_NAMES exactly')


def test_no_positional_access_to_the_draws():
    """No consumer may index the R3/R2 draws by NUMBER.

    aq entered the parameter vector at index 3 and shifted b0, b1, b2 and both
    intrinsic scatters by one. Every positional access then read the WRONG
    parameter, silently: figures.py reported b2 as an intrinsic scatter, the
    notebooks unpacked RR[:6] into a0..b2, and a corner plot mislabelled its
    axes. None of it raised. This is the fourth such break, so it is guarded
    rather than fixed again.

    Consumers must go through ratios.PAR_NAMES -- directly, or via figures.RIX
    or a notebook-local IX built from it.
    """
    import ast as _ast
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bad = []
    for rel in ('src/figures.py',):
        f = os.path.join(root, rel)
        if not os.path.exists(f):
            continue
        for i, line in enumerate(open(f).read().splitlines(), 1):
            code = line.split('#')[0]
            if re.search(r'\b(rr|RR|draws)\s*\[\s*(\d|:\s*\d)', code):
                bad.append(f'{rel}:{i}: {line.strip()[:70]}')
    assert not bad, ('positional access to the draws:\n  ' + '\n  '.join(bad))


def test_censored_fit_recovers_truth():
    """The whole point: with censoring handled, every parameter comes back."""
    d = _simulate()
    est = _mle(d)
    bad = {k: (TRUTH[k], est[k]) for k, tol in TOL.items()
           if abs(est[k] - TRUTH[k]) > tol}
    assert not bad, f'parameters not recovered within tolerance: {bad}'


def _ignore_limits(d):
    """The naive analysis: take the tabulated number at face value and ignore
    the limit flag. Every row is then treated as a detection -- which is a valid
    partition, so the RatioData asserts still pass; the analysis is simply
    wrong. (Dropping the censored rows instead would leave them in NO group,
    which RatioData refuses -- see test_group_masks_must_partition.)"""
    n = len(d)
    return RatioData(y3=d.y3, y2=d.y2, sfr=d.sfr, zz=d.zz, sx=d.sx,
                     e3=d.e3, e2=d.e2, gA=np.ones(n, bool),
                     gB=np.zeros(n, bool), gC=np.zeros(n, bool),
                     gD=np.zeros(n, bool))


def test_ignoring_limits_biases_the_fit():
    """Quantifies what the censored likelihood is worth. R3 lower limits sit
    BELOW the truth, so ignoring them biases a0 low; R2 upper limits sit ABOVE
    it, so b0 is biased high and the intrinsic scatter is inflated by the spread
    of the limit values themselves."""
    d = _simulate()
    est = _mle(_ignore_limits(d))
    assert TRUTH['a0'] - est['a0'] > 0.01, (
        f"ignoring R3 lower limits should bias a0 LOW; got {est['a0']:+.3f} "
        f"vs truth {TRUTH['a0']:+.3f}")
    assert est['b0'] - TRUTH['b0'] > 0.05, (
        f"ignoring R2 upper limits should bias b0 HIGH; got {est['b0']:+.3f} "
        f"vs truth {TRUTH['b0']:+.3f}")
    assert est['s2'] - TRUTH['s2'] > 0.03, (
        f"ignoring limits should inflate sigma_int_R2; got {est['s2']:.3f} "
        f"vs truth {TRUTH['s2']:.3f}")


def test_group_masks_must_partition():
    """The `.all` vs `.all()` bug, made impossible to reintroduce."""
    d = _simulate()
    n = len(d)
    try:
        RatioData(y3=d.y3, y2=d.y2, sfr=d.sfr, zz=d.zz, sx=d.sx, e3=d.e3,
                  e2=d.e2, gA=np.ones(n, bool), gB=np.ones(n, bool),
                  gC=np.zeros(n, bool), gD=np.zeros(n, bool))
    except AssertionError:
        return
    raise AssertionError('overlapping groups were accepted')


def test_measurement_offdiagonal_is_exact():
    """cov(log R3, log R2)_meas = e3**2 exactly, since log R2 = log R3 - log O32
    with an independent O32 error. It must NOT be absorbed into rho."""
    from src.ratios import covariance
    d = _simulate()
    th = _theta({**TRUTH, 'rho': 0.0})
    _, _, c01 = covariance(th, d)
    # the R3 slope is now LOCAL: a1 + 2 aq u, so the x-error term varies
    a1_eff = th[1] + 2. * th[3] * d.sfr
    expect = d.e3**2 + a1_eff * th[5] * d.sx**2
    assert np.allclose(c01, expect, atol=1e-14), 'off-diagonal is not analytic'


if __name__ == '__main__':
    d = _simulate()
    print('census:', d.census())
    est = _mle(d)
    print(f'{"param":6s} {"truth":>8s} {"censored":>10s} {"ignoring":>10s}')
    est_n = _mle(_ignore_limits(d))
    for k in ('a0', 'a1', 'aq', 'b0', 'b1', 's3', 's2', 'rho'):
        print(f'{k:6s} {TRUTH[k]:+8.3f} {est[k]:+10.3f} {est_n[k]:+10.3f}')
    for fn in (test_r3_quadratic_is_in_the_model_and_r2_is_not,
               test_no_positional_access_to_the_draws,
               test_censored_fit_recovers_truth, test_ignoring_limits_biases_the_fit,
               test_group_masks_must_partition, test_measurement_offdiagonal_is_exact):
        fn()
        print('PASS', fn.__name__)