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
    # src/forecast.py and the notebooks were NOT scanned until 2026-08-24,
    # although this docstring claimed to guard every consumer. They happen to be
    # correct; the guard now covers them.
    import glob as _glob
    targets = ['src/figures.py', 'src/forecast.py', 'src/model.py']
    targets += sorted(os.path.relpath(f, root)
                      for f in _glob.glob(os.path.join(root, 'notebooks', '*.py')))
    for rel in targets:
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


def test_nine_vector_api_is_gone():
    """The positional dispatchers are DELETED, not merely unused.

    src/model.py carried R3R2_NAMES (nine entries, no aq) with logR_direct() and
    sigma_int_direct() indexing the draws by number. Under the real
    ratios.PAR_NAMES, rr[3:6] is (aq, b0, b1) passed as (b0, b1, b2), and
    rr[6], rr[7] are b2 and sigma_int_R3 returned as the two intrinsic scatters.
    Nothing called them -- but this is the fourth time a positional access to
    this vector has silently read the wrong parameter, so the API is removed
    rather than left available."""
    import src.model as mz
    for name in ('R3R2_NAMES', 'logR_direct', 'sigma_int_direct'):
        assert not hasattr(mz, name), (
            f'model.{name} is back; it indexes the draws positionally and '
            'predates aq')
    # and the vector itself has exactly one definition, with aq at index 3
    from src.ratios import PAR_NAMES
    assert PAR_NAMES.index('aq') == 3 and len(PAR_NAMES) == 10


def _th(**over):
    """A theta dict in the form the forecast consumes.
 
    sigma_z_model is REQUIRED, never defaulted, so the default here is explicit
    too. It is 'broken' because the tests below were written against the
    one-sided form and its break at z = 8 is what several of them assert on;
    _th_acc is the fiducial-form counterpart."""
    th = dict(dkappa=-0.22, p_Ha=1.34, f_Ha=0.91, A1_dust=0.32, q_dust=1.87,
              r_dust=-0.23, sigma_A=0.74, beta1=-0.01, n_att=0.60,
              sigma_z_model='broken',
              sigma_MUV=0.80, dsigma_MUV_dz=0.22, sigma_break=8.0)
    th.update(over)
    return th
 

def _th_acc(**over):
    """The same, under the fiducial accretion form.
 
    sigma^2(z) = sigma_MUV^2 + sigma_acc^2 [g(z)/g(5)]^(2 eta), g = (1+z)H(z).
    sigma_MUV is the FLOOR here, not the value at the pivot, so it is lowered
    to keep sigma(5) near the broken form's 0.80."""
    th = _th(sigma_z_model='acc', sigma_MUV=0.77, sigma_acc=0.22)
    th.pop('dsigma_MUV_dz'), th.pop('sigma_break')
    th.update(over)
    return th

def _rr():
    """A draws row in ratios.PAR_NAMES order."""
    import numpy as _np
    from src.ratios import PAR_NAMES
    v = dict(a0=0.796, a1=0.087, a2=-0.010, aq=-0.007, b0=-0.002, b1=0.264,
             b2=-0.163, sigma_int_R3=0.121, sigma_int_R2=0.237, rho=-0.007)
    return _np.array([v[n] for n in PAR_NAMES])


def _forecast_with_frozen_edges():
    """src.forecast with the two data-derived freeze redshifts pinned.

    They are normally read from notebook 01's manifest, which a clone need not
    have. Overriding the two accessors keeps the test independent of the data
    tree while still exercising the real code path."""
    import src.forecast as FC
    FC.z_dust_max = lambda: 6.3
    FC.z_dec_max = lambda: 7.0
    FC.z_uvlf_max = lambda: 12.5
    return FC


def test_cov_ln_pair_matches_sigma_line_on_the_diagonal():
    """cov_ln_pair(L, L) must equal sigma_line_dex(L)^2 ln10^2.

    It did not: the intrinsic term was applied only for l1 != l2 (through rho),
    so the diagonal was short by sigma_int_L^2 ln10^2 -- for [OIII] the largest
    non-dust contribution. A cross-spectrum code that called the pair function
    for a line with itself would have got an [OIII] auto-variance missing its
    intrinsic scatter, silently."""
    FC = _forecast_with_frozen_edges()
    th, rr, ln10 = _th(), _rr(), np.log(10.)
    for line in ('Ha', 'Hb', 'OIII', 'OII'):
        for s_ in (0.5, 1.0, 1.5):
            got = FC.cov_ln_pair(th, line, line, rr, logsfr=s_, z=5.3)
            want = FC.sigma_line_dex(th, line, rr, logsfr=s_, z=5.3)**2 * ln10**2
            assert abs(got - want) < 1e-12 * max(abs(want), 1.), (line, s_, got, want)
    # off-diagonal: rho enters ONLY between the two oxygen lines, and setting
    # rho to zero must change that pair and nothing else
    rr0 = rr.copy()
    from src.ratios import PAR_NAMES
    rr0[PAR_NAMES.index('rho')] = 0.
    assert FC.cov_ln_pair(th, 'OIII', 'OII', rr) != FC.cov_ln_pair(th, 'OIII', 'OII', rr0)
    assert FC.cov_ln_pair(th, 'Ha', 'Hb', rr) == FC.cov_ln_pair(th, 'Ha', 'Hb', rr0)


def test_line_scatter_grows_with_redshift():
    """sigma_line_dex must use sigma_MUV(z), not the sampled sigma_MUV.

    It read th['sigma_MUV'] directly and used z only for the dust term, so the
    forecast's line scatter was flat in redshift while the model paper's
    headline result is that sigma_MUV grows by ~0.22 per unit z above z = 8.
    SPHEREx reaches z = 9.3 (Hbeta), 9.0 ([OIII]) and 12.4 ([OII])."""
    FC = _forecast_with_frozen_edges()
    rr = _rr()
    # r_dust = 0 ISOLATES the sigma_MUV(z) dependence. With it non-zero the
    # scatter varies with z below the break too, through the dust argument --
    # which is correct, and would make this test pass for the wrong reason.
    th = _th(r_dust=0.0)
    below = [FC.sigma_line_dex(th, 'Hb', rr, z=z) for z in (5.0, 6.5, 8.0)]
    assert max(below) - min(below) < 1e-12, (
        'below the break the slope must have NO effect: ' + str(below))
    assert FC.sigma_line_dex(th, 'Hb', rr, z=9.5) > below[0], (
        'above the break the scatter must grow')
    assert (FC.sigma_line_dex(th, 'Hb', rr, z=12.5)
            > FC.sigma_line_dex(th, 'Hb', rr, z=9.5)), 'and keep growing'
    # and a run that did not sample the slope must be flat everywhere
    flat = _th(r_dust=0.0, dsigma_MUV_dz=0.0, sigma_break=0.0)
    assert abs(FC.sigma_line_dex(flat, 'Hb', rr, z=12.) 
               - FC.sigma_line_dex(flat, 'Hb', rr, z=5.)) < 1e-12
    # the keys are ASSERTED, never defaulted: a missing one would silently
    # restore the flat behaviour this test exists to forbid
    try:
        FC.sigma_line_dex({k: v for k, v in th.items()
                           if k != 'dsigma_MUV_dz'}, 'Hb', rr)
    except AssertionError:
        pass
    else:
        raise AssertionError('a missing dsigma_MUV_dz was silently defaulted')

def test_scatter_under_the_accretion_form():
    """The fiducial sigma(z): sigma^2 = sigma_MUV^2 + sigma_acc^2 [g/g5]^(2 eta).
 
    Three properties the broken form does not have, and one it shares.
    NO BREAK: the scatter grows from the lowest redshift the forecast touches,
    so a test that only checks "above 8" would pass for the wrong reason.
    FROZEN: held at z_uvlf_max, which is the reason this form replaced the
    other one -- oLIMpus evaluates sigma(z) on the zeus21 grid to z ~ 35.
    NESTED: sigma_acc = 0 is exactly constant scatter.
    ASSERTED, not defaulted: same as the broken form.
    """
    FC = _forecast_with_frozen_edges()
    rr = _rr()
    th = _th_acc(r_dust=0.0)                # isolate sigma_MUV(z) from the dust
    zs = [4.0, 5.0, 6.5, 8.0, 9.5, 12.5]
    s = [FC.sigma_line_dex(th, 'Hb', rr, z=z) for z in zs]
    assert all(b > a for a, b in zip(s, s[1:])), (
        'the accretion form has no break: the scatter must grow at EVERY '
        f'redshift, got {list(zip(zs, s))}')
    # frozen above z_uvlf_max, which _forecast_with_frozen_edges pins at 12.5
    for z in (14., 20., 35.):
        assert abs(FC.sigma_line_dex(th, 'Hb', rr, z=z) - s[-1]) < 1e-12, (
            f'sigma(z) is not frozen above z_uvlf_max at z = {z}')
    # sigma_acc = 0 is the constant-scatter null, exactly
    flat = _th_acc(r_dust=0.0, sigma_acc=0.0)
    assert abs(FC.sigma_line_dex(flat, 'Hb', rr, z=12.)
               - FC.sigma_line_dex(flat, 'Hb', rr, z=5.)) < 1e-12, (
        'sigma_acc = 0 must recover constant scatter: the null must be nested')
    # the two forms are NOT interchangeable, which is why the key is asserted
    assert (FC.sigma_line_dex(_th(r_dust=0.0), 'Hb', rr, z=9.5)
            != FC.sigma_line_dex(th, 'Hb', rr, z=9.5)), (
        'broken and acc give the same answer at z = 9.5, so this test cannot '
        'tell them apart -- change the fiducial numbers, not this assertion')
    # missing keys ASSERT. Both of them: a th with the model named but no
    # amplitude, and a th with the amplitude but no model.
    for drop in ('sigma_acc', 'sigma_z_model'):
        try:
            FC.sigma_line_dex({k: v for k, v in th.items() if k != drop},
                              'Hb', rr)
        except AssertionError:
            pass
        else:
            raise AssertionError(f'a missing {drop} was silently defaulted')
        
def test_redshift_freezes_are_independent():
    """Three trends, three data ranges, three freezes. beta1 used to be frozen
    at the RATIO ceiling (8.9) rather than at the decrement sample's own limit,
    about two units of redshift too far."""
    FC = _forecast_with_frozen_edges()
    th, rr = _th(), _rr()
    logL = FC.make_logL_of(th, rr)
    # dust freezes at 6.3: Halpha is flat in z above it at fixed SFR
    assert abs(logL('Ha', 1.5, 8.0) - logL('Ha', 1.5, 6.3)) < 1e-12
    assert logL('Ha', 1.5, 5.0) != logL('Ha', 1.5, 6.3)
    # ratios freeze at R3R2_ZRANGE[1]; [OII] is flat above it once the
    # decrement freeze has also bitten
    import config as _C
    zr = _C.R3R2_ZRANGE[1]
    assert abs(logL('OII', 1.5, zr + 3.) - logL('OII', 1.5, zr)) < 1e-12
    # a vector z must work: this was float(np.clip(...)) and raised
    out = logL('OIII', np.array([0.5, 1.0, 1.5]), 6.0)
    assert np.shape(out) == (3,)


if __name__ == '__main__':
    d = _simulate()
    print('census:', d.census())
    est = _mle(d)
    print(f'{"param":6s} {"truth":>8s} {"censored":>10s} {"ignoring":>10s}')
    est_n = _mle(_ignore_limits(d))
    for k in ('a0', 'a1', 'aq', 'b0', 'b1', 's3', 's2', 'rho'):
        print(f'{k:6s} {TRUTH[k]:+8.3f} {est[k]:+10.3f} {est_n[k]:+10.3f}')
    # NAME-DRIVEN, as in test_conventions.py and test_data.py. This block used
    # to list the test functions by hand, so a test added to the file was never
    # run by `python tests/test_likelihood.py` -- which is how a suite quietly
    # stops covering what it claims to.
    fns = [v for k, v in sorted(globals().items())
           if k.startswith('test_') and callable(v)]
    for fn in fns:
        fn()
        print('PASS', fn.__name__)
    print(f'\n{len(fns)} likelihood tests passed')