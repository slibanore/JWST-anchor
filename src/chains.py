"""
mcmc_tools.py -- shared MCMC machinery for the UVLF pipeline notebooks.

Extracted from step1_reproduce_GALLUMI_UVLF.ipynb and step3_jwst_likelihood_mcmc.ipynb
(the code that was actually run and tested there), then generalized to support two cases:

  CASE 'astro'  -- all cosmological parameters FIXED (sigma=0 in the param file: the
                   canonical MontePython way; they are still passed to CLASS, which then
                   runs ONCE at initialization and never again, so steps are
                   likelihood-only and far cheaper than the ~7.75 s/step of the joint
                   run). No Pantheon (M dropped), no ns_prior. The BBN prior needs no
                   action: it is hardcoded inside the GALLUMI UVLF likelihood as a
                   Gaussian on omega_b (verified in the public repo, __init__.py line
                   ~264), so with omega_b fixed it contributes only a constant to -lnL.
  CASE 'full'   -- the final production configuration: free cosmology, Pantheon,
                   ns_prior. Run once at the very end.

Chain-column fragility fix: the old notebooks hardcoded column indices
("# 0 mult, 1 -lnL, 2 sigma8, ..."), which silently breaks when the varying-parameter
set changes (exactly what the astro case does). Use chain_columns(param_file) instead:
it derives {name: column} from the param file itself (MontePython convention:
[multiplicity, -lnL] + varying params in file order + derived params in file order).

NOT verifiable from inside this module: MontePython execution itself. The smoke test
IS the verification step for a new configuration -- in particular the astro case's
zero-varying-cosmo mode should be confirmed by a successful smoke run before launch.
Known caveat carried over from the project log (#74/#91): smoke-test s/step twice
disagreed with the production-observed rate (29.19 and 59.43 vs 7.75); treat the smoke
number as an upper bound for budgeting and trust the production-measured rate.
"""

# GENERATED from mcmc_tools.py for the Zeus21-native pipeline: COSMO_PARS/
# ASTRO_PARS/HA_DEC_PARS/CLASS_ARGS + derived-param lines replaced; all
# generic machinery (setup/launch/status/report/...) byte-identical to the
# certified original. over_sampling for case=full: revisit at step5.
import subprocess, glob, time, json, signal, shutil
from config import (BASE as NEW_BASE, GALLUMI_DIR, MP_DIR, CLASS_DIR,
                    ANALYSIS_DIR, DATA_DIR as JWST_DIR, CHAIN_DIR,
                    fig_dir, EDGE_FRAC_REPORT, EDGE_FRAC_QUOTE, COSMO_TOL)
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde

try:                      # only needed by emcee_report
    import emcee as _emcee
except ImportError:
    _emcee = None


def FIG_DIR_notebook(nb):
    """Legacy shim. This module predates config.fig_dir(); kept so the notebooks
    and setup() keep working without editing every call site."""
    return fig_dir(str(nb))
from classy import Class

# ----------------------------------------------------------------------------------
# GALLUMI-verbatim parameter definitions (start value, lower, upper, sigma, scale).
# Start values = GALLUMI's published bestfit, as in the tested notebook-3 param files.
# Mc_slope upper bound 6 (not GALLUMI's 3): the deliberate prior widening of tex
# Sec. "Joint run" (HST-only posterior piles against the old bound).
# ----------------------------------------------------------------------------------
# START VALUES COME FROM config.COSMO, not from a second copy of the numbers.
# They used to be written out here, and write_param_file emits the cosmology
# block from THIS table -- so the cosmology CLASS actually ran with came from
# chains.py while the cosmology every manifest recorded, and assert_cosmology
# checked, came from config.py. They agreed, but nothing enforced it, and this
# is the same duplication the CLASS_ARGS note below describes.
# Only the BOX and the proposal width are stated here; those are sampler
# settings, not cosmology. MontePython units: omega_b is scaled by 0.01 and
# A_s enters as ln(10^10 A_s).
from config import COSMO as _COSMO      # noqa: E402

# The .param file has always carried these at the precision written below, and
# every chain on disk was run with exactly these numbers. They are ROUNDED to
# that precision on purpose: deriving them and writing full float precision
# would change the value CLASS is handed in the sixth significant digit, which
# is harmless physically and still a change, and this file should not silently
# make one. The assertions are the point of the exercise -- they fail if
# config.COSMO is edited and this table is not.
_OB = round(_COSMO['omega_b'] * 100., 5)          # MontePython scale 0.01
_OC = round(_COSMO['omega_cdm'], 7)
_HH = round(_COSMO['h'], 4)
_AS = round(float(np.log(_COSMO['A_s'] * 1e10)), 4)
_NS = round(_COSMO['n_s'], 7)

COSMO_PARS = {                       # name: (start, lo, hi, sigma_free, scale)
    'omega_b':      (_OB, 0., None, 0.5,  0.01),   # BBN prior in-likelihood
    'omega_cdm':    (_OC, 0., 1.,   0.02, 1),
    'h':            (_HH, 0.4, 1.0, 0.05, 1),
    'ln10^{10}A_s': (_AS, 1.6, 4.0, 0.1,  1),
    'n_s':          (_NS, 0.7, 1.3, 0.02, 1),
}
# The cosmology written into the .param must be config.COSMO to within the
# tolerance every entry point already asserts.
assert abs(_OB * 0.01 / _COSMO['omega_b'] - 1.) < COSMO_TOL
assert abs(_OC / _COSMO['omega_cdm'] - 1.) < COSMO_TOL
assert abs(_HH / _COSMO['h'] - 1.) < COSMO_TOL
assert abs(np.exp(_AS) * 1e-10 / _COSMO['A_s'] - 1.) < COSMO_TOL
assert abs(_NS / _COSMO['n_s'] - 1.) < COSMO_TOL
assert (_OB, _OC, _HH, _AS, _NS) == (2.23828, 0.1201075, 0.6781, 3.0448,
                                     0.9660499), (
    'the cosmology written into the .param file has moved off the values every '
    'chain on disk was run with: (%r)' % ((_OB, _OC, _HH, _AS, _NS),))
# ONE DEFINITION. These tables used to be duplicated here AND in config.py, and
# write_param_file below emits the backbone block from THIS copy -- so a change
# made in config (a widened prior, a reparametrization) would silently not reach
# the .param file, while the manifest recorded the config values. That is not
# hypothetical: the local HA_DEC_PARS still carried A_piv at (-2, 4) after the
# box had been widened to (-6, 4) and then replaced by s_on entirely.
# HA_DEC_PARS is deleted (launch.write_inputs passes the Halpha block through
# extra_pars from config.varying()); ASTRO_PARS now aliases config.
from config import BACKBONE_PARS as ASTRO_PARS      # noqa: E402
M_PAR = ('M', (-1.943457e+01, None, None, 0.05, 1))   # Pantheon nuisance, only with Pantheon

# from config: one definition. Strings are quoted at WRITE time below, not
# stored pre-quoted, so the same dict can be handed to classy directly.
from config import CLASS_ARGS      # noqa: E402


# ==================================================================================
# 0. Paths / run bookkeeping
# ==================================================================================
def setup(base, run_name, notebook, target_hours=20.0, n_chains=4):
    """All project paths in one dict; asserts the repos exist; creates run dirs."""
    P = dict(
        BASE=base,
        MP_DIR=MP_DIR,
        GALLUMI_DIR=GALLUMI_DIR,
        ANALYSIS_DIR=ANALYSIS_DIR,
        RUN_DIR=f'{CHAIN_DIR}/{run_name}',      # CHAIN_DIR, from config
        FIG_DIR=FIG_DIR_notebook(notebook),
        TARGET_HOURS=target_hours, N_CHAINS=n_chains, RUN_NAME=run_name,
    )
    for k in ('MP_DIR', 'GALLUMI_DIR'):
        assert os.path.exists(P[k]), f'{k} not found at {P[k]}'
    for k in ('ANALYSIS_DIR', 'RUN_DIR', 'FIG_DIR'):
        os.makedirs(P[k], exist_ok=True)
    return P

# ==================================================================================
# 1. Param-file generation (the two cases)
# ==================================================================================
def write_param_file(path, case, experiments, cosmo_fix=None, over_sampling='auto',
                     z_max_pk=14., astro_start=None, astro_pars=None,
                     extra_pars=None, extra_start=None):         
    """
    case='astro': cosmo params written with sigma=0 (FIXED, still passed to CLASS);
                  no M unless Pantheon is explicitly in `experiments`; no over_sampling
                  (no CLASS-per-step cost asymmetry left to exploit).
    case='full' : free cosmology; M added automatically if 'Pantheon' in experiments;
                  over_sampling defaults to [1, 3, 1, 1] (cosmo, UVLF-nuisance x3,
                  further blocks) exactly as in the tested notebook-3 file.
    cosmo_fix   : optional {name: value} overriding the Planck-2018 fiducial start
                  values as the FIXED values (astro case only) -- e.g. to re-fix at
                  the full run's bestfit later. Values in SAMPLED units (omega_b in
                  units of 0.01, matching the param-file scale convention).
    astro_start : optional {name: value} overriding astro start values (e.g. from a
                  previous run's bestfit).
    astro_pars  : optional {name: (v0, lo, hi, sigma, scale)} REPLACING the
                  automatic ASTRO_PARS block. Pass {} for a run whose backbone
                  is a DIFFERENT parametrisation (the GALLUMI module), so that
                  config.varying() alone decides the parameter vector. Writing
                  ASTRO_PARS as well declares alphastar and betastar with the
                  Z21 boxes, which the GALLUMI start values lie outside of.                  
    extra_pars  : optional {name: (v0, lo, hi, sigma, scale)} of ADDITIONAL varying
                  nuisance parameters written after the ASTRO block (e.g. HA_DEC_PARS).
    extra_start : optional {name: value} start overrides for extra_pars.
    """
    assert case in ('astro', 'full')
    L = [f"data.experiments={experiments!r}", ""]

    if case == 'full':
        if over_sampling == 'auto':
            over_sampling = [1, 3, 1, 1]
        L += [f"data.over_sampling={over_sampling}", ""]

    fixed = dict(cosmo_fix or {})
    for name, (v0, lo, hi, sig, scale) in COSMO_PARS.items():
        v = fixed.get(name, v0)
        s = 0 if case == 'astro' else sig
        L.append(f"data.parameters['{name}'] = [{v}, {lo}, {hi}, {s}, {scale}, 'cosmo']")
    L.append("")

    starts = dict(astro_start or {})
    for name, (v0, lo, hi, sig, scale) in (ASTRO_PARS if astro_pars is None else astro_pars).items():
        v = starts.get(name, v0)
        L.append(f"data.parameters['{name}'] = [{v}, {lo}, {hi}, {sig}, {scale}, 'nuisance']")
    if 'Pantheon' in experiments:
        n, (v0, lo, hi, sig, scale) = M_PAR
        L.append(f"data.parameters['{n}'] = [{v0}, {lo}, {hi}, {sig}, {scale}, 'nuisance']")

    extras = dict(extra_start or {})                             
    for name, (v0, lo, hi, sig, scale) in (extra_pars or {}).items():
        v = extras.get(name, v0)
        L.append(f"data.parameters['{name}'] = [{v}, {lo}, {hi}, {sig}, {scale}, 'nuisance']")

    L.append("")
    L.append("data.parameters['sigma8'] = [0.8, None, None, 0, 1, 'derived']")
    L.append("data.parameters['Omega_m'] = [0.3, None, None, 0, 1, 'derived']")
    L.append("")
    args = dict(CLASS_ARGS, **{'z_max_pk': z_max_pk})
    for k, v in args.items():
        # repr() so strings are emitted quoted and floats keep full precision
        L.append(f"data.cosmo_arguments['{k}'] = {v!r}")
    L += ["", "data.N=1000000", "data.write_step=1", ""]
    open(path, 'w').write('\n'.join(L))
    return path


def patch_mp_initial_compute(mp_dir):
    """Idempotent one-line patch to montepython/mcmc.py, REQUIRED for the astro case.

    Root cause (verified in montepython_public + class_public source): before the
    starting likelihood is computed, chain() picks a starting position via
    get_new_position(), which calls data.check_for_slow_step() (mcmc.py:183); with
    zero varying cosmo parameters that sets need_cosmo_update=False (data.py:761-763,
    the first-call KeyError protection never fires on that branch). compute_lkl's
    fallback guard `(not cosmo.state)` cannot save it because classy's `state`
    property is hardcoded `return True` (classy.pyx). Net effect: the initial
    cosmo.compute() is skipped and the first likelihood evaluation crashes
    (uninitialized background -> divide-by-zero warnings -> sigma_cb
    'No power spectrum computed').

    The patch forces one CLASS compute at the starting point. Harmless for the full
    case (need_cosmo_update is True there anyway); afterwards the astro case never
    recomputes NOR cleans up (both are gated on need_cosmo_update), which is exactly
    the intended compute-once behavior."""
    path = f'{mp_dir}/montepython/mcmc.py'
    src = open(path).read()
    if '[project patch] force initial CLASS compute' in src:
        print('mcmc.py already patched -- left untouched')
        return path
    target = ("    # Compute the starting Likelihood\n"
              "    loglike = sampler.compute_lkl(cosmo, data)")
    assert src.count(target) == 1, \
        'mcmc.py layout differs from the audited version -- inspect before patching'
    src = src.replace(target,
        "    # Compute the starting Likelihood\n"
        "    data.need_cosmo_update = True  "
        "# [project patch] force initial CLASS compute (zero-varying-cosmo case)\n"
        "    loglike = sampler.compute_lkl(cosmo, data)")
    open(path, 'w').write(src)
    print(f'patched {path} (initial-compute fix)')
    return path



# ==================================================================================
# 2. Covmat / bestfit handling
# ==================================================================================
def _read_names(fname):
    return open(fname).readline().lstrip('#').replace(' ', '').strip().split(',')


def slice_covmat(src, dst, keep):
    """Write a covmat containing only `keep` (name-matched, order of `keep`).
    MontePython can also auto-adapt a covmat with extra names, but an explicit slice
    keeps the proposal provenance unambiguous. Units: covmat entries are in SAMPLED
    units (project note: only omega_b has scale != 1) -- slicing never converts."""
    names = _read_names(src)
    cov = np.loadtxt(src)
    idx = [names.index(k) for k in keep]           # KeyError-by-ValueError if missing
    np.savetxt(dst, cov[np.ix_(idx, idx)], header=','.join(keep))
    return dst


# ==================================================================================
# 3. Chain-column bookkeeping (replaces hardcoded column indices)
# ==================================================================================
def chain_columns(param_file):
    """{name: column} + {name: scale} from the param file itself.
    MontePython chain layout: [mult, -lnL] + varying params (param-file order)
    + derived params (param-file order). Fixed (sigma=0) params never appear."""
    varying, derived, scales = [], [], {}
    for line in open(param_file):
        line = line.strip()
        if not line.startswith("data.parameters["):
            continue
        name = line.split("['")[1].split("']")[0]
        fields = line.split('=', 1)[1].strip().strip('[]').split(',')
        sigma, scale, role = fields[3].strip(), float(fields[4]), fields[5].strip().strip("'\"")
        scales[name] = scale
        if role == 'derived':
            derived.append(name)
        elif float(sigma) != 0:
            varying.append(name)
    cols = {'mult': 0, 'mloglkl': 1}
    for i, n in enumerate(varying + derived):
        cols[n] = 2 + i
    return cols, scales


# ==================================================================================
# 4. Smoke test / launch / status / suspend / resume / R-1
# ==================================================================================
def _mp_cmd(param, bestfit, covmat, f=0.5):
    return ['python3', 'montepython/MontePython.py', 'run', '--conf', 'default.conf',
            '--param', param, '--bestfit', bestfit, '--covmat', covmat, '-f', str(f)]


def smoke_test(P, param, bestfit, covmat, N=300, f=0.5, omp='1', update=50, superupdate=20):
    """Short verification run in a throwaway folder; returns s/step = elapsed/N.
    For a NEW configuration (e.g. the astro case's zero-varying-cosmo mode) this is
    the test that the stack accepts it at all. Budgeting caveat (#74/#91): smoke
    rates have historically OVERESTIMATED the production rate by a factor of a few;
    use the suggestion below as a floor for N, not a precise plan."""
    # CHAIN_DIR, not P['BASE']/chains: P['BASE'] is the repo root, and building
    # the smoke folder from it created a stray top-level chains/ directory
    # separate from analysis_JWSTanchor/chains where every real run lives.
    smoke = f"{CHAIN_DIR}/smoke_{P['RUN_NAME']}"
    if os.path.exists(smoke):
        shutil.rmtree(smoke)
    t0 = time.time()
    r = subprocess.run(_mp_cmd(param, bestfit, covmat, f) +
                       ['-N', str(N), '-o', smoke,
                        '--update', str(update), '--superupdate', str(superupdate)],
                       cwd=P['MP_DIR'], capture_output=True, text=True,
                       env={**os.environ, 'OMP_NUM_THREADS': omp, 'MPLBACKEND': 'Agg'})
    elapsed = time.time() - t0
    files = sorted(glob.glob(f'{smoke}/*__*.txt'))
    if r.returncode != 0 or not files:
        # IN THE EXCEPTION, not a print. launch.rate() and launch.run() both
        # call this inside contextlib.redirect_stdout(io.StringIO()), so a
        # printed diagnostic is discarded and the caller sees a bare
        # RuntimeError with no MontePython output at all. An exception message
        # survives the redirect; a print does not.
        raise RuntimeError(
            'smoke test failed -- fix before launching anything\n'
            f'  returncode {r.returncode}, {len(files)} chain files\n'
            f'  cwd: {P["MP_DIR"]}\n'
            f'  cmd: {" ".join(_mp_cmd(param, bestfit, covmat, f))}\n'
            '--- stdout (tail) ---\n' + r.stdout[-4000:] +
            '\n--- stderr (tail) ---\n' + r.stderr[-4000:])
    s_per_step = elapsed / N
    n_sugg = int(P['TARGET_HOURS'] * 3600. / s_per_step)
    acc = _acceptance(files[0])
    print(f'{s_per_step:.3f} s/step (elapsed {elapsed:.0f}s / N={N});'
          f' acceptance {acc:.3f}')
    print(f'-> N ~ {n_sugg} per chain for ~{P["TARGET_HOURS"]} h '
          f'(historically a floor: production rate has come in FASTER than smoke)')
    return s_per_step


def launch(P, param, bestfit, covmat, N, f=0.5, update=50, superupdate=20, omp='1'):
    """Detached production launch with the anti-double-launch guard (lesson #50)."""
    running = subprocess.run(['pgrep', '-f', 'MontePython.py'],
                             capture_output=True, text=True).stdout
    assert running.strip() == '', \
        f'MontePython already running (PIDs: {running.split()}) -- refusing to launch'
    stamp = time.strftime('%Y%m%d_%H%M%S')
    os.makedirs(P['RUN_DIR'], exist_ok=True)
    procs = []
    for i in range(P['N_CHAINS']):
        log = open(f"{P['RUN_DIR']}/chain_{i}_{stamp}.log", 'w')
        procs.append(subprocess.Popen(
            _mp_cmd(param, bestfit, covmat, f) +
            ['--update', str(update), '--superupdate', str(superupdate),
             '-N', str(N), '-o', P['RUN_DIR']],
            cwd=P['MP_DIR'], stdout=log, stderr=log, start_new_session=True,
            env={**os.environ, 'OMP_NUM_THREADS': omp, 'MPLBACKEND': 'Agg'}))
        time.sleep(10 if i == 0 else 2)   # let chain 0 create log.param first
    json.dump(dict(stamp=stamp, param=param, bestfit=bestfit, covmat=covmat, N=N,
                   f=f, pids=[p.pid for p in procs]),
              open(f"{P['RUN_DIR']}/launch_manifest_{stamp}.json", 'w'), indent=1)
    print(f"{P['N_CHAINS']} chains launched (PIDs {[p.pid for p in procs]})"
          f" -> {P['RUN_DIR']} [{stamp}]")
    return procs


def _acceptance(chain_file):
    d = np.loadtxt(chain_file)
    if d.ndim == 1:
        d = d[None, :]
    return len(d) / d[:, 0].sum()


def status(P):
    """pgrep-based (survives kernel restarts, unlike a held `procs` list)."""
    pids = subprocess.run(['pgrep', '-f', 'MontePython.py'],
                          capture_output=True, text=True).stdout.split()
    print(f'MontePython processes running: {len(pids)} {pids}')
    for fpath in sorted(glob.glob(f"{P['RUN_DIR']}/*__*.txt")):
        d = np.loadtxt(fpath)
        if d.ndim == 1:
            d = d[None, :]
        steps = int(d[:, 0].sum())
        print(f'{os.path.basename(fpath):42s} accepted={len(d):7d}  steps={steps:8d}'
              f'  acc={len(d)/steps:.3f}')
    logs = sorted(glob.glob(f"{P['RUN_DIR']}/chain_*.log"))
    if logs:
        print('\n--- tail of newest log ---')
        print(open(logs[-1]).read()[-500:])


def suspend(P, n_expected=None):
    """SIGSTOP all MontePython processes; pids saved for resume(). Survives machine
    SLEEP, not shutdown -- after a shutdown, relaunch with MontePython -r instead."""
    pids = [int(p) for p in subprocess.run(['pgrep', '-f', 'MontePython.py'],
                                           capture_output=True, text=True).stdout.split()]
    n_expected = n_expected or P['N_CHAINS']
    assert len(pids) == n_expected, f'expected {n_expected} processes, found {pids}'
    for pid in pids:
        os.kill(pid, signal.SIGSTOP)
    open(f"{P['RUN_DIR']}/suspended_pids.txt", 'w').write('\n'.join(map(str, pids)))
    print(f'suspended {len(pids)}: {pids}')


def resume(P):
    pids = [int(x) for x in open(f"{P['RUN_DIR']}/suspended_pids.txt")]
    for pid in pids:
        os.kill(pid, signal.SIGCONT)
    print(f'resumed {len(pids)}: {pids}')


def gelman_rubin(P):
    r = subprocess.run(['python3', 'montepython/MontePython.py', 'info',
                        P['RUN_DIR'], '--minimal'],
                       cwd=P['MP_DIR'], capture_output=True, text=True,
                       env={**os.environ, 'MPLBACKEND': 'Agg'})
    out = r.stdout
    tag = 'R-1 is'
    print(out[out.find(tag)-200:out.find(tag)+1500] if tag in out
          else out[-2000:] + r.stderr[-500:])


# ==================================================================================
# 5. Chain loading / plotting (verbatim conventions from notebook 3)
# ==================================================================================
def load_chains(pattern):
    """Per-chain burn-in, MontePython convention: drop leading points until -lnL first
    enters min(-lnL)+3 (global min across chains)."""
    chains = [(f.split('/')[-1], np.loadtxt(f)) for f in sorted(glob.glob(pattern))]
    assert chains, f'no chains match {pattern}'
    gmin = min(c[:, 1].min() for _, c in chains)
    kept, log = [], []
    for name, c in chains:
        inband = c[:, 1] < gmin + 3.0
        cut = int(np.argmax(inband)) if inband.any() else len(c)
        kept.append(c[cut:]); log.append((name, len(c), cut, len(c) - cut))
    return np.vstack(kept), log


def wstats(x, w):
    mu = np.average(x, weights=w)
    return mu, np.sqrt(np.average((x - mu) ** 2, weights=w))


def wquant(x, w, q):
    """Weighted quantile of a chain column.

    ONE implementation. Notebooks 03, 04 and 06 each defined a local `wq`, and
    deleting one of those cells took the helper with it -- which is how the
    notebook-04 dust cell came to reference a name that no longer existed.
    `summarize` uses this too, so the summary table and any cell that quotes a
    derived quantity are computing the same thing.

    Note this is the LINEAR-INTERPOLATION form on the cumulative weight, which
    is what the papers quote. `_wpct` below is a different estimator -- it
    expands by integer multiplicity and calls np.percentile -- and is used only
    inside mp_report. They agree to well under a sampling error; they are not
    the same function, and neither should be edited to look like the other.
    """
    x = np.asarray(x, dtype=float)
    i = np.argsort(x)
    cw = np.cumsum(np.asarray(w, dtype=float)[i])
    return float(np.interp(q, cw / cw[-1], x[i]))


def wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    sx = np.sqrt(np.average((x - mx) ** 2, weights=w))
    sy = np.sqrt(np.average((y - my) ** 2, weights=w))
    return cov / (sx * sy)


def _kde2(ax, x, y, w, color, filled=True, ls='-'):
    """68 and 95 per cent contours. filled=False draws outlines only, which is
    how a variant is distinguished from its reference when both share a colour:
    the eye reads 'same model, one ingredient removed' from the empty contour
    without needing a second hue."""
    from scipy.stats import gaussian_kde
    k = gaussian_kde(np.vstack([x, y]), weights=w)
    xg = np.linspace(x.min(), x.max(), 60)
    yg = np.linspace(y.min(), y.max(), 60)
    X, Y = np.meshgrid(xg, yg)
    Z = k(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    Zs = np.sort(Z.ravel())[::-1]
    c = np.cumsum(Zs) / Zs.sum()
    l95, l68 = Zs[np.searchsorted(c, 0.95)], Zs[np.searchsorted(c, 0.68)]
    if filled:
        ax.contourf(X, Y, Z, levels=[l95, l68, Z.max()], colors=[color],
                    alpha=0.35)
    ax.contour(X, Y, Z, levels=[l95, l68], colors=[color], linewidths=1.3,
               linestyles=ls)


def triangle(runs, params, out=None, thin_to=4000, panel=1.55, label_fs=13, tick_fs=9):
    """Corner-style triangle. runs: list of (label, stack, columns_dict, color);
    params: list of (name, latex_label). Per-run column lookup, so runs with
    different varying sets overlay correctly (missing parameter -> panel skipped
    for that run). Panels touch (corner convention), share per-parameter limits,
    and only edge panels carry tick labels."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D
    n = len(params)

    # thin once, and compute shared per-parameter limits across all runs
    # runs entries may be (label, chain, cols, color) or
    # (label, chain, cols, color, dict(filled=..., ls=...))
    runs = [r if len(r) == 5 else (*r, {}) for r in runs]
    thinned = []
    for (label, d, cols, color, sty) in runs:
        w = d[:, 0]
        if len(d) > thin_to:
            sel = np.random.default_rng(0).choice(len(d), thin_to, replace=False)
            d, w = d[sel], w[sel]
        thinned.append((label, d, w, cols, color, sty))
    lims = {}
    for name, _ in params:
        vals = np.concatenate([np.repeat(d[:, c[name]], w.astype(int))
                               for _, d, w, c, _, _ in thinned if name in c])
        lo, hi = np.percentile(vals, [0.3, 99.7])
        pad = 0.06 * (hi - lo)
        lims[name] = (lo - pad, hi + pad)

    fig, axes = plt.subplots(n, n, figsize=(panel * n, panel * n))
    fig.subplots_adjust(wspace=0.055, hspace=0.055)
    for i, (ni, li) in enumerate(params):
        for j, (nj, lj) in enumerate(params):
            ax = axes[i, j]
            if j > i:
                ax.axis('off'); continue
            for (label, d, w, cols, color, sty) in thinned:
                if ni not in cols or nj not in cols:
                    continue
                if i == j:
                    ax.hist(d[:, cols[ni]], bins=40, weights=w, histtype='step',
                            color=color, density=True, lw=1.5, range=lims[ni],
                            linestyle=sty.get('ls', '-'))
                else:
                    _kde2(ax, d[:, cols[nj]], d[:, cols[ni]], w, color,
                          filled=sty.get('filled', True), ls=sty.get('ls', '-'))
            ax.set_xlim(lims[nj])
            ax.xaxis.set_major_locator(MaxNLocator(3, prune='both'))
            if i == j:
                ax.set_yticks([])
            else:
                ax.set_ylim(lims[ni])
                ax.yaxis.set_major_locator(MaxNLocator(3, prune='both'))
            ax.tick_params(labelsize=tick_fs, direction='in', top=True, right=(i != j))
            if i == n - 1:
                ax.set_xlabel(lj, fontsize=label_fs)
                plt.setp(ax.get_xticklabels(), rotation=40, ha='right')
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(li, fontsize=label_fs)
            elif i != j:
                ax.set_yticklabels([])
    handles = [Line2D([], [], color=c, lw=2.2, label=l,
                      ls=sty.get('ls', '-'))
               for (l, _, _, _, c, sty) in thinned]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.92, 0.92),
               fontsize=label_fs + 1, frameon=False)
    fig.align_labels()
    if out:
        plt.savefig(out, dpi=250, bbox_inches='tight')
    return fig


def emcee_to_stack(chain):
    """Wrap a flat emcee chain (N, ndim) into the [mult, -lnL, params...] stack
    format that triangle()/wcorr() consume; pair with
    cols = {name: 2+i for i, name in enumerate(names)}."""
    return np.column_stack([np.ones(len(chain)), np.zeros(len(chain)), chain])


# ==================================================================================
# MCMC diagnostics: one-stop reports for MontePython and emcee runs
# ==================================================================================

def param_bounds(param_file):
    """{name: (lo, hi)} for VARYING parameters, in CHAIN units (MontePython stores
    bounds and samples in the same scaled frame, so no rescaling is needed for the
    edge checks). The literal 'None' (MontePython's unbounded convention) maps to
    -inf/+inf; numeric bounds -- including negative ones -- are kept as written."""
    out = {}
    for line in open(param_file):
        line = line.strip()
        if not line.startswith("data.parameters["):
            continue
        name = line.split("['")[1].split("']")[0]
        fields = line.split('=', 1)[1].strip().strip('[]').split(',')
        sigma, role = fields[3].strip(), fields[5].strip().strip("'\"")
        if role == 'derived' or float(sigma) == 0:
            continue
        lo = -np.inf if fields[1].strip() == 'None' else float(fields[1])
        hi = +np.inf if fields[2].strip() == 'None' else float(fields[2])
        out[name] = (lo, hi)
    return out


def _wpct(x, w, qs):
    """Weighted percentiles via integer-multiplicity expansion (MP mult are ints)."""
    return np.percentile(np.repeat(x, w.astype(int)), qs)


def summarize(d, cols, names, flags, out=None, fixed=None,
              edge_frac=EDGE_FRAC_QUOTE, label='parameter'):
    """The posterior summary the papers quote. ONE implementation.

    Notebooks 03, 04 and 06 each carried a copy of this -- the same weighted
    quantiles, the same edge test written with a bare 0.02, the same if/elif
    choosing between an interval and a limit. Three copies of the rule that
    decides how every number in the paper is PRESENTED.

    BOTH quotes are always computed and always printed:

      band       median +hi -lo, the two-sided interval
      95% upper  the 95th percentile
      95% lower  the 5th percentile

    `suggested` records which one the edge test points to, and `quote` is that
    one, so anything reading the old JSON keys is unchanged. Printing both is
    deliberate: the threshold is brittle. sigma_A sat at edge_lo = 0.0192 in
    halpha_aha and 0.0244 in the joint run -- two posteriors agreeing to
    0.15 sigma -- and flipped from `0.830 +0.393 -0.529` to `< 1.415 (95%)`
    purely by crossing 0.02. Which to put in the table is a judgement made
    against the prior-versus-posterior figure, not by a number crossing a
    threshold, and the notebook should show both so that judgement can be made.

    A further caution the printout carries: the edge fraction is measured
    relative to the PRIOR RANGE, so a deliberately generous box makes the band
    wide and a broad-but-perfectly-normal posterior trips the test. Compare the
    occupancy against `flat` (= edge_frac by construction) before reading a
    'WALL' into it.

    Parameters
    ----------
    d, cols : the loaded chain and its column map
    names   : the parameters to summarize, in print order
    flags   : the Flags object -- prior ranges come from config.varying(flags),
              so a summary can never be scored against ranges its chain was not
              sampled under
    out     : path for the JSON, or None
    fixed   : {name: value} written under '_fixed' (the pinned backbone)
    """
    from config import varying
    w = d[:, 0] / d[:, 0].sum()
    pr = varying(flags)

    def wq(x, q):
        return wquant(x, w, q)

    print(f'{label:18s} {"median":>9s} {"+":>7s} {"-":>7s} {"95% up":>9s} '
          f'{"95% low":>9s} {"edge lo":>8s} {"edge hi":>8s}  suggested')
    S = {}
    for n in names:
        x = d[:, cols[n]]
        lo, med, hi = (wq(x, q) for q in (0.16, 0.5, 0.84))
        mu, sd = wstats(x, w)
        plo, phi = pr[n][1], pr[n][2]
        span = phi - plo
        f_lo = float(w[(x - plo) < edge_frac * span].sum())
        f_hi = float(w[(phi - x) < edge_frac * span].sum())
        up95, lo95 = wq(x, 0.95), wq(x, 0.05)
        band = f'{med:+.3f} +{hi-med:.3f} -{med-lo:.3f}'
        if f_lo > edge_frac and f_hi > edge_frac:
            suggested, limit = 'prior-dominated', None
            quote = f'{lo95:+.3f} to {up95:+.3f} (90%)'
        elif f_lo > edge_frac:                 # mass at the LOW wall
            suggested, limit = 'limit (upper)', up95
            quote = f'< {up95:+.3f} (95%)'
        elif f_hi > edge_frac:                 # mass at the HIGH wall
            suggested, limit = 'limit (lower)', lo95
            quote = f'> {lo95:+.3f} (95%)'
        else:
            suggested, limit, quote = 'band', None, band
        S[n] = dict(median=med, lo=lo, hi=hi, mean=float(mu), sd=float(sd),
                    edge_lo=f_lo, edge_hi=f_hi, limit95=limit, quote=quote,
                    quote_band=band, limit95_upper=up95, limit95_lower=lo95,
                    suggested=suggested, edge_frac=edge_frac)
        print(f'{n:18s} {med:+9.3f} {hi-med:+7.3f} {med-lo:+7.3f} {up95:+9.3f} '
              f'{lo95:+9.3f} {f_lo:8.3f} {f_hi:8.3f}  {suggested}')
    print(f'\n  edge fractions are measured within {edge_frac:.0%} of the prior '
          f'range; a FLAT density puts exactly {edge_frac:.0%} there, so compare '
          'against that\n  rather than against zero. A generous prior box widens '
          'the band and makes a broad posterior look piled.')
    print('  BOTH quotes are printed for every parameter. `suggested` is what '
          'the threshold points to,\n  not a decision -- read the '
          'prior-versus-posterior figure before choosing what goes in the table.')
    if fixed:
        S['_fixed'] = {k: float(v) for k, v in fixed.items()}
    if out:
        json.dump(S, open(out, 'w'), indent=1)
        print(f'\n-> {out}')
    return S


def mp_report(pattern, param_file, strict=0.01, edge_frac=EDGE_FRAC_REPORT,
              corr_min=0.5):
    """One-stop report for a MontePython run. Prints a table and returns a dict.

    Computes, per varying parameter:
      R-1        Gelman-Rubin scale reduction MINUS 1, across the independently
                 started chains (weighted within/between variances; needs >= 2
                 chains). Convergence: chains agree with each other. It does NOT
                 certify correctness -- chains agree perfectly well about a
                 wall-clipped or prior-dominated posterior.
      mean/std   weighted posterior moments; pct 2.5/16/50/84/97.5.
      best       the global bestfit row (min -lnL). (best-median)/std is flagged
                 when >1: on a curved ridge the ML point sits far from the
                 marginal bulk (do not quote bestfits as typical values).
      edge       fraction of posterior weight in the outer `edge_frac` of the
                 prior range, each side. config.EDGE_FRAC_REPORT (5 per cent),
                 the DIAGNOSTIC band -- NOT config.EDGE_FRAC_QUOTE (2 per cent),
                 which is the narrower band the quoting rule uses. The two
                 answer different questions and used to share the name 'edge',
                 so betastar's occupancy read as 6.3 per cent here and 2.6 per
                 cent in the summary of the same chain. A flat density puts exactly
                 edge_frac there; 'WALL?' flags fraction > edge_frac/2, i.e. the
                 likelihood has NOT closed the tail and the prior is doing the
                 cutting (the beta* case: 4% within the last 3% of range).
    Plus, once per run:
      correlation pairs with |r| >= corr_min (the ridge list; these directions
                 mix slowly and inflate R-1 of their members); fixed/derived
                 columns are excluded (zero variance -> r forced to 0).
      -lnL block: min, weighted mean, and N_eff = 2*(<-lnL> - min). For a
                 Gaussian posterior each likelihood-constrained direction
                 contributes 1/2 to <-lnL>-min, so N_eff ~ number of parameters
                 the DATA actually constrain; N_eff << n_varying means the rest
                 are prior-dominated (the Q diagnosis, formalized);
      ESS        Kish effective sample size (sum w)^2 / sum w^2, per chain and
                 total. CAVEAT: ignores autocorrelation between accepted points,
                 so it is an UPPER bound -- use it to compare runs, not as an
                 absolute error bar on the error bars.
    """
    files = sorted(glob.glob(pattern))
    assert files, f'no chains match {pattern}'
    raws = [np.loadtxt(f) for f in files]
    gmin = min(c[:, 1].min() for c in raws)                 # load_chains convention
    stacks = []
    for c in raws:
        inband = c[:, 1] < gmin + 3.0
        cut = int(np.argmax(inband)) if inband.any() else len(c)
        stacks.append(c[cut:])
    d = np.vstack(stacks)
    w = d[:, 0]
    cols, _ = chain_columns(param_file)
    bounds = param_bounds(param_file)
    names = [n for n in cols if n not in ('mult', 'mloglkl')]
    varying = [n for n in names if n in bounds]

    # ---- R-1 (weighted Brooks-Gelman), needs >= 2 chains ----
    R1 = {}
    if len(stacks) >= 2:
        for n in names:

            mu_n, sd_n = wstats(d[:, cols[n]], w)
            if sd_n < 1e-8 * (abs(mu_n) + 1e-30):      # constant to numerical precision
                continue                                # (exact-zero test missed last-ulp jitter)
            mus, vs, ws = [], [], []

            for s in stacks:
                mu, sd = wstats(s[:, cols[n]], s[:, 0])
                mus.append(mu); vs.append(sd**2); ws.append(s[:, 0].sum())
            W = np.average(vs, weights=ws)
            B = np.average((np.array(mus) - np.average(mus, weights=ws))**2, weights=ws)
            R1[n] = (W + B) / W - 1.
    else:
        print(f'single chain matched -- R-1 unavailable (needs >= 2)')

    # ---- per-parameter table ----
    rows, flags = {}, {}
    ib = np.argmin(d[:, 1])
    print(f'{"param":>18} {"R-1":>8} {"mean":>9} {"std":>8} {"median":>9} '
          f'{"best":>9} {"(b-m)/s":>7}  edge(lo/hi)')
    for n in names:
        x = d[:, cols[n]]
        mu, sd = wstats(x, w)
        p025, p16, p50, p84, p975 = _wpct(x, w, [2.5, 16, 50, 84, 97.5])
        best = d[ib, cols[n]]
        disp = (best - p50) / sd if sd > 0 else 0.
        elo = ehi = np.nan
        mark = ''
        if n in bounds and np.isfinite(bounds[n]).all():
            lo, hi = bounds[n]
            span = hi - lo
            elo = w[x < lo + edge_frac * span].sum() / w.sum()
            ehi = w[x > hi - edge_frac * span].sum() / w.sum()
            if elo > edge_frac / 2 and ehi > edge_frac / 2:
                mark += ' PRIOR-FLAT?'          # both tails open: prior-dominated (the Q case)
            elif max(elo, ehi) > edge_frac / 2:
                mark += ' WALL?'                # one tail clipped (the beta* case)
        if abs(disp) > 1: mark += ' RIDGE-DISP'
        r1s = f'{R1[n]:8.4f}' if n in R1 else '     fixed'
        print(f'{n:>18} {r1s} {mu:9.4f} {sd:8.4f} {p50:9.4f} {best:9.4f} {disp:+7.2f}  '
              f'{elo:5.3f}/{ehi:5.3f}{mark}' if np.isfinite(elo) else
              f'{n:>18} {r1s} {mu:9.4f} {sd:8.4f} {p50:9.4f} {best:9.4f} {disp:+7.2f}    ---  {mark}')
        rows[n] = dict(R1=R1.get(n), mean=mu, std=sd, pct=(p025, p16, p50, p84, p975),
                       best=best, disp=disp, edge=(elo, ehi))
        flags[n] = mark.strip()
    if R1:
        worst = max(R1, key=R1.get)
        ok = R1[worst] < strict
        print(f'max R-1 = {R1[worst]:.4f} ({worst}) -> {"PASS" if ok else "FAIL"} at strict {strict}')

    # ---- covariance / correlation / ridges ----
    V = names
    X = d[:, [cols[n] for n in V]]
    mu = np.average(X, axis=0, weights=w)
    cov = ((X - mu).T * w) @ (X - mu) / w.sum()
    sd = np.sqrt(np.diag(cov))
    # [FIXED] fixed/derived columns have sd = 0: force their correlations to 0
    # instead of dividing 0/0 (the spurious 'h -- Omega_m r = +1.00' artifact).
    sd_safe = np.where(sd > 0, sd, 1.)
    corr = cov / np.outer(sd_safe, sd_safe)
    vm = np.outer(sd > 0, sd > 0)
    corr = np.where(vm, corr, 0.)
    print('strong correlations (|r| >= %.2f):' % corr_min)
    pairs = []
    for i in range(len(V)):
        for j in range(i + 1, len(V)):
            if abs(corr[i, j]) >= corr_min:
                pairs.append((V[i], V[j], corr[i, j]))
                print(f'   {V[i]:>16} -- {V[j]:<16} r = {corr[i, j]:+.2f}')
    if not pairs: print('   none')

    # ---- likelihood block ----
    mlnL_min = d[:, 1].min()
    mlnL_mean = np.average(d[:, 1], weights=w)
    neff = 2. * (mlnL_mean - mlnL_min)
    print(f'-lnL: min = {mlnL_min:.2f}, mean = {mlnL_mean:.2f} '
          f'-> N_eff = {neff:.1f} constrained directions ({len(varying)} varying)')
    ess = [(s[:, 0].sum())**2 / (s[:, 0]**2).sum() for s in stacks]
    print(f'Kish ESS (upper bound): total {sum(ess):.0f} '
          f'({" + ".join(f"{e:.0f}" for e in ess)})')
    return dict(rows=rows, flags=flags, R1=R1, cov=cov, corr=corr, names=V,
                mlnL=(mlnL_min, mlnL_mean, neff), ess=ess)

def emcee_report(src, names, discard=0, bounds=None, corr_min=0.5):
    """One-stop report for an emcee run. src: EnsembleSampler OR HDFBackend
    (both expose get_chain/get_log_prob). Prints and returns a dict.

      tau        integrated autocorrelation time per parameter; the PRIMARY
                 emcee convergence measure. steps/tau > 50 is the working
                 standard (tau itself is unreliable below ~50 tau of chain).
      split-Rhat Gelman-Rubin across the walker half-chains. CAVEAT: ensemble
                 walkers are coupled by construction, so this is OPTIMISTIC --
                 a bad split-Rhat is meaningful, a good one is necessary but
                 not sufficient. tau remains the arbiter.
      table      percentiles, bestfit (max log-prob), (best-median)/std ridge
                 displacement, prior-edge occupancy if `bounds` given
                 ({name: (lo, hi)}), same conventions as mp_report.
      N_eff      2*(<-lnP> - min(-lnP)) as in mp_report (uses the log-PROB,
                 i.e. includes priors: prior-dominated parameters contribute
                 ~0, exactly the diagnostic intent).
      cov        sample covariance of the flat chain (proposal-matrix grade).
    """
    import emcee as _emcee
    c3 = src.get_chain(discard=discard)                    # (nsteps, nwalkers, ndim)
    lp = src.get_log_prob(discard=discard, flat=True)
    flat = c3.reshape(-1, c3.shape[2])
    nsteps, nwalk, ndim = c3.shape
    assert ndim == len(names), (ndim, len(names))
    tau = _emcee.autocorr.integrated_time(c3, quiet=True)

    # split-Rhat: each walker cut in half -> 2*nwalk sequences
    half = nsteps // 2
    segs = np.concatenate([c3[:half], c3[half:2*half]], axis=1)   # (half, 2*nwalk, ndim)
    W = segs.var(axis=0, ddof=1).mean(axis=0)
    B = half * segs.mean(axis=0).var(axis=0, ddof=1)
    rhat = np.sqrt(((half - 1) / half * W + B / half) / W)

    ib = np.argmax(lp)
    print(f'{"param":>16} {"tau":>6} {"n/tau":>6} {"Rhat-1":>8} {"median":>9} '
          f'{"16-84":>17} {"best":>9} {"(b-m)/s":>7}  edge(lo/hi)')
    rows = {}
    for i, n in enumerate(names):
        p16, p50, p84 = np.percentile(flat[:, i], [16, 50, 84])
        sd = flat[:, i].std()
        disp = (flat[ib, i] - p50) / sd if sd > 0 else 0.
        mark = ' RIDGE-DISP' if abs(disp) > 1 else ''
        estr = '   ---'
        if bounds and n in bounds and np.all(np.isfinite(bounds[n])):
            lo, hi = bounds[n]; span = hi - lo
            elo = (flat[:, i] < lo + 0.05 * span).mean()
            ehi = (flat[:, i] > hi - 0.05 * span).mean()
            estr = f'{elo:.3f}/{ehi:.3f}'
            if elo > 0.025 and ehi > 0.025: mark += ' PRIOR-FLAT?'
            elif max(elo, ehi) > 0.025: mark += ' WALL?'
        print(f'{n:>16} {tau[i]:6.1f} {nsteps/tau[i]:6.0f} {rhat[i]-1:8.4f} {p50:9.4f} '
              f'[{p16:8.4f},{p84:8.4f}] {flat[ib, i]:9.4f} {disp:+7.2f}  {estr}{mark}')
        rows[n] = dict(tau=tau[i], ntau=nsteps/tau[i], rhat1=rhat[i]-1,
                       pct=(p16, p50, p84), best=flat[ib, i], disp=disp)
    print(f'min steps/tau = {(nsteps/tau).min():.0f} (want > 50) | '
          f'max Rhat-1 = {(rhat-1).max():.4f} (optimistic; tau is the arbiter)')

    # [ADDED] covariance (returned; proposal-matrix grade) + guarded correlation
    cov = np.cov(flat.T)
    sd_all = np.sqrt(np.diag(cov))
    sd_safe = np.where(sd_all > 0, sd_all, 1.)
    corr = np.where(np.outer(sd_all > 0, sd_all > 0), cov / np.outer(sd_safe, sd_safe), 0.)
    print(f'strong correlations (|r| >= {corr_min:.2f}):')
    pairs = [(names[i], names[j], corr[i, j]) for i in range(ndim)
             for j in range(i + 1, ndim) if abs(corr[i, j]) >= corr_min]
    for a, b, r in pairs: print(f'   {a:>14} -- {b:<14} r = {r:+.2f}')
    if not pairs: print('   none')
    neff = 2. * (lp.max() - lp.mean())
    print(f'-lnP: min = {-lp.max():.2f}, mean = {-lp.mean():.2f} '
          f'-> N_eff = {neff:.1f} constrained directions ({ndim} sampled)')
    return dict(rows=rows, tau=tau, rhat1=rhat-1, cov=cov, corr=corr, names=names,
                neff=neff, best=flat[ib], mlnP_min=-lp.max())