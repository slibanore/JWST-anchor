"""
src/launch.py -- one MCMC launcher, shared by notebooks 03 (UVLF), 04 (Halpha)
and 06 (joint).

Why this exists: those three notebooks previously duplicated the same ~150
lines (install modules, write switches, build .param and .covmat, seed, launch,
monitor). A bug then had to be fixed three times, and twice it was not -- which
is how chains ended up in one folder under a reused tag with different flags.
Here every step is written once and driven by a `config.Flags`.

Design rules
------------
1. NOTHING LAUNCHES BY DEFAULT. `run()` returns 'load' unless force=True, so a
   "run all cells" is always safe.
2. A TAG IS A COMPLETE DESCRIPTION OF THE CONFIGURATION. Two runs sharing a tag
   must share every flag; `config.run_guard` enforces it against the manifest.
   Re-launching with force=True ARCHIVES the existing chains rather than mixing
   new steps into a folder written by different code.
3. THE PARAMETER VECTOR HAS ONE SOURCE. `config.varying(flags)` writes the
   .param file AND dimensions the proposal covmat AND seeds the bestfit, so the
   three can never disagree.
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import re
import shutil
import time
from dataclasses import asdict

import numpy as np

import config as C
from . import chains as mt


# ==========================================================================
# 1. Likelihood installation and switches
# ==========================================================================
def _set_attr(root: str, name: str, key: str, value) -> None:
    """Overwrite one .data attribute. Asserts the attribute already exists, so a
    typo fails loudly instead of appending a line the module never reads."""
    p = f'{root}/{name}/{name}.data'
    s = open(p).read()
    s2, n = re.subn(rf'^{name}\.{key} *=.*$', f'{name}.{key} = {value}', s, flags=re.M)
    assert n == 1, (f'{name}.data: attribute {key} not found. Is the v2 module '
                    'installed? (notebook 02 installs it)')
    open(p, 'w').write(s2)


def install(flags: C.Flags, verbose: bool = True) -> None:
    """Copy modules into MontePython if absent, sync data, write the switches.

    An installed module is NEVER overwritten -- its .data may carry values
    filled by hand. The switches ARE rewritten every time, from the flags, so a
    module left configured by a previous run cannot silently apply here.
    """
    for name in C.LIK_NUISANCE:
        src, dst = f'{C.LIK_SRC}/{name}', f'{C.MP_LIK}/{name}'
        if not os.path.exists(dst):
            shutil.copytree(src, dst)
            if verbose:
                print(f'{name}: installed')

    # the UVLF modules read from MontePython's own data tree
    os.makedirs(f'{C.MP_DIR}/data/UVLF', exist_ok=True)
    for f in ('UVLF_HST.txt', 'UVLF_JWST.txt', 'Beta_parameters.txt'):
        shutil.copy(f'{C.DATA_DIR}/{f}', f'{C.MP_DIR}/data/UVLF/{f}')

    _fixed = C.fixed(flags)
    _pinned = [m for m in C.SIGMA_Z_MODELS if C.sigma_z_name(m) in _fixed]
    assert len(_pinned) <= 1, f'two growth parameters pinned at once: {_pinned}'
    # ON when the growth parameter is SAMPLED or PINNED, under EITHER model.
    _growth_on = bool(flags.dsig) or bool(_pinned)
    # The FORM follows whichever parameter was pinned: a fixed backbone
    # inherits the source run's sigma(z) model, not this run's default.
    _mod = _pinned[0] if _pinned else flags.sigma_z_model
    if _pinned:
        _src = C.source_flag(flags.backbone_from, 'sigma_z_model', _mod)
        assert _src == _mod, (
            f'{flags.backbone_from} pins {C.sigma_z_name(_mod)} but its '
            f'manifest records sigma_z_model={_src!r}')
        

    exp = C.experiments(flags)
    ids = C.dataset_ids(flags)
    var = set(C.declared(flags))
 
    # ---- sigma(z): which model, and is it live at all ----
    # fixed() pins whichever growth parameter the SOURCE run sampled, so the
    # pinned name identifies the source's model. This run's flags do not: a
    # halpha run normalises sigma_z_model away along with dsig.
    _fixed = C.fixed(flags)
    _pinned = [m for m in C.SIGMA_Z_MODELS if C.sigma_z_name(m) in _fixed]
    assert len(_pinned) <= 1, f'two growth parameters pinned at once: {_pinned}'
    # ON when the parameter is SAMPLED or PINNED: the module must evaluate the
    # z-dependence in both cases. NOT flags.dsig alone -- notebooks 04 and 06
    # force dsig=False on a pinned backbone, which would silently flatten
    # sigma(z) while the .param file still declares the inherited parameter.
    _growth_on = bool(flags.dsig) or bool(_pinned)
    _mod = _pinned[0] if _pinned else flags.sigma_z_model
    if _pinned:
        # A pinned amplitude is meaningless without the form it was fitted
        # under: sigma_acc through the broken formula is a different model,
        # not a small error. Manifests written before 2026-08-26 have no
        # sigma_z_model key; the default agrees with the pinned name, so the
        # check is vacuous for them and bites only on a real mismatch.
        _src = C.source_flag(flags.backbone_from, 'sigma_z_model', _mod)
        assert _src == _mod, (
            f'{flags.backbone_from} pins {C.sigma_z_name(_mod)} but its '
            f'manifest records sigma_z_model={_src!r}')
        _brk = C.source_flag(flags.backbone_from, 'sigma_break', 0.0)
    else:
        _brk = flags.sigma_break
 
    for name in exp:
        if name.startswith('UVLF') or name == 'HaLF_JWST_Z21':
            _set_attr(C.MP_LIK, name, 'use_dsigma_MUV_dz', _growth_on)
            _set_attr(C.MP_LIK, name, 'use_mcz',
                      flags.mcz or 'dlog10Mc_dz' in _fixed)
            # repr(): the module reads a STRING. str() would write
            #   name.sigma_z_model = acc
            # which MontePython execs as a NameError, minutes into a launch.
            _set_attr(C.MP_LIK, name, 'sigma_z_model',   repr(_mod))
            _set_attr(C.MP_LIK, name, 'sigma_acc_index', flags.sigma_acc_index)
            _set_attr(C.MP_LIK, name, 'acc_omegas',      C.ACC_OMEGAS)
            # The last z_eff of the UV LF, from manifest_01.json. There is no
            # literal here on purpose: a hardcoded 12.5 is exactly the drift
            # data_fact exists to prevent.
            _set_attr(C.MP_LIK, name, 'z_sigma_freeze',  C.z_uvlf_max())
            # z_piv_sigma and sigma_break belong in THIS branch, not the UVLF
            # one: the HaLF module reads them too. They were once written only
            # for the UVLF modules, so a pinned Halpha run evaluated the
            # inherited slope linearly from z = 5 instead of one-sided above 8.
            _set_attr(C.MP_LIK, name, 'z_piv_sigma', C.Z_PIV)
            _set_attr(C.MP_LIK, name, 'sigma_break', _brk)

        if name.startswith('UVLF'):
 
            # z_piv_sigma and sigma_break belong with use_dsigma_MUV_dz, in the
            # branch above: the HaLF module READS all three. They were written
            # only for the UVLF modules, so a pinned Halpha run evaluated the
            # inherited slope linearly from z = 5 instead of one-sided above 8.
            _set_attr(C.MP_LIK, name, 'z_piv_sigma', C.Z_PIV)
            # When the backbone is PINNED from another run, the sigma(z) FORM
            # must be inherited with the slope: the same dsigma_MUV_dz means
            # different things under the linear and one-sided forms.
            brk = (C.source_flag(flags.backbone_from, 'sigma_break', 0.0)
                   if 'dsigma_MUV_dz' in C.fixed(flags) else flags.sigma_break)
            _set_attr(C.MP_LIK, name, 'sigma_break', brk)
        if name.startswith('UVLF'):
            _set_attr(C.MP_LIK, name, 'use_dustz', flags.dustz)
        if name in ids:
            _set_attr(C.MP_LIK, name, 'dataset_ids', ids[name])
        # Error floors, written from config rather than left to the committed
        # .data plus a test. Same reasoning as natt_prior_*: a constant that a
        # module reads and install does not write is one edit away from drifting,
        # and the test that catches it only runs if someone runs it. Only the
        # modules that DECLARE these get them -- the HST modules have no lensed
        # rows -- because _set_attr asserts the attribute already exists.
        if name.startswith('UVLF') or name == 'HaLF_JWST_Z21':
            _set_attr(C.MP_LIK, name, 'minError', C.MIN_ERROR)
        if name in C.LENSED_IDS:
            _set_attr(C.MP_LIK, name, 'minError_lensed', C.MIN_ERROR_LENSED)
            _set_attr(C.MP_LIK, name, 'lensed_ids', C.LENSED_IDS[name])
        if name in ('HaLF_JWST_Z21', 'BalmerDec_JWST_Z21'):
            _set_attr(C.MP_LIK, name, 'use_rdust', flags.rdust)
        if name == 'BalmerDec_JWST_Z21':
            _set_attr(C.MP_LIK, name, 'use_beta1', flags.b1)
            # the n_att Gaussian prior lives in config so that widening it has
            # an effect; it used to sit only in the .data
            _set_attr(C.MP_LIK, name, 'natt_prior_mean', C.NATT_PRIOR[0])
            _set_attr(C.MP_LIK, name, 'natt_prior_sigma', C.NATT_PRIOR[1])
        if name == 'HaLF_JWST_Z21':
            _set_attr(C.MP_LIK, name, 'data_file', repr(f'{C.DATA_DIR}/HaLF.txt'))
            _set_attr(C.MP_LIK, name, 'use_aha_prior', flags.aha_prior)
            _set_attr(C.MP_LIK, name, 'aha_prior_mean', C.A_HA_PRIOR[0])
            _set_attr(C.MP_LIK, name, 'aha_prior_sigma', C.A_HA_PRIOR[1])
            _set_attr(C.MP_LIK, name, 'aha_prior_z', C.A_HA_PRIOR_Z)
            _set_attr(C.MP_LIK, name, 'aha_prior_logsfr', C.A_HA_PRIOR_LOGSFR)
            # The dkappa Gaussian. Until 2026-08-24 the likelihood applied it
            # UNCONDITIONALLY with the width living only in the installed .data:
            # config could not change it, install() did not write it, no test
            # pinned it and no tag recorded it -- while it was binding on a
            # parameter the paper reported as a measurement. It is now a switch,
            # off by default, written from config like every other prior.
            _set_attr(C.MP_LIK, name, 'use_dkappa_prior', flags.dkappa_prior)
            _set_attr(C.MP_LIK, name, 'dkappa_prior_mean', C.DKAPPA_PRIOR[0])
            _set_attr(C.MP_LIK, name, 'dkappa_prior_sigma', C.DKAPPA_PRIOR[1])
        if name == 'BalmerDec_JWST_Z21':
            _set_attr(C.MP_LIK, name, 'data_file',
                      repr(f'{C.DATA_DIR}/sandles_decrement_data.txt'))

        nu = C.use_nuisance(flags, name)
        extra = [p for p in nu if p not in var]
        assert not extra, (f'{name}: use_nuisance names {extra}, which the '
                           '.param file does not declare -- MontePython would '
                           'fail at initialisation')
        _set_attr(C.MP_LIK, name, 'use_nuisance', nu)
        if verbose:
            print(f'  {name:24s} ids={ids.get(name, "-")}  nuisance={len(nu)}')


# ==========================================================================
# 2. Run inputs: .param, .covmat, .bestfit
# ==========================================================================
def _pin_fixed(param_path: str, values: dict) -> None:
    """Rewrite declared-but-fixed parameters to sigma = 0 at a given value.

    MontePython treats proposal sigma = 0 as 'do not sample'. The parameter is
    still visible to the likelihood through data.mcmc_parameters, which is
    exactly what the Halpha sector needs: the backbone enters SFR(Mh,z) but is
    not refitted from Halpha data.
    """
    txt = open(param_path).read()
    for name, val in values.items():
        # tolerant of trailing whitespace or a trailing comment: the strict
        # "...\]$" form failed on lines write_param_file emits with either,
        # and reported them as "not declared" although they were
        pat = rf"^data\.parameters\['{re.escape(name)}'\] *= *\[[^\]]*\].*$"
        rep = (f"data.parameters['{name}'] = [{val:.6g}, None, None, 0, 1, "
               "'nuisance']")
        txt, n = re.subn(pat, rep, txt, flags=re.M)
        if n != 1:
            # report what is actually known -- that the PATTERN did not match --
            # rather than asserting something about the file. The earlier
            # message said 'not declared' for lines that were declared.
            cand = [l for l in txt.splitlines() if f"'{name}'" in l]
            raise AssertionError(
                f'{name}: pattern matched {n} lines in {param_path}\n'
                f'  pattern: {pat}\n'
                + ''.join(f'  candidate: {c!r}\n' for c in cand[:4]))
    open(param_path, 'w').write(txt)


def write_inputs(flags: C.Flags, tag: str, seed_from=None,
                 verbose: bool = True) -> tuple:
    """Write the three MontePython inputs from a single parameter dict.

    seed_from: tag, or LIST of tags, of converged runs whose posterior MEDIANS
    seed the start point for the parameters they share with this one. Medians
    rather than best fits, because several parameters here are prior-edge piled
    and their best-fit sample is not representative. With a list, later tags
    override earlier ones -- the joint fit seeds the backbone from the UVLF run
    and the line block from the Halpha run. Seeding only shortens burn-in; it
    cannot bias a converged chain.
    """
    var = C.varying(flags)          # sampled
    fix = C.fixed(flags)            # declared but held at sigma = 0
    param = f'{C.ANALYSIS_DIR}/{tag}.param'
    # write_param_file always emits the backbone block for case='astro'; that is
    # what we want -- the likelihood needs those parameters declared. Whether
    # they are SAMPLED is then decided by _pin_fixed below.
    # extra_pars must carry the FIXED block too, not just the sampled one:
    # write_param_file emits BACKBONE_PARS automatically, but an inherited
    # dsigma_MUV_dz (or dlog10Mc_dz) is in neither BACKBONE_PARS nor varying(),
    # so without this it is never declared and _pin_fixed has nothing to pin.
    mt.write_param_file(param, case='astro', experiments=C.experiments(flags),
                        extra_pars={k: v for k, v in {**fix, **var}.items()
                                    if k not in C.BACKBONE_PARS})
    if fix:
        src_tag = flags.backbone_from
        d0, c0 = load(src_tag, allow_archive=True)
        w0 = d0[:, 0] / d0[:, 0].sum()
        pinned = {}
        for k in fix:
            assert k in c0, f'{src_tag} has no {k}: cannot pin the backbone'
            x = d0[:, c0[k]]
            i = np.argsort(x)
            cw = np.cumsum(w0[i])
            pinned[k] = float(np.interp(0.5, cw / cw[-1], x[i]))
        _pin_fixed(param, pinned)
        if verbose:
            print(f'backbone FIXED at the {src_tag} posterior medians:')
            for k, v in pinned.items():
                print(f'    {k:18s} = {v:+.4f}')
    txt = open(param).read()
    # A switchable parameter must be DECLARED when it is sampled OR pinned --
    # the likelihood reads it either way. Testing only `k in var` reported a
    # legitimately inherited dsigma_MUV_dz as a flags/param disagreement.
    for k in ('r_dust', 'beta1', 'dsigma_MUV_dz', 'dlog10Mc_dz'):
        want = k in var or k in fix
        assert (f"data.parameters['{k}']" in txt) == want, (
            f'{k}: declared={f"data.parameters[{k!r}]" in txt} but '
            f'sampled={k in var}, pinned={k in fix}')
    assert "data.cosmo_arguments['output'] = 'mPk'" in txt, \
        '.param file has no mPk output -- CLASS would compute no power spectrum'

    assert not (set(var) & set(fix)), 'a parameter cannot be both sampled and fixed'
    covmat = f'{C.ANALYSIS_DIR}/{tag}.covmat'
    np.savetxt(covmat, np.diag([v[3]**2 for v in var.values()]),
               header=','.join(var))

    start = {k: v[0] for k, v in var.items()}
    if seed_from:
        tags = [seed_from] if isinstance(seed_from, str) else list(seed_from)
        seeded = {}
        for tag_src in tags:
            d0, c0 = load(tag_src, allow_archive=True)
            w0 = d0[:, 0] / d0[:, 0].sum()
            n_here = 0
            for k in start:
                if k in c0:
                    x = d0[:, c0[k]]
                    i = np.argsort(x)
                    cw = np.cumsum(w0[i])
                    start[k] = float(np.interp(0.5, cw / cw[-1], x[i]))
                    seeded[k] = tag_src
                    n_here += 1
            if verbose:
                print(f'seeded {n_here} start values from {tag_src} medians')
        if verbose:
            miss = [k for k in start if k not in seeded]
            print(f'  {len(seeded)}/{len(start)} seeded; config defaults for '
                  f'{miss or "none"}')
    bestfit = f'{C.ANALYSIS_DIR}/{tag}.bestfit'
    names = list(var)
    open(bestfit, 'w').write('#' + ', '.join(names) + '\n'
                             + ' '.join(f'{start[n]:.6e}' for n in names) + '\n')
    if verbose:
        print(f'{len(var)} parameters -> {tag}.param / .covmat / .bestfit')
    return param, bestfit, covmat


# ==========================================================================
# 3. Launch / load
# ==========================================================================
def archive(tag: str) -> str | None:
    """Move existing chains aside instead of deleting or appending to them.

    Appending is MontePython's default and is WRONG here: a relaunch usually
    follows a code change, and mixing steps drawn from two model versions in one
    folder is undetectable afterwards.
    """
    run_dir = f'{C.CHAIN_DIR}/{tag}'
    if not glob.glob(f'{run_dir}/*__*.txt'):
        return None
    dst = f'{run_dir}/_archive_{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}'
    os.makedirs(dst)
    for f in glob.glob(f'{run_dir}/*'):
        if not os.path.basename(f).startswith('_archive_'):
            shutil.move(f, dst)
    print(f'archived previous run -> {dst}')
    return dst


def load(tag: str, allow_archive: bool = False):
    """Chains + column map for a tag, resolving legacy directory names.

    allow_archive=True falls back to the most recent _archive_* folder when the
    live directory is empty -- used by seed_from, so that relaunching a
    configuration twice in a row can still seed from the run before it.
    """
    resolved = C.resolve_tag(tag)
    param = f'{C.ANALYSIS_DIR}/{resolved}.param'
    assert os.path.exists(param), f'{param} missing'
    cols, _ = mt.chain_columns(param)
    pat = f'{C.CHAIN_DIR}/{resolved}/*__*.txt'
    if allow_archive and not glob.glob(pat):
        arch = sorted(glob.glob(f'{C.CHAIN_DIR}/{resolved}/_archive_*'))
        assert arch, f'no chains and no archive for {tag}'
        pat = f'{arch[-1]}/*__*.txt'
        print(f'seeding from the archived run {os.path.basename(arch[-1])}')
    d, _ = mt.load_chains(pat)
    return d, cols


def rate(P, param, bestfit, covmat, n_lo: int = 60, n_hi: int = 400) -> float:
    """Seconds per step, with the fixed startup cost REMOVED.

    A single short run gives elapsed/N, which for small N is dominated by
    startup -- CLASS initialisation plus each likelihood's __init__ (halo mass
    tables, undusting, node construction), of order 20 s. Two runs and a finite
    difference cancel the constant exactly:

        s_per_step = (t(n_hi) - t(n_lo)) / (n_hi - n_lo)

    n_lo and n_hi must be far enough apart that the DIFFERENCE is well above
    timing noise. With n_lo=10, n_hi=60 the difference was ~1 s and the method
    returned 0.015 s/step against a true ~0.12 -- worse than the naive estimate
    it was meant to fix. The defaults below put ~40 s of sampling into the
    difference, and the assertion refuses to return a number built on noise.
    """
    t = []
    for n in (n_lo, n_hi):
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):   # smoke_test is chatty
            mt.smoke_test(P, param, bestfit, covmat, N=n)
        t.append(time.time() - t0)
    dt = t[1] - t[0]
    s_per_step = dt / (n_hi - n_lo)
    startup = t[0] - n_lo * s_per_step
    assert dt > 0.25 * max(startup, 1.0), (
        f'rate calibration unreliable: the {n_lo}->{n_hi} step difference is '
        f'only {dt:.1f} s against {startup:.0f} s of startup. Increase n_hi, or '
        'pass N explicitly to run().')
    print(f'rate: {s_per_step:.3f} s/step (startup {startup:.0f} s excluded; a '
          f'single {n_lo}-step run would have said {t[0]/n_lo:.3f})')
    return s_per_step


def run(flags: C.Flags, force: bool = False, target_hours: float = 8.0,
        n_chains: int = 4, seed_from=None,
        launch_if_absent: bool = True, N: int | None = None):
    """Prepare and either LOAD an existing run or LAUNCH a new one.

    Returns (mode, tag, procs_or_None). mode is 'load' or 'launch'.

    launch_if_absent=True (default) means a first run on an empty folder starts
    without needing force=True, so a fresh clone works with "run all cells".
    force=True on a POPULATED folder archives the existing chains first.
    """
    tag = C.make_tag(flags)
    mode = C.run_guard(tag, flags, force=force, launch_if_absent=launch_if_absent)
    if mode == 'load':
        return 'load', tag, None

    print(f'--- launching {tag} ---')
    install(flags)
    P = mt.setup(C.BASE, tag, notebook='launch', target_hours=target_hours,
                 n_chains=n_chains)
    # write_inputs BEFORE archive: seed_from may name THIS tag (relaunching the
    # same configuration longer, seeded from its own medians), and archiving
    # first would move those chains out from under it.
    param, bestfit, covmat = write_inputs(flags, tag, seed_from=seed_from)
    archive(tag)

    if N is None:
        # only measure the rate when the step count has to be derived from a
        # time budget; the calibration costs two extra short runs
        s_per_step = rate(P, param, bestfit, covmat)
        N = int(target_hours * 3600. / s_per_step)
        print(f'N = {N} per chain for ~{target_hours} h')
    else:
        s_per_step = float('nan')
        with contextlib.redirect_stdout(io.StringIO()):
            mt.smoke_test(P, param, bestfit, covmat, N=20)
        print(f'smoke test passed; N = {N} per chain as requested '
              '(no rate calibration needed)')

    C.write_manifest(tag, flags, N=N, n_chains=n_chains,
                     s_per_step_smoke=float(s_per_step),
                     module_hash=C.module_hash(f'{C.BASE}/src/model.py',
                                               f'{C.BASE}/config.py'))
    procs = mt.launch(P, param, bestfit, covmat, N=N)
    return 'launch', tag, procs