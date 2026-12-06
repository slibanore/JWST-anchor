"""
src/launch.py -- one MCMC launcher, shared by notebooks 03 (UVLF), 04 (Halpha)
and 06 (joint).

Design rules
------------
1. NOTHING LAUNCHES BY DEFAULT. run() returns 'load' unless force=True, so
   "run all cells" is always safe.
2. A TAG IS A COMPLETE DESCRIPTION OF THE CONFIGURATION. config.run_guard
   enforces it against the manifest. Re-launching with force=True ARCHIVES the
   existing chains rather than mixing new steps into a folder written by
   different code.
3. THE PARAMETER VECTOR HAS ONE SOURCE. config.varying(flags) writes the .param
   file AND dimensions the proposal covmat AND seeds the bestfit.
4. EVERY CONSTANT A MODULE READS IS WRITTEN FROM CONFIG. A value that lives only
   in a committed .data cannot be changed from config, is recorded in no tag and
   pinned by no test. install() writes all of them; tests/test_conventions.py
   checks that the set it writes covers the set each module reads.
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
    assert n == 1, (f'{name}.data: attribute {key} not found. Is the current '
                    'module installed? (notebook 02 installs it)')
    open(p, 'w').write(s2)


# The reference cosmology attribute is spelled differently in each module, so
# the names are mapped rather than guessed.
_REFCOSMO_KEYS = {
    'UVLF_HST_ST_Z21':      ('h_HST', 'Omega_m_HST'),
    'UVLF_HST_zle8_ST_Z21': ('h_HST', 'Omega_m_HST'),
    'UVLF_JWST_ST_Z21':     ('h_fid', 'Omega_m_fid'),
    'HaLF_JWST_Z21':        ('h_ref', 'Omega_m_ref'),
}


def config_constants(name: str) -> dict:
    """Every .data value config owns for this module that does NOT depend on
    Flags. Kept as a dict, and separate from the flag-driven switches below, so
    that a test can compare it against what the module actually reads."""
    d = {}
    if name.startswith('UVLF') or name == 'HaLF_JWST_Z21':
        d.update(kappaUV=C.KAPPA_UV, alpha_accretion=C.ALPHA_ACCRETION,
                 mag_zp=C.MAG_ZP, rho_crit=C.RHO_CRIT,
                 sfe_z_piv=C.SFE_Z_PIV, z_piv_sigma=C.Z_PIV,
                 sigma_MUV_floor=C.SIGMA_MUV_FLOOR,
                 acc_omegas=C.ACC_OMEGAS, minError=C.MIN_ERROR)
        h_key, om_key = _REFCOSMO_KEYS[name]
        d[h_key], d[om_key] = C.DATA_REF_COSMO
    if name == 'UVLF_HST_zle8_ST_Z21':
        d['hst_zle8_cut'] = C.HST_ZLE8_CUT
    if name == 'HaLF_JWST_Z21':
        d.update(kappa_ha_log=C.KAPPA_HA_LOG,
                 logsfr_piv_ha=C.LOGSFR_PIV_HA,
                 logsfr_piv_dust=C.LOGSFR_PIV_DUST, z_piv=C.Z_PIV,
                 aha_prior_mean=C.A_HA_PRIOR[0], aha_prior_sigma=C.A_HA_PRIOR[1],
                 aha_prior_z=C.A_HA_PRIOR_Z,
                 aha_prior_logsfr=C.A_HA_PRIOR_LOGSFR,
                 dkappa_prior_mean=C.DKAPPA_PRIOR[0],
                 dkappa_prior_sigma=C.DKAPPA_PRIOR[1])
    if name in ('HaLF_JWST_Z21', 'BalmerDec_JWST_Z21'):
        # the A_Ha tie (Flags.aha_tie) converts a galaxy's SFR into its UV
        # magnitude and A_UV, so the decrement module needs these two as well
        d.update(kappaUV=C.KAPPA_UV, mag_zp=C.MAG_ZP,
                 aha_tie_k1600=C.K_1600_CALZETTI)
    if name == 'BalmerDec_JWST_Z21':
        d.update(salpeter_shift=C.CHABRIER_TO_SALPETER,
                 logsfr_piv_dust=C.LOGSFR_PIV_DUST, z_piv=C.Z_PIV,
                 case_b=C.CASE_B_DECREMENT,
                 frac_err=C.DEC_FRAC_ERR, sigma_logsfr=C.SIGMA_LOGSFR_DEC,
                 natt_prior_mean=C.NATT_PRIOR[0],
                 natt_prior_sigma=C.NATT_PRIOR[1])
    if name in C.LENSED_IDS:
        d['minError_lensed'] = C.MIN_ERROR_LENSED
        d['lensed_ids'] = C.LENSED_IDS[name]
    return d


def install(flags: C.Flags, verbose: bool = True) -> None:
    """Copy modules into MontePython if absent, sync data, write every constant
    and switch from config.

    An installed module is NEVER overwritten. The .data values ARE rewritten
    every time, so a module left configured by a previous run cannot silently
    apply here.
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

    exp = C.experiments(flags)
    ids = C.dataset_ids(flags)
    var = set(C.declared(flags))

    # ---- sigma(z): which model, and is it live at all ----
    # fixed() pins whichever growth parameter the SOURCE run sampled, so the
    # pinned name identifies the source's model. This run's flags do not.
    _fixed = C.fixed(flags)
    _pinned = [m for m in C.SIGMA_Z_MODELS if C.sigma_z_name(m) in _fixed]
    assert len(_pinned) <= 1, f'two growth parameters pinned at once: {_pinned}'
    # ON when the parameter is SAMPLED or PINNED: the module must evaluate the
    # z-dependence in both cases. Not flags.dsig alone -- a pinned backbone
    # forces dsig=False, which would silently flatten sigma(z).
    _growth_on = bool(flags.dsig) or bool(_pinned)
    _mod = _pinned[0] if _pinned else flags.sigma_z_model
    if _pinned:
        # A pinned amplitude is meaningless without the form it was fitted
        # under: sigma_acc through the broken formula is a different model.
        _src = C.source_flag(flags.backbone_from, 'sigma_z_model', _mod)
        assert _src == _mod, (
            f'{flags.backbone_from} pins {C.sigma_z_name(_mod)} but its '
            f'manifest records sigma_z_model={_src!r}')
        _brk = C.source_flag(flags.backbone_from, 'sigma_break', 0.0)
    else:
        _brk = flags.sigma_break

    for name in exp:
        # GALLUMI is a different parametrisation with its own conventions;
        # config owns none of its constants.
        if not flags.gallumi:
            for key, val in config_constants(name).items():
                _set_attr(C.MP_LIK, name, key, val)

        if name.startswith('UVLF') or name == 'HaLF_JWST_Z21':
            if not flags.gallumi:
                _set_attr(C.MP_LIK, name, 'use_dsigma_MUV_dz', _growth_on)
                _set_attr(C.MP_LIK, name, 'use_mcz',
                          flags.mcz or 'dlog10Mc_dz' in _fixed)
                # repr(): the module reads a STRING. str() would write
                #   name.sigma_z_model = acc
                # which MontePython execs as a NameError, minutes into a launch.
                _set_attr(C.MP_LIK, name, 'sigma_z_model',   repr(_mod))
                _set_attr(C.MP_LIK, name, 'sigma_acc_index', flags.sigma_acc_index)
                # The last z_eff of the UV LF, from manifest_01.json. No literal
                # here on purpose: a hardcoded 12.5 is the drift data_fact
                # exists to prevent.
                _set_attr(C.MP_LIK, name, 'z_sigma_freeze',  C.z_uvlf_max())
                # sigma_break belongs in THIS branch, not the UVLF one: the HaLF
                # module reads it too. Written only for the UVLF modules once,
                # a pinned Halpha run evaluated the inherited slope linearly
                # from z = 5 instead of one-sided above the break.
                _set_attr(C.MP_LIK, name, 'sigma_break', _brk)

        if name.startswith('UVLF'):
            if not flags.gallumi:
                _set_attr(C.MP_LIK, name, 'use_dustz', flags.dustz)
                _set_attr(C.MP_LIK, name, 'use_dust_cullen', flags.dust_cullen)
        if name in ids:
            _set_attr(C.MP_LIK, name, 'dataset_ids', ids[name])
        if name in ('HaLF_JWST_Z21', 'BalmerDec_JWST_Z21'):
            _set_attr(C.MP_LIK, name, 'use_rdust', flags.rdust)
            # A_Ha tied to A_UV: (E_s/E_g, k(Ha)) of the chosen convention.
            # Written in every run, as zeros when the law is fitted, so the
            # module never reads a value left by a previous configuration.
            _es, _kha = C.AHA_TIE[flags.aha_tie] if flags.aha_tie else (0., 0.)
            _set_attr(C.MP_LIK, name, 'use_aha_tie', bool(flags.aha_tie))
            _set_attr(C.MP_LIK, name, 'aha_tie_es', _es)
            _set_attr(C.MP_LIK, name, 'aha_tie_kha', _kha)
        if name == 'BalmerDec_JWST_Z21':
            _set_attr(C.MP_LIK, name, 'use_beta1', flags.b1)
            # Per-row published errors. The combined Sandles+Tsujita input
            # carries them in column 6; the Sandles-only input does not. Without
            # this the flat rule would be applied to Tsujita's rows, whose
            # published sigmas span a factor 14, handing a fifth of the sample's
            # leverage on q to the one object that measures nothing.
            _set_attr(C.MP_LIK, name, 'use_row_sigma', flags.dec_tsujita)
            _dec = ('sandles_decrement_data.txt' if not flags.dec_tsujita else
                    'decrement_sandles_tsujita_nonpara.txt' if flags.tsu_nonpara else
                    'decrement_sandles_tsujita.txt')
            _set_attr(C.MP_LIK, name, 'data_file', repr(f'{C.DATA_DIR}/{_dec}'))
        if name == 'HaLF_JWST_Z21':
            _set_attr(C.MP_LIK, name, 'data_file', repr(f'{C.DATA_DIR}/HaLF.txt'))
            # bright-end cut: LOGL_MAX in every run but the 42.5 variant (paper Sec. IV B)
            _set_attr(C.MP_LIK, name, 'logL_max', flags.half_logl_max)
            _set_attr(C.MP_LIK, name, 'use_aha_prior', flags.aha_prior)
            # The dkappa Gaussian is a SWITCH, off by default. Applied
            # unconditionally it would bind against a posterior of width ~0.15 and
            # condition every xi_ion statement on a prior.
            _set_attr(C.MP_LIK, name, 'use_dkappa_prior', flags.dkappa_prior)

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
    still visible to the likelihood through data.mcmc_parameters, which is what
    the Halpha sector needs: the backbone enters SFR(Mh,z) but is not refitted
    from Halpha data.
    """
    txt = open(param_path).read()
    for name, val in values.items():
        # tolerant of trailing whitespace or a trailing comment
        pat = rf"^data\.parameters\['{re.escape(name)}'\] *= *\[[^\]]*\].*$"
        rep = (f"data.parameters['{name}'] = [{val:.6g}, None, None, 0, 1, "
               "'nuisance']")
        txt, n = re.subn(pat, rep, txt, flags=re.M)
        if n != 1:
            cand = [l for l in txt.splitlines() if f"'{name}'" in l]
            raise AssertionError(
                f'{name}: pattern matched {n} lines in {param_path}\n'
                f'  pattern: {pat}\n'
                + ''.join(f'  candidate: {c!r}\n' for c in cand[:4]))
    open(param_path, 'w').write(txt)


def declared_block(flags):
    """The parameters write_param_file must declare BEYOND the backbone block.

    Everything config declares: sampled, pinned at a source chain's medians, or
    pinned at a config literal. Two kinds reach the .param ONLY through here and
    would otherwise be silently absent, leaving _pin_fixed nothing to rewrite
    and killing the run at launch:

      INHERITED  dsigma_MUV_dz, dlog10Mc_dz -- in neither BACKBONE_PARS nor
                 varying(), so they arrive through fixed()
      LITERAL    p_Ha under fix_pHa -- in neither, so it arrives through
                 pinned_literals()

    A pure function of config, with no MontePython or CLASS import, so
    tests/test_conventions.py can lift and call it on a fresh clone.
    """
    return {k: v for k, v in C.declared(flags).items()
            if flags.gallumi or k not in C.BACKBONE_PARS}


def write_inputs(flags: C.Flags, tag: str, seed_from=None,
                 verbose: bool = True) -> tuple:
    """Write the three MontePython inputs from a single parameter dict.

    seed_from: tag, or LIST of tags, of converged runs whose posterior MEDIANS
    seed the start point for the parameters they share with this one. Medians
    rather than best fits, because several parameters are prior-edge piled and
    their best-fit sample is not representative. With a list, later tags
    override earlier ones. Seeding only shortens burn-in; it cannot bias a
    converged chain.

    A run seeded from, or PINNED to, a chain fitted under different frozen
    conventions is a different model: the pinning source’s conventions are checked below; 
    a seed source is not checked, because seeds only set starting values.
    """
    var = C.varying(flags)          # sampled
    fix = C.fixed(flags)            # declared, pinned at the SOURCE chain's medians
    lit = C.pinned_literals(flags)  # declared, pinned at a LITERAL from config
    param = f'{C.ANALYSIS_DIR}/{tag}.param'
    # extra_pars must carry the FIXED block too: write_param_file emits
    # BACKBONE_PARS automatically, but an inherited dsigma_MUV_dz or
    # dlog10Mc_dz is in neither BACKBONE_PARS nor varying(), so without this it
    # is never declared and _pin_fixed has nothing to pin.
    #
    # GALLUMI replaces the backbone wholesale, and three of its names collide
    # with BACKBONE_PARS under DIFFERENT boxes. Suppress the automatic ASTRO
    # block there and pass the whole declared set through extra_pars, so
    # varying() alone dimensions the .param, the covmat and the bestfit.
    mt.write_param_file(param, case='astro', experiments=C.experiments(flags),
                        astro_pars={} if flags.gallumi else None,
                        extra_pars=declared_block(flags))
    if fix:
        src_tag = flags.backbone_from
        # The pinned values ARE the source run's posterior, so the source must
        # have been fitted under the CURRENT frozen conventions. load() does not
        # check this; without the guard 04 would silently pin a backbone fitted
        # at another kappa_UV or likelihood version.
        mf = f'{C.CHAIN_DIR}/{C.resolve_tag(src_tag)}/manifest.json'
        assert os.path.exists(mf), f'{src_tag}: no manifest, cannot verify its conventions'
        m = json.load(open(mf))
        # only the conventions the SOURCE depends on: a UV-only backbone is not
        # invalidated by a change in the line sector
        want = C.conventions_for(m['flags']['sector'])
        have = m['conventions']
        bad = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
        assert not bad, (f'{src_tag} was fitted under other frozen conventions {bad}: '
                         're-run it before pinning to it')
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
    if lit:
        # A literal from config, not a chain median: no source run has to exist.
        _pin_fixed(param, lit)
        if verbose:
            for k, v in lit.items():
                print(f'{k} HELD at the config value {v:+.4f} '
                      f'(Flags.fix_pHa; the tag records it)')
    txt = open(param).read()
    # A switchable parameter must be DECLARED when it is sampled OR pinned --
    # the likelihood reads it either way.
    for k in ('r_dust', 'beta1', 'dsigma_MUV_dz', 'dlog10Mc_dz', 'p_Ha'):
        want = k in var or k in fix or k in lit
        assert (f"data.parameters['{k}']" in txt) == want, (
            f'{k}: declared={f"data.parameters[{k!r}]" in txt} but '
            f'sampled={k in var}, pinned={k in fix or k in lit}')
    assert "data.cosmo_arguments['output'] = 'mPk'" in txt, \
        '.param file has no mPk output -- CLASS would compute no power spectrum'

    assert not (set(var) & (set(fix) | set(lit))), \
        'a parameter cannot be both sampled and pinned'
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
    """Chains + column map for a tag, through config.resolve_tag.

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
    startup -- CLASS initialisation plus each likelihood's __init__ -- of order
    20 s. Two runs and a finite difference cancel the constant exactly:

        s_per_step = (t(n_hi) - t(n_lo)) / (n_hi - n_lo)

    n_lo and n_hi must be far enough apart that the DIFFERENCE is well above
    timing noise; the assertion refuses to return a number built on noise.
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

    launch_if_absent=True means a first run on an empty folder starts without
    force=True, so a fresh clone works with "run all cells". force=True on a
    POPULATED folder archives the existing chains first.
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