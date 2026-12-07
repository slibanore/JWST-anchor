"""
tests/test_conventions.py -- the conventions everything downstream assumes.

Pure: no CLASS, no MontePython, no chains, no data files. Runs in under a
second, so it can be the first thing anyone runs on a fresh clone.

    pytest tests/test_conventions.py -v
    python tests/test_conventions.py

Every check here guards against a mistake that raises no error: a constant
defined twice with two values; a
switchable parameter that stayed in `use_nuisance` after leaving the .param
file; the doublet factor applied to the wrong oxygen line; f_Halpha moved
between the variance and the standard deviation. Each produces plausible,
wrong numbers.
"""
import os
import re
import sys

import dataclasses as _dc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C                                          # noqa: E402
import src.model as mz                                      # noqa: E402


# ---------------------------------------------------------------- constants
def test_constants_have_one_definition():
    """model.py imports its constants from config; if anyone re-forks a value,
    the two definitions drift and nothing complains."""
    pairs = [('ALPHA_ACCRETION', mz.ALPHA_ACCRETION, C.ALPHA_ACCRETION),
             ('CASE_B_DECREMENT', mz.CASE_B_DECREMENT, C.CASE_B_DECREMENT),
             ('KAPPA_UV', mz.KAPPA_UV, C.KAPPA_UV),
             ('MAG_ZP', mz.MAG_ZP, C.MAG_ZP),
             ('KAPPA_FID_LOG', mz.KAPPA_FID_LOG, C.KAPPA_HA_LOG),
             ('LOGSFR_PIV', mz.LOGSFR_PIV, C.LOGSFR_PIV_HA),
             ('SFR_PIV_ZSFR', mz.SFR_PIV_ZSFR, C.LOGSFR_PIV_RATIO),
             ('R3R2_SFR_PIV', mz.R3R2_SFR_PIV, C.LOGSFR_PIV_RATIO),
             ('R3R2_Z_PIV', mz.R3R2_Z_PIV, C.Z_PIV)]
    bad = [(n, a, b) for n, a, b in pairs if a != b]
    assert not bad, f'constants disagree between model and config: {bad}'


def test_all_z_trends_share_one_pivot():
    """alpha2, beta1, Z2, a2, b2 and dsigma/dz all pivot at z = 5. A parameter
    fitted at one pivot and evaluated at another is silently wrong."""
    assert C.Z_PIV == 5.0
    assert mz.R3R2_Z_PIV == C.Z_PIV


def test_case_b_is_fixed_not_sampled():
    """The intrinsic decrement is fixed at the Case B value; only its residual
    z-trend (beta1) is fitted."""
    assert mz.CASE_B_DECREMENT == 2.86
    for f in (C.Flags(sector='joint'), C.Flags(sector='halpha')):
        assert 'D0' not in C.declared(f) and 'beta0' not in C.declared(f)


def test_retired_parameters_are_gone():
    """Q, Mturn_fixed and the mass-dependent dsigma_MUV_dlogMh are not part of
    the model. A reference to them means some code path still expects them."""
    for name in ('Q', 'Mturn_fixed', 'dsigma_MUV_dlogMh'):
        assert not hasattr(mz, name), f'{name} survives in model.py'
    for f in (C.Flags(sector='joint'), C.Flags(sector='uvlf'),
              C.Flags(sector='halpha')):
        assert 'dsigma_MUV_dlogMh' not in C.declared(f)


def test_likelihood_data_constants_match_config():
    """The .data files carry constants that MUST equal the config values -- they
    are read by MontePython, not by anything that imports config, so a change in
    config would otherwise silently fail to propagate. salpeter_shift is the
    dangerous one: it converts the decrement sample's SFR scale, and a mismatch
    would shift the whole dust sector without any error."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return                                    # modules not present in this checkout
    # EVERY constant a module reads that config owns, sfe_z_piv included: a
    # mismatch would put the star-formation pivot of the .data files and of the
    # model at different redshifts.
    want = {'salpeter_shift': C.CHABRIER_TO_SALPETER,
            'alpha_accretion': C.ALPHA_ACCRETION,
            'kappaUV': C.KAPPA_UV,
            'kappa_ha_log': C.KAPPA_HA_LOG,
            'mag_zp': C.MAG_ZP,
            'rho_crit': C.RHO_CRIT,
            'sfe_z_piv': C.SFE_Z_PIV,
            'z_piv_sigma': C.Z_PIV,
            'z_piv': C.Z_PIV,
            'logsfr_piv_ha': C.LOGSFR_PIV_HA,
            'logsfr_piv_dust': C.LOGSFR_PIV_DUST,
            'case_b': C.CASE_B_DECREMENT,
            'frac_err': C.DEC_FRAC_ERR,
            'sigma_logsfr': C.SIGMA_LOGSFR_DEC,
            'sigma_MUV_floor': C.SIGMA_MUV_FLOOR,
            'hst_zle8_cut': C.HST_ZLE8_CUT,
            'minError': C.MIN_ERROR,
            'minError_lensed': C.MIN_ERROR_LENSED,
            'natt_prior_mean': C.NATT_PRIOR[0],
            'natt_prior_sigma': C.NATT_PRIOR[1],
            'aha_prior_mean': C.A_HA_PRIOR[0],
            'aha_prior_sigma': C.A_HA_PRIOR[1],
            'aha_prior_z': C.A_HA_PRIOR_Z,
            'aha_prior_logsfr': C.A_HA_PRIOR_LOGSFR,
            'dkappa_prior_sigma': C.DKAPPA_PRIOR[1],
            'aha_tie_k1600': C.K_1600_CALZETTI}
    seen = {}
    for name in os.listdir(root):
        f = os.path.join(root, name, f'{name}.data')
        if not os.path.exists(f):
            continue
        for line in open(f):
            line = line.strip()
            if line.startswith('#') or '=' not in line:
                continue
            key, val = line.split('=', 1)
            key = key.split('.')[-1].strip()
            if key in want:
                # strip an inline comment: the .data format allows one, and
                # several of these constants carry the reason for their value
                got = float(val.split('#')[0].strip())
                  # RELATIVE tolerance: an absolute one would accept ANY
                  # kappaUV ~ 1e-28
                assert np.isclose(got, want[key], rtol=1e-9, atol=0.), (                    f'{name}.data: {key} = {got} but config has {want[key]}')
                seen.setdefault(key, []).append(name)
    for key in ('salpeter_shift', 'sfe_z_piv', 'frac_err', 'sigma_logsfr'):
        assert key in seen, f'{key} not found in any .data file'
    # constants shared by several modules must agree with each other too
    for key in ('alpha_accretion', 'rho_crit'):
        assert len(seen.get(key, [])) >= 2, f'{key} appears in fewer modules than expected'


def test_committed_data_files_carry_no_run_state():
    """A committed .data must not assert one run's configuration: launch.install
    rewrites data_file, dataset_ids and every use_* switch from config.Flags, so
    a stale value in the repo looks authoritative while being ignored -- or, if
    the install step is skipped, silently applies."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return
    bad = []
    for name in os.listdir(root):
        f = os.path.join(root, name, f'{name}.data')
        if not os.path.exists(f):
            continue
        for i, line in enumerate(open(f), 1):
            if line.strip().startswith('#'):
                continue
            if 'omegab_BBN' in line:
                bad.append(f'{name}.data:{i} BBN prior')
            if '/mnt/' in line or '/home/' in line:
                bad.append(f'{name}.data:{i} absolute path')
    assert not bad, bad


def test_param_declares_everything_fixed():
    """Everything config declares must reach the .param.

    write_param_file emits BACKBONE_PARS plus extra_pars, and TWO kinds of
    parameter arrive only through extra_pars: INHERITED ones (dsigma_MUV_dz,
    dlog10Mc_dz), which are in neither BACKBONE_PARS nor varying(), and
    LITERALS (p_Ha under fix_pHa). Either omission leaves _pin_fixed nothing to
    rewrite and the run dies at launch.

    This checks launch.declared_block's OUTPUT, not the source text, so that a
    rewording of the expression is not reported as a missing declaration. The function is lifted
    from source rather than imported because launch pulls in CLASS, and these
    suites must run on a fresh clone.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    blk = _fn_from_source(os.path.join(root, 'src', 'launch.py'),
                          'declared_block', extra={'C': C})
    for f in (C.BASELINE_UVLF, C.BASELINE_HALPHA, C.BASELINE_JOINT,
              _dc.replace(C.BASELINE_HALPHA, fix_pHa=True),
              _dc.replace(C.BASELINE_JOINT, fix_pHa=True),
              C.Flags(sector='uvlf', dsig=True, sigma_z_model='broken',
                      sigma_break=8.0)):
        out = blk(f)
        # The pinned BACKBONE is emitted by write_param_file's own block, so it
        # must NOT appear here -- a duplicate row would be declared twice. What
        # must appear is everything else config declares.
        for k in C.fixed(f):
            if k in C.BACKBONE_PARS and not f.gallumi:
                assert k not in out, (
                    f'{C.make_tag(f)}: backbone {k} declared twice')
                continue
            assert k in out, f'{C.make_tag(f)}: inherited {k} never declared'
        for k in C.pinned_literals(f):
            assert k in out, f'{C.make_tag(f)}: literal {k} never declared'
        for k in C.varying(f):
            if f.gallumi or k not in C.BACKBONE_PARS:
                assert k in out, f'{C.make_tag(f)}: sampled {k} never declared'
        # write_param_file needs a full row for every one of them
        for k, v in out.items():
            assert len(v) == 5, (
                f'{C.make_tag(f)}: {k} declared as {v!r}, not a '
                '(start, lo, hi, sigma, scale) row')
        # sigma_acc / dsigma_MUV_dz are the case this test exists for: pinned,
        # NOT backbone, and reachable only through extra_pars
        if C.sigma_z_name(f.sigma_z_model) in C.fixed(f):
            assert C.sigma_z_name(f.sigma_z_model) in out, (
                f'{C.make_tag(f)}: the inherited growth parameter is not '
                'declared, so _pin_fixed cannot hold it and the scatter would '
                'be flat')


def test_pinned_sigma_inherits_its_form():
    """A pinned dsigma_MUV_dz is meaningless without the form it was fitted
    under. Flags(sector='halpha') normalises sigma_break to 0, so without this
    inheritance a slope fitted one-sided would be applied linearly -- 37 per
    cent wrong in sigma at z = 6.3, silently."""
    f = C.Flags(sector='halpha', backbone_from='uvlf_dsigB8_dustz')
    assert f.sigma_break == 0.0, 'the halpha flags normalise it away, as intended'
    # so launch and figures must read the SOURCE flag instead
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lg = open(os.path.join(root, 'src', 'launch.py')).read()
    assert "C.source_flag(flags.backbone_from, 'sigma_break'" in lg, (
        "the broken form's break redshift must still be inherited: chains run "
        'under the broken form are read by pinned Halpha runs')
    assert "C.source_flag(flags.backbone_from, 'sigma_z_model'" in lg, (
        'launch must inherit the sigma(z) MODEL from the source manifest as '
        'well as the amplitude. fixed() pins whichever growth parameter the '
        'source sampled; applying a pinned sigma_acc through the broken '
        'formula is a different model, not a small error')
    fg = open(os.path.join(root, 'src', 'figures.py')).read()
    assert "source_flag(run.flags.get('backbone_from'" in fg
    assert hasattr(C, 'source_flag')


def test_sigma_break_form():
    """The one-sided form exists so that the low-z data CANNOT set the slope:
    below the break the parameter has no effect at all. That is a structural
    decoupling, stronger than the reduced correlation it also produces
    (|r| with dlog10eps*/dz falls from 0.97 to 0.93)."""
    s0, ds = 0.737, 0.20
    # linear: acts everywhere, including below the pivot
    assert mz.sigma_MUV_of_z(4., s0, ds, 0.) < s0
    assert mz.sigma_MUV_of_z(9., s0, ds, 0.) > s0
    # one-sided at 8: flat below, rising above
    for z in (3., 5., 7.9, 8.):
        assert mz.sigma_MUV_of_z(z, s0, ds, 8.) == s0, z
    assert mz.sigma_MUV_of_z(12.5, s0, ds, 8.) > mz.sigma_MUV_of_z(9., s0, ds, 8.)
    # ds = 0 reduces to a constant under EITHER form
    for brk in (0., 8.):
        assert mz.sigma_MUV_of_z(12.5, s0, 0., brk) == s0
    # the floor bites and is the SAME number the modules use
    assert mz.sigma_MUV_of_z(12.5, 0.1, -0.5, 0.) == C.SIGMA_MUV_FLOOR
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return
    for name in os.listdir(root):
        d = os.path.join(root, name, f'{name}.data')
        if not os.path.exists(d):
            continue
        t = open(d).read()
        m = re.search(rf'{name}\.sigma_MUV_floor\s*=\s*([\d.]+)', t)
        if m:
            assert float(m.group(1)) == C.SIGMA_MUV_FLOOR, name
            assert f'{name}.sigma_break' in t, f'{name}: floor but no sigma_break'


def test_hst_zmin_removed():
    """hst_zmin is not a flag; it must not appear in a .data where launch would
    never set it."""
    assert not hasattr(C.Flags(sector='uvlf'), 'hst_zmin')
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return
    for name in os.listdir(root):
        for f in ('__init__.py', f'{name}.data'):
            p_ = os.path.join(root, name, f)
            if os.path.exists(p_):
                assert 'zmin' not in open(p_).read(), f'{name}/{f}'


def test_beta_extrapolation_matches_the_table():
    """The z > 8 undusting continues the SAME relation: beta(-19.5) with the
    blueing rate of the last tabulated interval, dbeta/dMUV held at its z = 8
    value. Both are read from the data file, so this test pins the arithmetic
    rather than a hardcoded number. Independent check: at MUV = -19.5 it gives
    beta = -2.21 to -2.49 over z = 9-12.5, bracketing the median beta = -2.2
    measured for JADES z ~ 9-12 dropouts."""
    f = os.path.join(C.MP_DIR, 'data', 'UVLF', 'Beta_parameters.txt')
    if not os.path.exists(f):
        return
    b = np.loadtxt(f, unpack=True)
    zmax = float(b[0][-1])
    dbdz = float((b[1][-1] - b[1][-2]) / (b[0][-1] - b[0][-2]))
    assert abs(zmax - 8.0) < 1e-9, 'the tabulation no longer ends at z = 8'
    assert dbdz < 0, 'beta must get BLUER with redshift'
    for z, want in ((9.0, -2.21), (12.5, -2.49)):
        assert abs((b[1][-1] + dbdz * (z - zmax)) - want) < 0.02, z
    # the correction must VANISH where beta crosses the Overzier zero point
    A0 = -(4.54 + 0.2 * np.log(10) * (2.07**2) * (0.34**2)) / 2.07
    assert abs(A0 + 2.303) < 0.002, 'the A_UV zero point moved'


def test_dustz_is_off_by_default_and_switchable():
    """dustz changes the DATA, not the model, so it must be explicit: a run with
    it on is not comparable with one without, and the tag records which."""
    assert C.Flags(sector='uvlf').dustz is False
    assert 'dustz' in C.make_tag(C.Flags(sector='uvlf', dustz=True))
    assert C.Flags(sector='halpha', dustz=True) == C.Flags(sector='halpha')
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return
    for name in os.listdir(root):
        ini = os.path.join(root, name, '__init__.py')
        if not os.path.exists(ini) or 'def AUV' not in open(ini).read():
            continue
        src = open(ini).read()
        assert 'self.use_dustz' in src, f'{name}: AUV ignores the switch'
        assert 'if z < 2.5 and z > 8' not in src, f'{name}: hardcoded z > 8 cut survives'
        assert f'{name}.use_dustz' in open(
            os.path.join(root, name, f'{name}.data')).read()


def test_aha_prior_is_optional_and_declared():
    """The HaLF constrains only the PRODUCT (L_Ha/SFR)_int x 10^(-0.4 A_Ha), so
    an external anchor on A_Ha is what separates dust from calibration. It must
    be OFF by default and recorded in the tag: a run with it is not comparable
    with one without, and the difference between the two IS the result."""
    assert C.Flags(sector='halpha').aha_prior is False
    assert 'aha' in C.make_tag(C.Flags(sector='halpha', aha_prior=True))
    assert 'aha' in C.make_tag(C.Flags(sector='joint', aha_prior=True))
    # OFF in every Paper I run: the baselines must not switch it back on
    for f in (C.BASELINE_HALPHA, C.BASELINE_JOINT, *C.PAPER_RUNS.values()):
        assert not f.aha_prior, ('a Paper I run uses the A_Ha prior', C.make_tag(f))
    # if ever switched on, it acts where Covelo-Paz+25 measure it (their median
    # detected galaxy, SFR = 10 Msun/yr = 10^-41.36 L_Ha in their calibration),
    # NOT at our pivot: it then constrains A1 + 0.26 q, not A1 alone
    assert abs(C.A_HA_PRIOR_LOGSFR - (1. + 41.36 - C.KAPPA_HA_LOG)) < 0.005, C.A_HA_PRIOR_LOGSFR
    # meaningless without Halpha data
    assert C.Flags(sector='uvlf', aha_prior=True) == C.Flags(sector='uvlf')
    # the width must stay generous: the dominant systematic is the assumed
    # nebular-to-stellar reddening ratio, which differs by ~2x between the
    # papers, so a tight prior would assert more than the literature supports
    mean, sig = C.A_HA_PRIOR
    assert 0.3 <= mean <= 0.7 and sig >= 0.25, (
        'A_Ha prior moved off its published motivation')
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst', 'HaLF_JWST_Z21')
    if not os.path.isdir(root):
        return
    src = open(os.path.join(root, '__init__.py')).read()
    d = open(os.path.join(root, 'HaLF_JWST_Z21.data')).read()
    assert 'self.use_aha_prior' in src, 'the likelihood ignores the switch'
    for a in ('use_aha_prior', 'aha_prior_mean', 'aha_prior_sigma',
              'aha_prior_z', 'aha_prior_logsfr'):
        assert f'HaLF_JWST_Z21.{a}' in d, f'.data does not declare {a}'
    # the prior must ADD to the log-likelihood, not replace the chi2 term
    assert '+ lnprior' in src


def test_error_floors_are_declared_and_lensed_is_larger():
    """Every lensed dataset here has published errors that OMIT the
    magnification systematic (Bouwens+22 Table 4 footnote; Fu+25; Atek+26 quote
    identical errors for three lensing models differing by up to 0.38 dex), so
    they get a larger floor.

    ARITHMETIC. Half the median GLIMPSE model-to-model spread is 0.09 dex, which
    as a FRACTIONAL error is ln(10) * 0.09 = 0.21, i.e. 21 per cent. 21 per cent rounds to the blank-field floor, so 0.30
    is a deliberate round-UP covering the two lensed sets whose magnification
    systematic is not quantified at all, and must be described as such rather
    than as "measured"."""
    assert C.MIN_ERROR_LENSED > C.MIN_ERROR
    assert 0.25 <= C.MIN_ERROR_LENSED <= 0.35, 'lensed floor moved off its motivation'
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return
    for name in sorted(os.listdir(root)):
        ini = os.path.join(root, name, '__init__.py')
        dat = os.path.join(root, name, f'{name}.data')
        if not os.path.exists(ini):
            continue
        src, d = open(ini).read(), open(dat).read()
        for attr in set(re.findall(r'self\.(minError\w*|lensed_ids)', src)):
            assert f'{name}.{attr}' in d, f'{name}: reads {attr}, .data does not declare it'
        if 'lensed_ids' in src:
            m = re.search(rf'{name}\.minError_lensed\s*=\s*([\d.]+)', d)
            assert m and float(m.group(1)) == C.MIN_ERROR_LENSED, (
                f'{name}.data lensed floor disagrees with config')
        m = re.search(rf'{name}\.minError\s*=\s*([\d.]+)', d)
        if m:
            assert float(m.group(1)) == C.MIN_ERROR, f'{name}.data floor != config'


def test_one_class_configuration():
    """ONE CLASS settings dict, config.CLASS_ARGS, read by chains (to write the
    .param) and by model.run_CLASS_z21. Two copies could drift, and then the
    sigma(M) behind the MCMC and behind every figure would differ
    with nothing to flag it."""
    assert 'P_k_max_1/Mpc' in C.CLASS_ARGS, 'the CLASS key needs a slash, not _'
    assert 'P_k_max_1_Mpc' not in C.CLASS_ARGS
    assert C.CLASS_ARGS['output'] == 'mPk', 'stored UNQUOTED; quoting is at write time'
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ch = open(os.path.join(root, 'src', 'chains.py')).read()
    md = open(os.path.join(root, 'src', 'model.py')).read()
    assert 'from config import CLASS_ARGS' in ch, 'chains defines its own again'
    assert 'CLASS_ARGS = {' not in ch
    assert "'P_k_max_1/Mpc': 500." not in md, 'model hardcodes CLASS settings again'


def test_parameter_tables_are_not_duplicated():
    """chains.write_param_file emits the backbone block from chains.ASTRO_PARS
    while the manifest records config.BACKBONE_PARS. When those were two
    separate dicts, a prior changed in config silently did not reach the .param
    file -- the local Halpha table still held A_piv at (-2, 4) long after the box
    had been widened and then replaced. They must be the same object."""
    # chains.py no longer imports classy, but its other imports (matplotlib,
    # scipy) may be missing in a bare environment: check the source then.
    try:
        import src.chains as mt
        assert mt.ASTRO_PARS is C.BACKBONE_PARS
        assert not hasattr(mt, 'HA_DEC_PARS'), (
            'a second Halpha parameter table has reappeared in chains.py')
    except ImportError:
        src = open(os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), 'src', 'chains.py')).read()
        assert 'from config import BACKBONE_PARS as ASTRO_PARS' in src
        assert 'HA_DEC_PARS = {' not in src


def test_bbn_prior_not_declared():
    """The GALLUMI BBN prior on omega_b is removed: with cosmology fixed it is a
    constant offset that made the reported UVLF chi2 not purely a UVLF statistic.

    The term lived in two places: hardcoded in the GALLUMI likelihood source and
    declared as `omegab_BBN*` in the .data. Notebook 02's strip_bbn() edits the
    sources; this test verifies the result in both places.
    """
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return
    bad = []
    for name in sorted(os.listdir(root)):
        for fn in ('__init__.py', f'{name}.data'):
            p_ = os.path.join(root, name, fn)
            if not os.path.exists(p_):
                continue
            for i, line in enumerate(open(p_).read().splitlines(), 1):
                if line.strip().startswith('#'):
                    continue
                if 'omegab_BBN' in line:
                    bad.append(f'{name}/{fn}:{i}')
                if 'chisq +=' in line and 'omega_b' in line:
                    bad.append(f'{name}/{fn}:{i} (chi2 term)')
    assert not bad, f'BBN prior survives in: {bad}'


# ---------------------------------------------------------------- oxygen lines
def test_doublet_asymmetry():
    """R3 is the [OIII]5007 line ALONE, so consumers add the unresolved-doublet
    factor. R2 is ALREADY the [OII]3727 doublet sum, so it must NOT receive one.
    Getting this backwards shifts a line by 0.126 dex with no error."""
    assert abs(C.LOG_OIII_DOUBLET - np.log10(1. + 1. / 2.98)) < 1e-9
    src = open(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'src', 'model.py')).read()
    body = src.split('def r2_direct')[1].split('def ')[0]
    assert 'DOUBLET' not in body, 'r2_direct must not apply a doublet factor'


def test_direct_ratio_relations_are_linear_and_pivoted():
    a = (0.793, 0.086, -0.009)
    b = (-0.013, 0.277, -0.156)
    # at the pivot the relation returns its normalisation exactly
    assert abs(mz.r3_direct(C.LOGSFR_PIV_RATIO, C.Z_PIV, *a) - a[0]) < 1e-12
    assert abs(mz.r2_direct(C.LOGSFR_PIV_RATIO, C.Z_PIV, *b) - b[0]) < 1e-12
    # and is linear in both regressors
    d_sfr = mz.r3_direct(1.6, C.Z_PIV, *a) - mz.r3_direct(0.6, C.Z_PIV, *a)
    d_z = mz.r3_direct(C.LOGSFR_PIV_RATIO, 6.0, *a) - a[0]
    assert abs(d_sfr - a[1]) < 1e-12 and abs(d_z - a[2]) < 1e-12
    # aq is part of R3 and is applied INSIDE r3_direct, never added by each
    # caller -- figures appended `aq * u**2` to the
    # return value while forecast wrote the quadratic inline -- so log R3 had
    # two implementations. aq defaults to 0, which is what keeps the linear
    # checks above meaningful.
    aq, u = -0.037, 1.5 - C.LOGSFR_PIV_RATIO
    assert abs(mz.r3_direct(1.5, C.Z_PIV, *a, aq)
               - (mz.r3_direct(1.5, C.Z_PIV, *a) + aq * u**2)) < 1e-12
    # and the LOCAL slope, which is what enters p_eff and the scatter budget
    assert abs(mz.dr3_dlogsfr(1.5, a[1], aq) - (a[1] + 2 * aq * u)) < 1e-12
    assert abs(mz.dr3_dlogsfr(1.5, a[1]) - a[1]) < 1e-12


def test_direct_route_declares_its_validity_range():
    """Unlike sanders_R3, the direct relation is linear in z with NO boundary
    freeze. Zeus21 evaluates the model to z ~ 35, where extrapolating b2 would
    drive R2 down by ~4 dex, so consumers must clip -- which they can only do if
    the range is exported."""
    assert mz.R3R2_ZRANGE[0] < 4.0 < 9.0 <= mz.R3R2_ZRANGE[1] + 0.2
    assert mz.R3R2_SFRRANGE[0] < 0.6 < mz.R3R2_SFRRANGE[1]


def test_sanders_coefficients_match_the_paper():
    """Sanders+24 Table 2, retained for the metallicity route and the two-route
    comparison. x = clip(12+log(O/H) - 8, -0.6, 0.3)."""
    x = -0.2
    assert abs(mz.sanders_R3(8. + x) - (0.834 - 0.072 * x - 0.453 * x**2)) < 1e-9
    assert abs(mz.sanders_R2(8. + x) - (0.067 + 1.069 * x)) < 1e-9
    # the clip: outside the validity window the ratio freezes. (Compared with a
    # tolerance, not ==: 8.0 - 0.6 lands one ulp INSIDE the boundary, so exact
    # equality with the clipped value fails for a reason that is not physics.)
    lo, hi = mz.SANDERS_X_RANGE
    assert abs(mz.sanders_R3(8. - 1.0) - mz.sanders_R3(8. + lo)) < 1e-12
    assert abs(mz.sanders_R2(8. + 1.0) - mz.sanders_R2(8. + hi)) < 1e-12
    # and the frozen value is the boundary value, not zero or NaN
    assert np.isfinite(mz.sanders_R3(6.0)) and np.isfinite(mz.sanders_R2(9.5))


# ---------------------------------------------------------------- pure algebra
def test_every_attribute_a_module_reads_is_declared():
    """Every self.X a likelihood reads must be either assigned inside the module
    or declared in its .data. MontePython raises AttributeError otherwise --
    minutes into a launch, after the smoke test has written files.

    This is the generic form of the rename check: if __init__.py reads
    self.use_alpha2 while the .data declares use_rdust, the name appears in
    neither place and is caught here. A test keyed on a fixed list of switch
    names cannot see that, because the stale name is not on the list."""
    import ast as _ast
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return
    for name in sorted(os.listdir(root)):
        ini = os.path.join(root, name, '__init__.py')
        dat = os.path.join(root, name, f'{name}.data')
        if not os.path.exists(ini):
            continue
        tree = _ast.parse(open(ini).read())
        reads, assigned = set(), set()
        for x in _ast.walk(tree):
            if isinstance(x, _ast.Attribute) and isinstance(x.value, _ast.Name) \
                    and x.value.id == 'self':
                (assigned if isinstance(x.ctx, _ast.Store) else reads).add(x.attr)
            elif isinstance(x, _ast.FunctionDef):
                assigned.add(x.name)
        declared = set(re.findall(rf'^{name}\.(\w+)', open(dat).read(), re.M))
        # names inherited from montepython's Likelihood base class
        BASE = {'need_cosmo_arguments', 'name', 'path', 'data_directory'}
        missing = sorted(reads - assigned - declared - BASE)
        assert not missing, (
            f'{name} reads self.{missing} but they are neither assigned in the '
            'module nor declared in its .data -- MontePython will raise '
            'AttributeError at runtime')


def test_install_writes_every_switch_each_module_reads():
    """launch.install writes the .data switches inside branches keyed on the
    module NAME. A switch in the wrong branch is written for some modules and
    not others, and the module that misses it silently keeps the committed
    default. That is how a pinned Halpha run evaluated an inherited sigma(z)
    slope linearly from z = 5 instead of one-sided above z = 8.

    Checking that the string appears somewhere in install() is not enough --
    it does, in the wrong branch. So RUN install() against a recording stub and
    look at what each module would actually receive.
    """
    try:
        import src.launch as L
    except ImportError:
        return                    # launch imports chains, which needs classy
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lik = os.path.join(root, 'likelihoods_jwst')
    if not os.path.isdir(lik):
        return
    # An EXEMPTION list, not a whitelist. A whitelist cannot see a switch
    # nobody remembered to add: use_row_sigma was read by BalmerDec, written by
    # nothing, and invisible here, so turning on dec_tsujita swapped the data
    # file and silently kept the flat error rule. Everything a module reads is
    # now checked unless it is exempted deliberately.
    EXEMPT = {
        # genuine zeus21 / Sheth-Tormen constants, which config does not own
        'c', 'MpcToKm', 'yrTos', 'AST', 'aST', 'pST', 'deltaST', 'z_max_pk',
        # module internals and methods
        'points', 'weights', 'Mhalos', 'zs', 'zbins', 'raw0', 'C',
        'z', 'logsfr', 'logD_obs', 'sig_logD', 'UVLF_HST', 'UVLF_JWST',
        'UVLF_data', 'betainterp', 'dbetadMUVinterp', 'zmax_beta',
        'row_nodes', 'row_glw', 'z_nodes', '_cosmo_key', '_hmf_cache',
        'AUV', 'Matom', 'Hub_invyr', 'HMF', 'MUV_of_Mh_vec',
        'logSFR_of_Mh_vec', 'sigma_MUV_of_z', 'first_integrand',
        'betaAverage', 'rcomoving', 'integrator', 'AP_effect', 'dVdz',
        '_build', 'loglkl', 'need_cosmo_arguments', 'data_file',
        'A_tie', 'dA_tie',          # the tied A_Ha per decrement galaxy
    }
    written = {}
    saved = (L._set_attr, L.shutil.copytree, L.shutil.copy, L.os.makedirs)

    def rec(rootdir, name, key, value):
        written.setdefault(name, set()).add(key)

    # stub EVERY filesystem call install() makes. Stubbing only some of them
    # made this test skip silently on a machine without the data tree -- it
    # reported PASS while checking nothing, which is worse than failing.
    L._set_attr = rec
    L.shutil.copytree = lambda *a, **k: None
    L.shutil.copy = lambda *a, **k: None
    L.os.makedirs = lambda *a, **k: None
    # NOT os.path.exists: config.source_has_par uses it to decide whether a
    # manifest is readable, and faking it makes json.load fail on a file that
    # is not there. copytree is stubbed, so a missing module is harmless.
    try:

        cases = [C.Flags(sector='halpha'), C.Flags(sector='halpha', aha_tie='C00'),
                 C.Flags(sector='uvlf', dsig=True, dustz=True, dust_cullen=True)]
        for _m in C.SIGMA_Z_MODELS:
            _b = 8. if _m == 'broken' else 0.
            cases += [C.Flags(sector='joint', dsig=True,
                              sigma_z_model=_m, sigma_break=_b),
                      C.Flags(sector='uvlf', dsig=True, dustz=True,
                              sigma_z_model=_m, sigma_break=_b)]
        for flags in cases:
            written.clear()
            L.install(flags, verbose=False)   # NO except: a failure here is real
            assert written, 'install() wrote nothing -- the stub is wrong'
            for name in written:
                f = os.path.join(lik, name, '__init__.py')
                if not os.path.exists(f):
                    continue
                reads = set(re.findall(r'self\.(\w+)', open(f).read())) - EXEMPT
                missing = sorted(reads - written[name])
                assert not missing, (
                    f'{C.make_tag(flags)}: {name} reads {missing} but install() '
                    'does not write them for this module -- wrong name branch')
    finally:
        (L._set_attr, L.shutil.copytree, L.shutil.copy, L.os.makedirs) = saved


def test_likelihood_modules_have_no_undefined_locals():
    """A rename that updates a variable's assignment but not its use sites is
    invisible until MontePython evaluates the likelihood -- which happens minutes
    into a launch, after the smoke test has already written files. This walks
    every function in every module and checks that each name it reads is either
    an argument, a local, or module scope."""
    import ast, builtins
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return
    SKIP = {'__file__', '__name__'}
    for name in sorted(os.listdir(root)):
        f = os.path.join(root, name, '__init__.py')
        if not os.path.exists(f):
            continue
        tree = ast.parse(open(f).read())
        mod = set(dir(builtins)) | SKIP
        for x in ast.walk(tree):
            if isinstance(x, (ast.FunctionDef, ast.ClassDef)):
                mod.add(x.name)
            elif isinstance(x, ast.Import):
                mod |= {a.asname or a.name.split('.')[0] for a in x.names}
            elif isinstance(x, ast.ImportFrom):
                mod |= {a.asname or a.name for a in x.names}
            elif isinstance(x, ast.Assign):
                for t in x.targets:
                    for y in ast.walk(t):
                        if isinstance(y, ast.Name):
                            mod.add(y.id)
        for fn in [x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef)]:
            loc = {a.arg for a in fn.args.args} | {a.arg for a in fn.args.kwonlyargs}
            used = set()
            for y in ast.walk(fn):
                if isinstance(y, ast.Name):
                    (loc.add(y.id) if isinstance(y.ctx, ast.Store) else used.add(y.id))
                elif isinstance(y, ast.arg):
                    loc.add(y.arg)
                elif isinstance(y, ast.Lambda):
                    loc |= {a.arg for a in y.args.args}
                elif isinstance(y, (ast.For, ast.comprehension, ast.NamedExpr)):
                    t = getattr(y, 'target', None)
                    if t is not None:
                        for z in ast.walk(t):
                            if isinstance(z, ast.Name):
                                loc.add(z.id)
                elif isinstance(y, ast.ExceptHandler) and y.name:
                    loc.add(y.name)
            missing = sorted(used - loc - mod)
            assert not missing, f'{name}.{fn.name}: undefined {missing}'


def test_scatter_uses_the_effective_slope():
    """The HaLF mean relation BENDS where dust switches on, so the SFR
    stochasticity must propagate through d logL/d logSFR = p_Ha - 0.4 q there,
    not through p_Ha. Using p_Ha alone over-states the scatter by
    p_Ha / (p_Ha - 0.4 q), about a factor of two at the fitted slope, smearing
    the bright end and making those bins easier to populate by upscattering than
    the model's own mean relation allows. (The factor is written as the formula
    rather than a number, so that it cannot drift out of date.) The two forms agree
    exactly where A_Ha ~ 0, where the bend vanishes, so a fit at low dust cannot
    reveal the difference."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return
    src = open(os.path.join(root, 'HaLF_JWST_Z21', '__init__.py')).read()
    assert 'p_eff' in src and 'f_Ha * p_eff' in src, (
        'the HaLF scatter must use the effective slope, not p_Ha alone')
    assert 'f_Ha * pHa * sMUV' not in src, 'the old flat-slope form survives'
    # the decrement is evaluated at each galaxy own logSFR, NOT convolved over
    # the mass function, so no slope correction applies there
    dec = open(os.path.join(root, 'BalmerDec_JWST_Z21', '__init__.py')).read()
    assert 'p_eff' not in dec, (
        'the decrement carries no SFR propagation; a slope correction there '
        'would be wrong')


def test_dust_scatter_is_truncated_at_zero():
    """A = max(0, X) with X ~ N(x, sigma_A), so the realised scatter is that of
    a Gaussian truncated at zero: sigma_A well above the threshold, 0.584
    sigma_A at it, and tending to zero below, where the model says every galaxy
    is dust-free. A flat sigma_A would over-state the scatter exactly where
    most of the decrement sample sits."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')
    if not os.path.isdir(root):
        return
    for m in ('HaLF_JWST_Z21', 'BalmerDec_JWST_Z21'):
        src = open(os.path.join(root, m, '__init__.py')).read()
        assert 'def sd_A_trunc' in src, f'{m}: truncated scatter missing'
        assert '0.4 * sigA)**2' not in src, f'{m}: flat sigma_A survives'
    # and the limits, checked against the algebra
    from scipy.special import erf as _erf

    def sd(x, sg):
        a = x / max(sg, 1e-8)
        P = 0.5 * (1. + _erf(a / np.sqrt(2.)))
        pp = np.exp(-0.5 * a * a) / np.sqrt(2. * np.pi)
        return max(sg, 1e-8) * np.sqrt(max((a * a + 1.) * P + a * pp
                                           - (a * P + pp)**2, 0.))
    assert abs(sd(0., 1.) - 0.5838) < 1e-3, 'value at the threshold'
    assert sd(5., 1.) > 0.999, 'must tend to sigma_A well above'
    assert sd(-5., 1.) < 0.001, 'must tend to zero well below'


def test_A_Ha_floor_and_pivot():
    """A_Ha = max(0, A1 + q (logSFR - 1) + r (z - 5)), pivoted at logSFR = 1.

    The pivot is the whole point. Defined at logSFR = 0.2 (v1-v4) the
    normalisation could run negative at no cost; reparametrised to the threshold
    position (v5-v6) that position could roam above the data. Here A1 IS the
    attenuation where dust acts, and it is bounded positive."""
    A1, q, r = 0.47, 0.83, 0.0
    assert abs(mz.A_Ha(5., C.LOGSFR_PIV_DUST, A1, q, r) - A1) < 1e-12, (
        'A1 must be the attenuation AT the pivot')
    ls = np.array([-1., 0., 1., 1.9])
    got = mz.A_Ha(5., ls, A1, q, r)
    want = np.maximum(0., A1 + q * (ls - C.LOGSFR_PIV_DUST))
    assert np.allclose(got, want, atol=1e-14)
    assert np.all(got >= 0.)
    # linear, so dA/dlogSFR is CONSTANT -- this is what stops the observed
    # luminosity function turning over (that needs dA/ds > p_Ha/0.4 ~ 2.75)
    d = np.diff(mz.A_Ha(5., np.array([1.2, 1.4, 1.6, 1.8]), A1, q, r)) / 0.2
    assert np.allclose(d, q, atol=1e-12), 'the law must be LINEAR in logSFR'


def test_no_fully_flat_prior_region():
    """A dust law with a fully flat region gives A_Ha = 0 for EVERY galaxy
    there, so all dust parameters are inert at no likelihood cost (42 per cent of
    the prior for a threshold parametrisation). With A1 > 0 and q > 0 that
    region is empty: it would need A1 < -0.9 q."""
    A1lo, A1hi = C.HA_PARS['A1_dust'][1], C.HA_PARS['A1_dust'][2]
    qlo = C.HA_PARS['q_dust'][1]
    assert A1lo >= 0., 'A1 must be bounded positive'
    assert qlo >= 0., 'q must be bounded positive'
    SMAX = 1.9                                  # the data reach this logSFR
    rng = np.random.default_rng(0)
    A1 = rng.uniform(A1lo, A1hi, 200000)
    qq = rng.uniform(qlo, C.HA_PARS['q_dust'][2], 200000)
    flat = np.mean(A1 + qq * (SMAX - C.LOGSFR_PIV_DUST) < 0.)
    assert flat == 0., f'{100*flat:.1f} per cent of the prior is fully flat'


def test_logD_model_algebra():
    """Delta-kappa and p_Halpha cancel EXACTLY in the Halpha/Hbeta ratio, which
    is why the decrement likelihood is decoupled from the backbone."""
    th = dict(A1=0.47, q=0.83, r=0.0, n_att=0.939)
    ls = np.array([-0.5, 0.5, 1.5])
    lam = mz.LAM_RATIO ** th['n_att']
    for b1 in (0.0, 0.05):
        A = mz.A_Ha(6.0, ls, th['A1'], th['q'], th['r'])
        want = np.log10(C.CASE_B_DECREMENT + b1 * (6.0 - C.Z_PIV)) \
            + 0.4 * A * (lam - 1.)
        got = mz.logD_model(6.0, ls, th['A1'], th['q'], th['r'],
                            b1, th['n_att'])
        assert np.allclose(got, want, atol=1e-14)


def test_attenuation_curve_ratios():
    """r_ell = (lambda_ell / lambda_Halpha)^(-n_att): every line's attenuation
    is tied to A_Halpha by the fitted curve shape."""
    n = 0.939
    for lam, expect in ((4861.35, 1.326), (5007., 1.289), (3727.29, 1.701)):
        assert abs((lam / 6562.8)**(-n) - expect) < 2e-3


# ---------------------------------------------------------------- tag grammar
CONFIGS = [
    C.Flags(sector='uvlf'), C.Flags(sector='uvlf', jwst_uvlf=False),
    C.Flags(sector='uvlf', lens_uvlf=False), C.Flags(sector='uvlf', dsig=True),
    C.Flags(sector='halpha'), C.Flags(sector='halpha', decrement=False),
    C.Flags(sector='halpha', lens_half=False),
    C.Flags(sector='halpha', rdust=False, b1=False),
    C.Flags(sector='halpha', fix_backbone=False),
    C.Flags(sector='joint'), C.Flags(sector='joint', lens_uvlf=False),
    C.Flags(sector='joint', lens_uvlf=False, lens_half=False),
    C.Flags(sector='joint', dsig=True, rdust=False, b1=False),
    C.Flags(sector='halpha', fix_pHa=True),
    C.Flags(sector='joint', fix_pHa=True),
]


def test_irrelevant_flags_are_normalized():
    """Two configurations that differ only in a flag their sector cannot use
    produce an identical run and an identical tag. run_guard compares the whole
    Flags object against the manifest, so unless the irrelevant flag is
    normalized it would refuse to load a chain that IS the one requested."""
    assert C.Flags(sector='uvlf') == C.Flags(sector='uvlf', lens_half=False)
    assert C.Flags(sector='uvlf') == C.Flags(sector='uvlf', rdust=False, b1=False)
    assert C.Flags(sector='halpha') == C.Flags(sector='halpha', lens_uvlf=False)
    # dsig is a backbone parameter, so it is meaningless when the backbone is
    # pinned -- but must survive when it is not
    assert C.Flags(sector='halpha') == C.Flags(sector='halpha', dsig=True)
    assert C.Flags(sector='halpha', fix_backbone=False, dsig=True).dsig is True
    # flags that DO matter must never be normalized away
    assert C.Flags(sector='joint', lens_uvlf=False) != C.Flags(sector='joint')
    assert C.Flags(sector='joint', dsig=True) != C.Flags(sector='joint')

    for sec in ('uvlf', 'joint'):
        a = C.Flags(sector=sec, jwst_uvlf=False, lens_uvlf=False)
        b = C.Flags(sector=sec, jwst_uvlf=False, lens_uvlf=True)
        assert a == b, (
            f'{sec} without the JWST file: lens_uvlf still reaches the tag '
            f'({C.make_tag(a)} vs {C.make_tag(b)}) although it selects nothing')
        assert C.experiments(a) == C.experiments(b), (sec, 'experiments differ')
        # Normalised to FALSE, so the token is always present and the BARE tag
        # `uvlf_hstonly` is unreachable from any Flags object.
        assert 'nolensUV' in C.make_tag(a), C.make_tag(a)
    # ...but it must survive when the JWST file IS in
    assert C.Flags(sector='uvlf', lens_uvlf=False) != C.Flags(sector='uvlf')
    # hst_zle8 selects a DIFFERENT dataset (51 points vs 61), so it must reach
    # the tag -- but only where it acts: with the JWST block in, the zle8
    # module is used regardless and the flag means nothing.
    z8 = C.Flags(sector='uvlf', jwst_uvlf=False, hst_zle8=True)
    zf = C.Flags(sector='uvlf', jwst_uvlf=False, hst_zle8=False)
    assert C.experiments(z8) == ['UVLF_HST_zle8_ST_Z21'], C.experiments(z8)
    assert C.experiments(zf) == ['UVLF_HST_ST_Z21'], C.experiments(zf)
    assert C.make_tag(z8) != C.make_tag(zf), 'hst_zle8 must reach the tag'
    assert C.Flags(sector='uvlf', hst_zle8=True) == C.Flags(sector='uvlf'), (
        'hst_zle8 is inert with the JWST block in and must be normalised away')

def test_tags_are_unique_per_configuration():
    """A tag is a COMPLETE description of the configuration: two runs may share
    a tag only if they share every flag. Chains once landed in one folder under
    a reused tag with different data selections."""
    seen = {}
    for f in CONFIGS:
        t = C.make_tag(f)
        assert t not in seen or seen[t] == f, (
            f'tag collision: {t} for both {seen[t]} and {f}')
        seen[t] = f


def test_use_nuisance_is_declared():
    """MontePython fails at initialisation if use_nuisance names a parameter the
    .param file does not declare. Declared = sampled + held-fixed."""
    for f in CONFIGS:
        decl = set(C.declared(f))
        for e in C.experiments(f):
            missing = [p for p in C.use_nuisance(f, e) if p not in decl]
            assert not missing, f'{C.make_tag(f)} / {e}: undeclared {missing}'


def test_sampled_and_fixed_are_disjoint():
    for f in CONFIGS:
        assert not (set(C.varying(f)) & set(C.fixed(f)))


def test_switchable_parameters_leave_the_vector():
    """Disabled parameters are REMOVED, not fixed at zero, so no prior volume is
    spent on them and the proposal covariance is dimensioned correctly.
 
    The sigma(z) half is written over BOTH models because the growth parameter
    is now NAMED BY the model: 'acc' declares sigma_acc, 'broken' declares
    dsigma_MUV_dz. Pinning the literal 'dsigma_MUV_dz' is what made this test
    fail the moment 'acc' became the default -- correctly, but for the wrong
    reason: a test that names one model cannot see the failure that matters,
    which is use_nuisance handing MontePython a name the .param file never
    declares. That is what the 'other not in' and use_nuisance assertions are.
    """
    on, off = C.Flags(sector='joint'), C.Flags(sector='joint', rdust=False, b1=False)
    assert 'r_dust' in C.varying(on), 'r_dust must be sampled when rdust=True'
    assert 'r_dust' not in C.varying(off), 'rdust=False must REMOVE r_dust'
    assert 'beta1' in C.varying(on), 'beta1 must be sampled when b1=True'
    assert 'beta1' not in C.varying(off), 'b1=False must REMOVE beta1'
    assert len(C.varying(off)) == len(C.varying(on)) - 2, (
        'two flags off must drop exactly two parameters, not fix them at zero')
 
    base = dict(sector='uvlf', lens_uvlf=False, dustz=True)
    for model in C.SIGMA_Z_MODELS:
        want = C.sigma_z_name(model)
        other = C.sigma_z_name([m for m in C.SIGMA_Z_MODELS if m != model][0])
        brk = 8.0 if model == 'broken' else 0.0
        on = C.Flags(dsig=True, sigma_z_model=model, sigma_break=brk, **base)
        off = C.Flags(dsig=False, sigma_z_model=model, **base)
        assert want in C.varying(on), (
            f'sigma_z_model={model!r} with dsig=True must sample {want}; '
            f'varying = {sorted(C.varying(on))}')
        assert other not in C.varying(on), (
            f"sigma_z_model={model!r} declared {other}, the OTHER model's "
            f'parameter. use_nuisance would name it and MontePython would not '
            f'find it in the .param file. varying = {sorted(C.varying(on))}')
        assert want not in C.varying(off), (
            f'dsig=False must REMOVE {want}; varying = {sorted(C.varying(off))}')
        assert other not in C.varying(off), (
            f'dsig=False must remove {other} too; varying = {sorted(C.varying(off))}')
        assert len(C.varying(off)) == len(C.varying(on)) - 1, (
            f'sigma_z_model={model!r}: dsig toggles exactly one parameter, got '
            f'{len(C.varying(on))} on / {len(C.varying(off))} off')
        assert set(C.use_nuisance(on, 'UVLF_JWST_ST_Z21')) <= set(C.declared(on)), (
            f'sigma_z_model={model!r}: use_nuisance names a parameter the '
            f'.param file does not declare -- MontePython errors on this')

def test_halpha_tag_records_which_backbone_it_is_pinned_to():
    """A pinned halpha run inherits its sigma(z) form from the SOURCE, so two
    runs pinned to different backbones are different runs -- and used to share
    the tag `halpha_aha`, because the halpha branch of make_tag ignored
    backbone_from entirely. Only run_guard's flags-vs-manifest check stood
    between the accretion-form run and the broken-form chain already on disk.
 
    growth_token reads the token off the source TAG, a pure string operation,
    so make_tag stays a pure function of Flags -- fixed() would have to open
    the source manifest, which make_tag must never do."""
    import dataclasses as _dc
    # FROM THE BASELINE, not a hand-built Flags, and asserting on the growth
    # TOKEN rather than on the whole tag string. Three hard-coded tags here
    # ('halpha_dsigacc_aha' and friends) went stale the moment dec_tsujita
    # defaulted to True and make_tag began appending '_tsu', and this test then
    # failed on its own literals rather than on anything make_tag did.
    SRC = {'uvlf_nolensUV_dsigacc_dustz':    'dsigacc',
           'uvlf_nolensUV_dsigB8_dustz':     'dsigB8',
           'uvlf_nolensUV_dsigacc0.5_dustz': 'dsigacc0.5',
           'uvlf_nolensUV_dsigacc_dustz_dustC': 'dsigacc',   # same growth, other dust
           'uvlf_nolensUV_dustz':            None}
    tags = {bb: C.make_tag(_dc.replace(C.BASELINE_HALPHA, backbone_from=bb))
            for bb in SRC}
    assert len(set(tags.values())) == len(tags), (
        f'two backbones share a halpha tag: {tags}')
    for bb, tok in SRC.items():
        parts = tags[bb].split('_')
        assert parts[0] == 'halpha', tags[bb]
        if tok is None:
            assert not any(p.startswith('dsig') for p in parts), (
                'a backbone with no growth parameter must leave the tag as it '
                'was', tags)
        else:
            assert tok in parts, (bb, tok, tags[bb])
    # make_tag must not touch the filesystem: growth_token is a string operation
    import config as _C
    _saved = _C.source_has_par
    _C.source_has_par = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('make_tag read the source manifest'))
    try:
        C.make_tag(_dc.replace(C.BASELINE_HALPHA,
                              backbone_from='uvlf_nolensUV_dsigacc_dustz'))
    finally:
        _C.source_has_par = _saved
 
 
def test_use_nuisance_names_the_pinned_growth_parameter():
    """use_nuisance took the growth parameter's NAME from this run's
    sigma_z_model. On a pinned halpha run that field is the class default and
    says nothing about the source, so a run pinned to a broken-form backbone
    declared dsigma_MUV_dz in the .param and named sigma_acc -- leaving a
    declared parameter claimed by no likelihood.
 
    MontePython errors when use_nuisance names something the .param lacks, and
    silently carries a declared parameter no likelihood claims. The first is
    loud, the second is not, which is why this is asserted both ways."""
    import config as _C
    base = dict(sector='halpha', lens_half=True, decrement=True, rdust=True,
                b1=True, aha_prior=True, fix_backbone=True)
    saved = _C.source_has_par
    try:
        for model, bb in (('acc', 'uvlf_nolensUV_dsigacc_dustz'),
                          ('broken', 'uvlf_nolensUV_dsigB8_dustz')):
            want = C.sigma_z_name(model)
            other = C.sigma_z_name(
                [m for m in C.SIGMA_Z_MODELS if m != model][0])
            _C.source_has_par = (lambda w: lambda tag, n: n == w)(want)
            f = C.Flags(backbone_from=bb, **base)
            dec, nu = set(C.declared(f)), set(C.use_nuisance(f, 'HaLF_JWST_Z21'))
            assert want in dec, (model, 'the source parameter must be DECLARED')
            assert want in nu, (
                f'{model}: {want} is declared but use_nuisance names '
                f'{sorted(nu & {want, other})} -- a declared parameter that no '
                f'likelihood claims')
            assert other not in dec and other not in nu, (
                f'{model}: {other} leaked in from this run\'s sigma_z_model')
            assert nu <= dec, (
                f'{model}: use_nuisance names {sorted(nu - dec)}, which the '
                '.param file does not declare -- MontePython errors on this')
    finally:
        _C.source_has_par = saved

def test_halpha_backbone_is_fixed_by_default():
    f = C.Flags(sector='halpha')
    assert C.backbone_is_fixed(f)
    assert set(C.fixed(f)) == set(C.BACKBONE_PARS)
    assert not (set(C.varying(f)) & set(C.BACKBONE_PARS))
    assert not C.backbone_is_fixed(C.Flags(sector='halpha', fix_backbone=False))


def test_lensing_switches_are_independent():
    """The variant suite found the lensed UVLF redundant but the lensed HaLF
    (MAGNIF) NOT redundant, so the fiducial needs UVLF-lensing off with MAGNIF
    on -- a configuration a single switch cannot express."""
    f = C.Flags(sector='joint', lens_uvlf=False, lens_half=True)
    ids = C.dataset_ids(f)
    assert ids['UVLF_JWST_ST_Z21'] == [1]
    assert ids['HaLF_JWST_Z21'] == [1, 2]


def test_priors_are_not_binding_by_construction():
    """A prior edge that the likelihood reaches SHAPES the marginal it was meant
    to bound. These assertions keep two edges wide for exactly this reason."""
    assert 'A_piv' not in C.HA_PARS, 'A_piv is not a parameter of the dust law'
    assert C.HA_PARS['A1_dust'][1] == 0.0, (
        'A1 must be bounded positive: a negative normalisation is the flat '
        'direction of the dust law')
    assert 's_on' not in C.HA_PARS and 'alpha1' not in C.HA_PARS, (
        'the dust law is the linear one, '
        'A_Ha = max(0, A1_dust + q_dust (logSFR - 1) + r_dust (z - 5))')
    for k in ('A1_dust', 'q_dust'):
        assert C.HA_PARS[k][1] == 0.0, (
            f'{k} must be bounded positive: a negative value is the flat '
            'direction of the dust law')
    # The ceiling must NOT bind. A narrower box cannot be justified by excluding
    # luminosity-function turnover: the turnover condition is q > p_Ha / 0.4,
    # reachable for sampled p_Ha in (0.3, 2.0). The model does turn over in the
    # fitted range and the paper REPORTS it -- the brightest HaLF bins can only
    # be populated by upward scatter -- so a prior must not forbid a regime the
    # analysis then discusses; and a ceiling at 3.0 would cut into the posterior
    # of a parameter quoted with a symmetric error.
    assert C.HA_PARS['q_dust'][2] >= C.HA_PARS['p_Ha'][2] / 0.4, (
        'the q_dust ceiling must lie above p_Ha_max / 0.4, so that the box does '
        'not cut before the physics does')
    assert C.LOGSFR_PIV_DUST >= 0.8, (
        'the dust pivot must sit where dust ACTS; at logSFR = 0.2 the '
        'normalisation runs negative at no likelihood cost')
    assert C.DSIG_PAR['dsigma_MUV_dz'][1] <= -0.3, (
        'dsigma lower edge: an edge at -0.1 binds on a third of the posterior '
        'and is redundant with sigma_MUV_floor')
    assert C.HA_PARS['sigma_A'][1] == 0.0, 'sigma_A >= 0 is physical, not a prior'


# ---------------------------------------------------------------- one copy each
#
# The three modules below are DUPLICATED on purpose: the likelihoods run inside
# the MontePython process and cannot import this package. Duplication is the
# right call there and the wrong one everywhere else, so each of these tests
# pins the copies together numerically rather than trusting that they were kept
# in step by hand. Every one of them was, in fact, out of step somewhere.

def _fn_from_source(path, name, extra=None):
    """Lift one module-level function out of a file and make it callable.

    Compares the likelihood modules' embedded copies against the model
    layer WITHOUT importing MontePython, which a fresh clone need not have.
    """
    import ast as _ast
    from scipy.special import erf as _erf
    tree = _ast.parse(open(path).read())
    for node in tree.body:
        if isinstance(node, _ast.FunctionDef) and node.name == name:
            ns = {'np': np, 'erf': _erf}
            ns.update(extra or {})
            exec(compile(_ast.Module([node], []), path, 'exec'), ns)
            return ns[name]
    raise AssertionError(f'{path}: no module-level def {name}')


def _const_from_source(path, name):
    """Value of a module-level constant, without importing the module."""
    import ast as _ast
    tree = _ast.parse(open(path).read())
    for node in tree.body:
        if isinstance(node, _ast.Assign) and any(
                getattr(t, 'id', None) == name for t in node.targets):
            return eval(compile(_ast.Expression(node.value), path, 'eval'))
    raise AssertionError(f'{path}: no module-level {name}')


def _lik_root():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'likelihoods_jwst')


def test_one_attenuation_law():
    """A_Ha is written out in four places: src/model.py and both likelihoods
    (plus src/forecast.py, which now delegates to model). They must agree at
    every (z, logSFR), INCLUDING above the freeze redshift, where model.A_Ha
    takes an explicit freeze_z and the likelihoods -- which only ever see data
    inside the fitted range -- do not.

    One freeze, shared: two separate implementations would disagree above
    z = 6.3 with nothing recording that they were meant to agree."""
    root = _lik_root()
    if not os.path.isdir(root):
        return
    A1, q, r = 0.32, 1.87, -0.228
    zs = np.array([4.0, 5.0, 6.3, 7.5, 9.0, 12.0])
    ls = np.array([-0.5, 0.5, 1.0, 1.5, 1.9])
    for m in ('HaLF_JWST_Z21', 'BalmerDec_JWST_Z21'):
        f = _fn_from_source(os.path.join(root, m, '__init__.py'), 'A_Ha')
        for z in zs:
            got = f(z, ls, A1, q, r)
            want = mz.A_Ha(z, ls, A1, q, r)              # unfrozen
            assert np.allclose(got, want, atol=1e-14), (m, z)
    # and the freeze does what it says: constant above freeze_z, identical below
    for z in zs:
        frozen = mz.A_Ha(z, ls, A1, q, r, freeze_z=6.3)
        want = mz.A_Ha(min(z, 6.3), ls, A1, q, r)
        assert np.allclose(frozen, want, atol=1e-14), z


def test_one_truncated_scatter():
    """sd_A_trunc likewise: ONE implementation, in src/model.py, so that the
    forecast does not import matplotlib and CLASS for one piece of algebra."""
    root = _lik_root()
    if not os.path.isdir(root):
        return
    x = np.array([-3., -1., -0.3, 0., 0.3, 1., 3.])
    for m in ('HaLF_JWST_Z21', 'BalmerDec_JWST_Z21'):
        f = _fn_from_source(os.path.join(root, m, '__init__.py'), 'sd_A_trunc')
        for sg in (0.2, 0.74, 2.0):
            assert np.allclose(f(x, sg), mz.sd_A_trunc(x, sg), atol=1e-14), m
    # the three landmark values, checked against the algebra rather than a copy
    assert abs(float(mz.sd_A_trunc(0., 1.)) - 0.5838) < 1e-3
    assert float(mz.sd_A_trunc(5., 1.)) > 0.999
    assert float(mz.sd_A_trunc(-5., 1.)) < 1e-3


def test_one_undusting_relation():
    """A_UV(beta) appears in the three UVLF likelihoods and again in
    src/figures.py, which prepares the same data for the figures. All four must
    carry the SAME expression, including the log-normal scatter term that both
    papers omitted when writing the relation as 4.54 + 2.07 beta.

    The scatter term is not decoration: it moves the zero point from
    beta = -2.19 to -2.303, which is the number
    test_beta_extrapolation_matches_the_table pins and the value the papers
    quote for where the correction vanishes."""
    root = _lik_root()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = [os.path.join(root, n, '__init__.py') for n in sorted(os.listdir(root))
             if os.path.isdir(os.path.join(root, n))] if os.path.isdir(root) else []
    files.append(os.path.join(repo, 'src', 'figures.py'))
    seen = set()
    for f in files:
        if not os.path.exists(f):
            continue
        t = open(f).read()
        for m in re.finditer(r'4\.54.{0,80}?2\.07\s*\*\s*beta', t, re.S):
            seen.add(re.sub(r'\s+', '', m.group(0)))
    assert seen, 'no A_UV expression found anywhere'
    assert len(seen) == 1, f'A_UV is written {len(seen)} different ways: {seen}'
    expr = seen.pop()
    assert '0.2*np.log(10)' in expr and '2.07**2' in expr, (
        'the log-normal scatter term has been dropped from A_UV; the zero point '
        'moves from beta = -2.303 to -2.19 and every undusted datum shifts')


def test_one_wavelength_table():
    """config.LAM is the only wavelength table. Forks (e.g. 5006.84 against
    5007.) change nothing visible numerically, which is exactly why they would
    survive unnoticed."""
    assert set(C.LAM) >= {'Ha', 'Hb', 'OIII', 'OII'}
    assert mz.LAM_RATIO == C.LAM['Ha'] / C.LAM['Hb']
    assert mz.LAM_OIII_HA == C.LAM['OIII'] / C.LAM['Ha']
    # att_ratio is the one definition of r_ell = (lam_ell/lam_Ha)^(-n)
    n = 0.939
    for line in ('Hb', 'OIII', 'OII'):
        assert abs(C.att_ratio(line, n)
                   - (C.LAM[line] / C.LAM['Ha'])**(-n)) < 1e-15
    assert C.att_ratio('Ha', n) == 1.0
    # bluer lines are attenuated MORE
    assert C.att_ratio('OII', n) > C.att_ratio('Hb', n) > 1.0
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel in ('src/forecast.py', 'src/figures.py'):
        f = os.path.join(repo, rel)
        if not os.path.exists(f):
            continue
        # CODE only: comments may quote other values while explaining them.
        code = '\n'.join(l.split('#')[0] for l in open(f).read().splitlines())
        for lit in ('5007.', '5006.84', '4861.35', '3727.29', '6562.8'):
            assert lit not in code, (
                f'{rel} re-forks the wavelength {lit}; use config.LAM')


def test_dkappa_prior_is_switchable_and_declared():
    """The Gaussian on dkappa is a FLAG, off by default, recorded in the tag and
    written from config. Against a dkappa posterior of width ~0.15 an N(0, 0.3)
    is BINDING, so applied unconditionally it would shape the xi_ion result while
    the paper describes the prior as uniform."""
    assert not hasattr(C, 'GAUSS_PRIORS'), (
        'GAUSS_PRIORS must not exist: NATT_PRIOR is the only n_att prior')
    assert C.Flags(sector='joint').dkappa_prior is False
    assert 'dkprior' in C.make_tag(C.Flags(sector='joint', dkappa_prior=True))
    assert 'dkprior' not in C.make_tag(C.Flags(sector='joint'))
    # meaningless without Halpha data, so normalised away
    assert C.Flags(sector='uvlf', dkappa_prior=True) == C.Flags(sector='uvlf')
    root = os.path.join(_lik_root(), 'HaLF_JWST_Z21')
    if not os.path.isdir(root):
        return
    src = open(os.path.join(root, '__init__.py')).read()
    d = open(os.path.join(root, 'HaLF_JWST_Z21.data')).read()
    assert 'self.use_dkappa_prior' in src, 'the likelihood ignores the switch'
    assert '(dk / self.dkappa_prior_sigma)' not in src, (
        'the unconditional form survives')
    for a in ('use_dkappa_prior', 'dkappa_prior_mean', 'dkappa_prior_sigma'):
        assert f'HaLF_JWST_Z21.{a}' in d, f'.data does not declare {a}'
    m = re.search(r'HaLF_JWST_Z21\.dkappa_prior_sigma\s*=\s*([\d.]+)', d)
    assert m and abs(float(m.group(1)) - C.DKAPPA_PRIOR[1]) < 1e-12, (
        '.data width disagrees with config.DKAPPA_PRIOR')


def _method_from_source(path, cls, name):
    """Lift ONE method out of a class in a file and return it as a function.
 
    The likelihood copies of sigma_MUV_of_z are METHODS, so _fn_from_source --
    which scans module-level defs -- cannot reach them. This walks into the
    ClassDef and execs the method as a plain function of (self, data, z); the
    stubs below supply the two.
    """
    import ast as _ast
    tree = _ast.parse(open(path).read())
    for node in tree.body:
        if isinstance(node, _ast.ClassDef) and node.name == cls:
            for sub in node.body:
                if isinstance(sub, _ast.FunctionDef) and sub.name == name:
                    fn = _ast.copy_location(
                        _ast.FunctionDef(name=name, args=sub.args, body=sub.body,
                                         decorator_list=[], returns=None,
                                         type_comment=None, type_params=[]), sub)
                    mod = _ast.fix_missing_locations(_ast.Module([fn], []))
                    ns = {'np': np}
                    exec(compile(mod, path, 'exec'), ns)
                    return ns[name]
    raise AssertionError(f'{path}: no method {cls}.{name}')
 
 
class _SigmaSelf:
    """The attributes sigma_MUV_of_z reads off self, i.e. the .data switches."""
 
    def __init__(self, model, growth_on, brk, z_freeze):
        self.use_dsigma_MUV_dz = growth_on
        self.sigma_z_model = model
        self.sigma_acc_index = C.SIGMA_ACC_INDEX
        self.acc_omegas = C.ACC_OMEGAS
        self.z_piv_sigma = C.Z_PIV
        self.sigma_break = brk
        self.sigma_MUV_floor = C.SIGMA_MUV_FLOOR
        self.z_sigma_freeze = z_freeze
 
 
class _SigmaData:
    """The MontePython parameter dict, with scale = 1 so current IS the value."""
 
    def __init__(self, s, sa, ds):
        self.mcmc_parameters = {
            'sigma_MUV':     {'current': s,  'scale': 1.0},
            'sigma_acc':     {'current': sa, 'scale': 1.0},
            'dsigma_MUV_dz': {'current': ds, 'scale': 1.0}}
 
 
def test_one_scatter_evolution():
    """sigma_MUV(z) is written out in FIVE places: src/model.py and the four
    modules that need a UV scatter -- the three UVLF likelihoods and
    HaLF_JWST_Z21, which needs it because the Halpha luminosity function is
    populated through the same scattered star-formation rate. (BalmerDec has no
    scatter of this kind and carries no copy.) All five must agree at every z
    under BOTH forms.
 
    The freeze must be the same in the likelihood and in the forecast: if it
    lived in one place only, the two would disagree above z_uvlf_max by
    construction.
 
    z_freeze is a literal here, not C.z_uvlf_max(): this file must run on a
    fresh clone with no manifest. What is tested is that the five copies agree
    GIVEN a freeze -- the failure mode -- not that the number is the right one,
    which notebook 01 owns.
    """
    root = _lik_root()
    if not os.path.isdir(root):
        return
    mods = ('UVLF_HST_ST_Z21', 'UVLF_HST_zle8_ST_Z21',
            'UVLF_JWST_ST_Z21', 'HaLF_JWST_Z21')
    got = sorted(n for n in os.listdir(root)
                 if os.path.isdir(os.path.join(root, n))
                 and 'def sigma_MUV_of_z' in open(
                     os.path.join(root, n, '__init__.py')).read())
    assert got == sorted(mods), (
        f'the set of modules carrying a sigma_MUV_of_z copy has changed: {got}.'
        ' A new copy must be added here, or this test pins four out of five.')
 
    zs = [4.0, 5.0, 6.3, 8.0, 9.0, 10.5, 12.5, 14.0, 20.0]
    s, sa, ds, ZF = 0.761, 0.220, 0.221, 12.5
    for m in mods:
        f = _method_from_source(os.path.join(root, m, '__init__.py'),
                                m, 'sigma_MUV_of_z')
        for model, brk in (('acc', 0.0), ('broken', 8.0), ('broken', 0.0)):
            me, da = _SigmaSelf(model, True, brk, ZF), _SigmaData(s, sa, ds)
            for z in zs:
                a = float(f(me, da, z))
                b = float(mz.sigma_MUV_of_z(z, s, dsigma_MUV_dz=ds,
                                            sigma_break=brk, model=model,
                                            sigma_acc=sa,
                                            index=C.SIGMA_ACC_INDEX,
                                            z_freeze=ZF))
                assert abs(a - b) < 1e-12, (
                    f'{m} disagrees with src/model.py at z = {z} under '
                    f'model={model!r}, sigma_break={brk}: {a} vs {b}')
        # With the growth parameter off the answer must not depend on which
        # model is NAMED: a run without it is the same run whichever string the
        # .data happens to carry.
        off = [float(f(_SigmaSelf(mo, False, 0.0, ZF), _SigmaData(s, sa, ds), z))
               for mo in C.SIGMA_Z_MODELS for z in zs]
        _flat = max(C.SIGMA_MUV_FLOOR, s)
        # ... and the growth-off branch must agree with src/model.py too. It did
        # not: the modules returned a raw sigma_MUV there while model.py applied
        # the floor, so a constant-scatter run disagreed with its own forecast
        # anywhere sigma_MUV fell below the floor.
        for z in zs:
            b = float(mz.sigma_MUV_of_z(z, s, model='broken', z_freeze=ZF))
            assert abs(_flat - b) < 1e-12, (
                f'{m}: growth-off sigma {_flat} disagrees with src/model.py {b}')
        assert max(off) == min(off) == _flat, (
            f'{m}: with use_dsigma_MUV_dz = False, sigma(z) must be the '
            f'constant sigma_MUV = {s} under every model, got '
            f'[{min(off)}, {max(off)}]')
 
    # the freeze is real, and the accretion form REFUSES to run without one
    for z in (14.0, 20.0, 35.0):
        assert (mz.sigma_MUV_of_z(z, s, model='acc', sigma_acc=sa, z_freeze=ZF)
                == mz.sigma_MUV_of_z(ZF, s, model='acc', sigma_acc=sa,
                                     z_freeze=ZF)), (
            f'sigma(z) is not frozen above z_freeze at z = {z}')
    try:
        mz.sigma_MUV_of_z(20., s, model='acc', sigma_acc=sa)
    except AssertionError:
        pass
    else:
        raise AssertionError(
            "model='acc' without z_freeze must assert: oLIMpus evaluates "
            'sigma(z) on the zeus21 grid to z ~ 35, which is exactly the '
            'unbounded extrapolation this form exists to remove')


def test_one_decrement_scatter():
    """sigma_logD_int must be the TRUNCATED form in every copy, and must take the
    pre-floor dust argument.

    src/model.py carried a two-argument version using sigma_A flat while
    BalmerDec_JWST_Z21 -- the module that produced the chains -- used
    sd_A_trunc. The two disagreed in physics AND in signature, so
    src/figures.py, which calls it with three arguments, could not run at all.
    """
    root = _lik_root()
    if not os.path.isdir(root):
        return
    x = np.array([-3., -1., -0.3, 0., 0.3, 1., 3.])
    for m in ('HaLF_JWST_Z21', 'BalmerDec_JWST_Z21'):
        src = open(os.path.join(root, m, '__init__.py')).read()
        if 'def sigma_logD_int' not in src:
            continue                      # HaLF carries no decrement scatter
        # sigma_logD_int needs BOTH sd_A_trunc and the module-level LAM_RATIO,
        # handed over as a namespace -- `extra` is dict-updated into the globals
        # the function is executed with. LAM_RATIO is lifted from the module
        # SOURCE rather than taken from model.py, so a wavelength that drifted
        # between config.LAM and the embedded copy is caught here.
        _src = os.path.join(root, m, '__init__.py')
        _sd = _fn_from_source(_src, 'sd_A_trunc')
        _lam = _const_from_source(_src, 'LAM_RATIO')
        assert abs(_lam - mz.LAM_RATIO) < 1e-12, (
            f'{m}: LAM_RATIO = {_lam} but config.LAM gives {mz.LAM_RATIO}')
        f = _fn_from_source(_src, 'sigma_logD_int',
                            extra={'sd_A_trunc': _sd, 'LAM_RATIO': _lam})
        for sg in (0.2, 0.74, 2.0):
            for nn in (0.55, 1.08, 1.9):
                assert np.allclose(f(x, sg, nn), mz.sigma_logD_int(x, sg, nn),
                                   atol=1e-14), m
    # the truncation is what distinguishes it from the flat form
    lam = mz.LAM_RATIO
    assert abs(float(mz.sigma_logD_int(0., 1., 1.08))
               - 0.4 * (lam**1.08 - 1.) * 0.5838) < 1e-3, 'value at the threshold'
    assert float(mz.sigma_logD_int(-5., 1., 1.08)) < 1e-3, 'must vanish below'


def test_frozen_conventions_are_recorded():
    """A constant that changes the MODEL without changing any FLAG leaves no
    trace in the tag, so the manifest has to carry it; otherwise a wrong value
    would leave nothing on disk to reveal it."""
    conv = C.frozen_conventions()
    must = {'Z_PIV', 'SFE_Z_PIV', 'LOGSFR_PIV_HA', 'LOGSFR_PIV_RATIO',
            'LOGSFR_PIV_DUST', 'CASE_B_DECREMENT', 'KAPPA_UV', 'KAPPA_HA_LOG', 'LIKELIHOOD_VERSION',
            'MAG_ZP', 'ALPHA_ACCRETION', 'CHABRIER_TO_SALPETER', 'MIN_ERROR',
            'MIN_ERROR_LENSED', 'LOGL_MAX', 'DEC_FRAC_ERR', 'SIGMA_LOGSFR_DEC',
            'SIGMA_MUV_FLOOR', 'HST_ZLE8_CUT', 'SIGMA_ACC_INDEX', 'Z_RATIO_MAX'}
    missing = sorted(must - set(conv))
    assert not missing, f'frozen_conventions() omits {missing}'
    for k, v in conv.items():
        if k == 'DKAPPA_PRIOR':
            continue
        want = getattr(C, k)
        if isinstance(want, tuple):
            want = list(want)
        assert v == want, f'{k}: manifest would record {v}, config has {want}'



def test_conventions_are_sector_aware():
    """run_guard compares a chain's manifest with config. A UV-only chain never
    reads the Halpha pivots, the decrement, kappa_Ha or the line priors, so a
    change of those must NOT orphan it (it would force a rerun that changes
    nothing); a line or joint chain must still be refused."""
    uv, jt = C.conventions_for('uvlf'), C.conventions_for('joint')
    assert set(uv) == set(jt) - set(C.LINE_ONLY_CONVENTIONS), sorted(set(jt) ^ set(uv))
    for k in ('LOGSFR_PIV_HA', 'LOGSFR_PIV_DUST', 'KAPPA_HA_LOG', 'A_HA_PRIOR'):
        assert k in jt and k not in uv, k
    # everything the UV likelihood reads stays checked
    for k in ('KAPPA_UV', 'MAG_ZP', 'Z_PIV', 'SFE_Z_PIV', 'SIGMA_MUV_FLOOR', 'LIKELIHOOD_VERSION'):
        assert k in uv, k
    assert C.conventions_for('halpha') == jt


def test_pHa_leaves_the_vector_but_stays_declared():
    """fix_pHa REMOVES p_Ha from the sampled vector and pins it at a LITERAL.

    It must still be DECLARED, because the Halpha likelihood reads it and
    use_nuisance names it unconditionally -- MontePython errors at
    initialisation on a nuisance the .param file does not declare. And the
    value must come from config, not from a source chain: unlike the backbone,
    no run has to exist for this one to be launchable.
    """
    on = C.Flags(sector='halpha', fix_pHa=True)
    off = C.Flags(sector='halpha', fix_pHa=False)
    assert 'p_Ha' in C.varying(off) and 'p_Ha' not in C.varying(on), (
        'fix_pHa must REMOVE p_Ha from the sampled vector, not fix it in place')
    assert len(C.varying(on)) == len(C.varying(off)) - 1
    assert C.pinned_literals(on) == {'p_Ha': C.PHA_FIXED}
    assert not C.pinned_literals(off)
    assert 'p_Ha' in C.declared(on), 'p_Ha must still be DECLARED when pinned'
    assert 'p_Ha' in C.use_nuisance(on, 'HaLF_JWST_Z21')
    # sampled and pinned must never overlap, or _pin_fixed would zero the
    # proposal width of a parameter the covmat still carries
    assert not (set(C.varying(on)) & set(C.pinned_literals(on)))
    # the tag has to record it: a run with p_Ha held is not comparable with one
    # that sampled it, and nothing else in the flag set distinguishes them
    assert C.make_tag(on) != C.make_tag(off) and 'pHa1' in C.make_tag(on)
    # and the UVLF sector, which has no Halpha data, must normalise it away
    assert not C.Flags(sector='uvlf', fix_pHa=True).fix_pHa

    # ======================= copies of the likelihood algebra =======================
def test_one_barlow_chi2():
    """The asymmetric-error chi^2 (Barlow 2004, dimidiated Gaussian) is written
    out three times: src/model.py (reference, used by figures and the notebooks)
    and the two luminosity-function likelihoods. They must agree, and the
    reference must have the defining properties, including NO plateau far from
    the point (a variable-width form would have one)."""
    root = _lik_root()
    grid = [(m, 1.0, a, b) for m in (0.2, 0.7, 1.0, 1.3, 2.5, 30.)
            for a, b in ((0.5, 0.3), (0.2, 0.2), (0.23, 0.34), (1.24, 0.55))]
    if os.path.isdir(root):
        for mod in ('UVLF_JWST_ST_Z21', 'HaLF_JWST_Z21'):
            f = _fn_from_source(os.path.join(root, mod, '__init__.py'), 'barlow_chi2')
            for g in grid:
                assert np.isclose(f(*g), mz.barlow_chi2(*g), rtol=1e-14), (mod, g)
    d, sp, sm = 1.0, 0.5, 0.3
    assert np.isclose(mz.barlow_chi2(d + sp, d, sp, sm), 1.)          # one sigma above
    assert np.isclose(mz.barlow_chi2(d - sm, d, sp, sm), 1.)          # one sigma below
    assert np.isclose(mz.barlow_chi2(d + 10 * sp, d, sp, sm), 100.)   # no plateau
    assert np.isclose(mz.barlow_chi2(1.3, 1.0, 0.2, 0.2), (0.3 / 0.2)**2)   # Gaussian limit
    m = np.array([0.5, 1.5]); assert np.allclose(mz.barlow_chi2(m, 1.0, sp, sm),
                                                 [(0.5 / sm)**2, (0.5 / sp)**2])  # arrays


def test_one_decrement_slope():
    """dlogD_dlogsfr and sigma_logD_sfr exist in src/model.py and in the
    decrement likelihood, with the SMOOTH switch P(X > 0). The copies
    must agree, and the switch must reduce to the hard step far from X = 0."""
    root = _lik_root()
    x = np.array([-3., -0.5, -0.1, 0., 0.1, 0.5, 3.])
    args = [(0.7, 1.177, 0.15, 0.3), (1.2, 1.0, 0.05, 0.3)]
    if os.path.isdir(root):
        p = os.path.join(root, 'BalmerDec_JWST_Z21', '__init__.py')
        f = _fn_from_source(p, 'dlogD_dlogsfr', {'LAM_RATIO': mz.LAM_RATIO})
        g = _fn_from_source(p, 'sigma_logD_sfr', {'LAM_RATIO': mz.LAM_RATIO,
                                                  'dlogD_dlogsfr': f})
        for q, n, sA, sS in args:
            assert np.allclose(f(x, q, n, sA, sS), mz.dlogD_dlogsfr(x, q, n, sA, sS),
                               atol=1e-14)
            assert np.allclose(g(x, q, n, sA, sS), mz.sigma_logD_sfr(x, q, n, sA, sS),
                               atol=1e-14)
    full = 0.4 * (mz.LAM_RATIO**1.177 - 1.) * 0.7
    s = mz.dlogD_dlogsfr(np.array([-3., 0., 3.]), 0.7, 1.177, 0.15, 0.3)
    assert s[0] < 1e-6 * full and np.isclose(s[1], 0.5 * full) and s[2] > (1 - 1e-6) * full


def test_halpha_switch_is_smooth_and_matches_forecast():
    """The Halpha p_eff switch is inline in HaLF_JWST_Z21.loglkl, so it is pinned
    by its exact expression. It must be the smooth P(X > 0) of forecast._p_eff,
    with X dispersed by q sigma_MUV/2.5 in quadrature with sigma_A. A hard
    1[X > 0] in the likelihood against a smooth one in the forecast and the
    figures would go unnoticed."""
    root = _lik_root()
    if not os.path.isdir(root):
        return
    lik = open(os.path.join(root, 'HaLF_JWST_Z21', '__init__.py')).read()
    assert 's_X = np.hypot(qd * sMUV / 2.5, sigA)' in lik
    assert 'erf(x_dust / (s_X * np.sqrt(2.)))' in lik
    assert 'np.where(x_dust > 0.' not in lik, 'the hard switch survives in the likelihood'
    fc = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           'src', 'forecast.py')).read()
    # q is th['q_dust'] for the fitted law, the local slope for the tied one (_q_local)
    assert "s_X = np.hypot(q * sigma_MUV_of(th, z) / 2.5, th['sigma_A'])" in fc
    assert "q = _q_local(th, logsfr, z, freeze_z)" in fc
    assert 'frac = 0.5 * (1. + erf(x_dust / (s_X * np.sqrt(2.))))' in fc

def test_half_logl_max_flag():
    """The bright-end cut of the Halpha LF is a FLAG, so the AGN-robustness
    variant gets its own tag instead of colliding with the baseline's. It can only
    LOWER the cut notebook 01 applies (LOGL_MAX), it leaves every baseline tag
    unchanged, and it is normalised away where there is no Halpha data."""
    import dataclasses as dc
    assert C.Flags().half_logl_max == C.LOGL_MAX
    for f in (C.BASELINE_UVLF, C.BASELINE_HALPHA, C.BASELINE_JOINT):
        assert 'Lmax' not in C.make_tag(f), C.make_tag(f)
    t = C.make_tag(dc.replace(C.BASELINE_JOINT, half_logl_max=42.5))
    assert t == C.make_tag(C.BASELINE_JOINT) + '_Lmax42.5', t
    assert C.Flags(sector='uvlf', half_logl_max=42.5).half_logl_max == C.LOGL_MAX
    try:
        C.Flags(half_logl_max=C.LOGL_MAX + 0.5)
    except AssertionError:
        pass
    else:
        raise AssertionError('a cut above LOGL_MAX was accepted')

def test_tsu_nonpara_flag():
    """The Tsujita SFH variant is a FLAG with its own tag token ('tsuNP'),
    leaves every baseline tag unchanged, and is normalised away wherever there
    are no Tsujita rows to swap."""
    import dataclasses as dc
    for f in (C.BASELINE_UVLF, C.BASELINE_HALPHA, C.BASELINE_JOINT):
        assert 'tsuNP' not in C.make_tag(f), C.make_tag(f)
    t = C.make_tag(dc.replace(C.BASELINE_HALPHA, tsu_nonpara=True))
    assert t == C.make_tag(C.BASELINE_HALPHA).replace('_tsu_', '_tsuNP_'), t
    assert not dc.replace(C.BASELINE_HALPHA, dec_tsujita=False, tsu_nonpara=True).tsu_nonpara
    assert not C.Flags(sector='uvlf', tsu_nonpara=True).tsu_nonpara


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in fns:
        fn()
        print('PASS', fn.__name__)
    print(f'\n{len(fns)} convention tests passed')



def test_dust_cullen_flag():
    """dust_cullen (the Cullen+24 beta above z = 8) is the baseline: on by default,
    recorded in the tag, inherited by a pinned Halpha run from its source's tag.
    It is normalised OFF without dustz (no correction above z = 8 at all) and
    without the JWST UV LF (HST alone = what was known before JWST)."""
    assert C.BASELINE_UVLF.dust_cullen and C.BASELINE_JOINT.dust_cullen
    assert C.BASELINE_HALPHA.dust_cullen, 'the Halpha baseline must pin the Cullen backbone'
    f = C.Flags(sector='uvlf', dustz=True)
    assert f.dust_cullen and 'dustC' in C.make_tag(f).split('_')
    assert not C.Flags(sector='uvlf', dustz=False).dust_cullen
    hst = C.Flags(sector='uvlf', dustz=True, jwst_uvlf=False)
    assert not hst.dust_cullen and 'dustC' not in C.make_tag(hst).split('_')
    assert not C.Flags(sector='uvlf', dustz=True, jwst_uvlf=False, dust_cullen=True).dust_cullen
    assert not C.Flags(sector='uvlf', dustz=True, dust_cullen=False).dust_cullen
    # hst_cullen (App. B): an HST-only run that KEEPS the Cullen beta, with its own tag;
    # normalised away wherever it cannot act, so it never splits one run in two
    hc = C.Flags(sector='uvlf', dustz=True, jwst_uvlf=False, hst_cullen=True)
    assert hc.dust_cullen and 'dustC' in C.make_tag(hc).split('_')
    assert C.make_tag(hc) != C.make_tag(hst)
    assert not C.Flags(sector='uvlf', dustz=True, hst_cullen=True).hst_cullen
    assert not C.Flags(sector='uvlf', dustz=False, jwst_uvlf=False, hst_cullen=True).hst_cullen
    assert C.make_tag(C.PAPER_RUNS['uvlf_hst_C']) == 'uvlf_hstonly_nolensUV_dsigacc_dustz_dustC'
    assert C.make_tag(C.PAPER_RUNS['uvlf_noC']) == 'uvlf_nolensUV_dsigacc_dustz'
    h = C.Flags(sector='halpha', backbone_from=C.make_tag(f))
    assert h.dustz and h.dust_cullen
    hb = C.Flags(sector='halpha', backbone_from='uvlf_nolensUV_dsigacc_dustz')
    assert not hb.dust_cullen
    # the Halpha tag names the backbone's dust: Cullen- and Bouwens-pinned runs
    # must not share a tag (nor a chain directory)
    assert 'dustC' in C.make_tag(h).split('_') and 'dustC' not in C.make_tag(hb).split('_')
    assert 'dustC' in C.make_tag(C.BASELINE_HALPHA).split('_')


def _uvlf_auv(path, cls, **attrs):
    """A UVLF module's AUV method, with betaAverage, bound to a stand-in object
    carrying `attrs` -- without importing MontePython."""
    import ast as _ast
    import textwrap
    src = open(path).read()
    meth = []
    for node in _ast.parse(src).body:
        if isinstance(node, _ast.ClassDef) and node.name == cls:
            for n in node.body:
                if isinstance(n, _ast.FunctionDef) and n.name in ('betaAverage', 'AUV'):
                    seg = _ast.get_source_segment(src, n, padded=True)
                    meth.append(textwrap.indent(textwrap.dedent(seg), '    '))
    assert len(meth) == 2, f'{path}: AUV or betaAverage missing'
    ns = {'np': np}
    exec('class _M:\n' + '\n'.join(meth), ns)
    m = ns['_M']()
    m.__dict__.update(attrs)
    return m.AUV


def _beta_tables():
    bp = os.path.join(C.MP_DIR, 'data', 'UVLF', 'Beta_parameters.txt')
    if not os.path.exists(bp):
        return None
    from scipy.interpolate import PchipInterpolator
    b = np.loadtxt(bp, unpack=True)
    return PchipInterpolator(b[0], b[1]), PchipInterpolator(b[0], b[2]), float(b[0][-1])


def _figures_auv():
    from scipy.interpolate import PchipInterpolator
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return _fn_from_source(os.path.join(repo, 'src', 'figures.py'), 'AUV',
                           extra={'C': C, '_BETA': None,
                                  'PchipInterpolator': PchipInterpolator})


def test_cullen_undusting_is_one_relation():
    """The dust_cullen branch of A_UV is the same in the three UVLF modules and in
    figures.AUV(dustz='cullen'), for every dustz setting. At z >= 9 it is the
    Cullen+24 Table 5 relation, held above its last node, and it joins beta(z = 8)
    and the Cullen value at z = 9 continuously."""
    root, tab = _lik_root(), _beta_tables()
    if not os.path.isdir(root) or tab is None:
        return
    bi, dbi, zmax = tab
    fig = _figures_auv()
    zs = (4.0, 7.0, 8.0, 8.5, 9.0, 10.0, 11.5, 12.5, 13.5)
    Ms = (-22.0, -20.0, -19.2, -18.0, -16.0)
    for name in ('UVLF_HST_ST_Z21', 'UVLF_HST_zle8_ST_Z21', 'UVLF_JWST_ST_Z21'):
        for dz in (False, True, 'cullen'):
            mod = _uvlf_auv(os.path.join(root, name, '__init__.py'), name,
                            betainterp=bi, dbetadMUVinterp=dbi, zmax_beta=zmax,
                            use_dustz=bool(dz), use_dust_cullen=(dz == 'cullen'))
            for z in zs:
                for M in Ms:
                    assert abs(mod(z, M) - fig(z, M, dz)) < 1e-12, (name, dz, z, M)
    zero = 4.54 + 0.2 * np.log(10) * (2.07**2) * (0.34**2)
    for M in Ms:
        # Cullen+24 Table 5 at its nodes, and halfway between the first two
        for z, b19 in ((9.0, -2.19), (9.7, -2.32), (10.4, -2.45), (11.6, -2.64)):
            bc = b19 - 0.15 * (M + 19.0)
            assert abs(fig(z, M, 'cullen') - max(0., zero + 2.07 * bc)) < 1e-12, (z, M)
        assert abs(fig(13.5, M, 'cullen') - fig(11.6, M, 'cullen')) < 1e-12
        assert abs(fig(zmax + 1e-9, M, 'cullen') - fig(zmax, M, True)) < 1e-6
        assert abs(fig(9.0 - 1e-9, M, 'cullen') - fig(9.0, M, 'cullen')) < 1e-6


def test_aha_tie():
    """aha_tie: A_Ha TIED to A_UV (paper App. C). Flags, tag, parameter vector and
    the A1 anchor; and the tied law, which must be the same in both Halpha
    modules and equal k(Ha)/k(1600) A_UV/(E_s/E_g) at the observed M_UV."""
    for conv, (es, kha) in C.AHA_TIE.items():
        f = C.Flags(sector='halpha', aha_tie=conv, aha_prior=True, rdust=False)
        assert not f.aha_prior and f.rdust, 'irrelevant flags not normalised'
        assert f'tie{conv}' in C.make_tag(f).split('_')
        v = C.varying(f)
        assert not set(C.TIED_DUST_PARS) & set(v) and 'sigma_A' in v
        for m in ('HaLF_JWST_Z21', 'BalmerDec_JWST_Z21'):
            assert not set(C.TIED_DUST_PARS) & set(C.use_nuisance(f, m))
    assert C.Flags(sector='uvlf', aha_tie='C00').aha_tie == ''
    try:
        C.Flags(sector='halpha', aha_tie='SMC')
    except AssertionError:
        pass
    else:
        raise AssertionError('an unknown tie convention was accepted')
    root, tab = _lik_root(), _beta_tables()
    if not os.path.isdir(root) or tab is None:
        return
    bi, dbi, _ = tab
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fs = [_fn_from_source(os.path.join(root, m, '__init__.py'), 'tied_A_Ha_table')
          for m in ('HaLF_JWST_Z21', 'BalmerDec_JWST_Z21')]
    # the copy in src/model.py, which the figures and the forecast evaluate
    fs.append(_fn_from_source(os.path.join(repo, 'src', 'model.py'), 'tied_A_Ha_table'))
    fig = _figures_auv()
    for es, kha in C.AHA_TIE.values():
        for z in (4.5, 5.3, 6.2):
            s1, A1, d1 = fs[0](z, bi, dbi, C.MAG_ZP, C.KAPPA_UV, kha, C.K_1600_CALZETTI, es)
            for f in fs[1:]:
                s2, A2, d2 = f(z, bi, dbi, C.MAG_ZP, C.KAPPA_UV, kha, C.K_1600_CALZETTI, es)
                assert np.allclose(s1, s2) and np.allclose(A1, A2) and np.allclose(d1, d2)
            assert np.all(np.diff(s1) > 0) and np.all(A1 >= 0.) and np.all(d1 >= -1e-12)
            for M in (-22.0, -20.0, -18.0):
                Au = fig(z, M, True)
                s = np.log10(C.KAPPA_UV) + (C.MAG_ZP - (M - Au)) / 2.5
                want = kha / (C.K_1600_CALZETTI * es) * Au
                assert abs(np.interp(s, s1, A1) - want) < 2e-3, (es, z, M)


def test_forecast_uses_the_tied_law():
    """With th['aha_tie'] set, forecast.A_Ha and the pre-floor argument are the
    tied law of model.tied_A_Ha, and the slope that replaces q is its local slope;
    without it, the fitted law, unchanged."""
    if _beta_tables() is None:
        return
    import src.forecast as FC
    s = np.linspace(-1., 2.5, 8)
    for conv in C.AHA_TIE:
        th = dict(aha_tie=conv)
        A, dA = mz.tied_A_Ha(5.0, s, conv)
        assert np.allclose(FC.A_Ha(th, s, 5.0, None), A)
        assert np.allclose(FC._x_dust(th, s, 5.0, None), A)
        assert np.allclose(FC._q_local(th, s, 5.0, None), dA)
        # frozen above the Halpha data, like the fitted r term
        zf = C.z_dust_max() + 1.5
        assert np.allclose(FC.A_Ha(th, s, zf, 'data'), mz.tied_A_Ha(C.z_dust_max(), s, conv)[0])
    th = dict(A1_dust=0.16, q_dust=0.7, r_dust=-0.16)
    assert np.allclose(FC.A_Ha(th, s, 5.0, None), mz.A_Ha(5.0, s, 0.16, 0.7, -0.16))
    assert FC._q_local(th, s, 5.0, None) == 0.7

def test_vectorised_auv_is_auv():
    """figures.AUV_vec / beta_obs, which the population code (src/population.py)
    uses on whole grids, are the scalar AUV of the likelihood, for every mode --
    in particular 'cullen', which a copy holding beta(z = 8) would miss."""
    if _beta_tables() is None:
        return
    import src.figures as F
    Ms = np.linspace(-24., -12., 49)
    for mode in (False, True, 'cullen'):
        for z in (2.0, 4.0, 6.0, 8.0, 8.5, 9.0, 10.0, 12.5):
            want = np.array([F.AUV(z, m, mode) for m in Ms])
            assert np.allclose(F.AUV_vec(z, Ms, mode), want, atol=1e-12), (mode, z)


def test_hst_modules_are_the_generated_ones():
    """The two HST UVLF modules are written by src/_gen_hst_modules.py from one
    template. A hand edit of either file, or of the template without
    regenerating, makes them drift apart silently: compare them with the render."""
    root = _lik_root()
    if not os.path.isdir(root):
        return
    import src._gen_hst_modules as G
    for cls in G.MODULES:
        f = os.path.join(root, cls, '__init__.py')
        assert open(f).read() == G.render(cls), (
            f'{cls}/__init__.py differs from _gen_hst_modules.render: regenerate '
            '(python src/_gen_hst_modules.py) or move the edit into the template')
