"""
src/figures.py -- every paper figure and table, one function each.

Notebook 07 is a thin caller over this module. The figure code lives here so a
single figure can be regenerated without executing a long notebook, and so the
code is diffable.

Conventions
-----------
* Every function takes a LIST of runs and overlays them, so any comparison the
  paper needs (joint vs sector, lensed vs not, dsig on/off) is one argument.
* Error bars everywhere: data points carry theirs, model curves carry a
  posterior band from weighted draws.
* astro_at_z() collapses the model differences between runs -- in particular it
  evaluates sigma_MUV(z) rather than a scalar, which is what makes the growth
  runs comparable with the others. Evaluating one at a fixed sigma silently
  changes every chi2.
* A run whose backbone was PINNED (the fixed-backbone Halpha fits) has those
  parameters in its .param file but NOT in its chain: MontePython omits
  sigma = 0 parameters. Run.get() falls back to the pinned value, so the same
  figure code works for both kinds of run.
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import erf

import config as C
from . import chains as mt
from . import model as mz
from . import ratios as _R
from . import forecast as FC

# name -> column in the R3/R2 draws, from ratios.PAR_NAMES rather than written
# out: a parameter inserted mid-vector shifts every column after it, and a
# hardcoded index then reads the WRONG parameter with no error.
RIX = {n: i for i, n in enumerate(_R.PAR_NAMES)}

# ---------------------------------------------------------------- style
# Paper style. Set once here so every figure is consistent and the notebooks
# need not repeat it. USETEX = True needs a working LaTeX installation; the
# mathtext/STIX fallback below pairs with Times and needs nothing.
USETEX = True

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 12,
    'axes.linewidth': 1.5,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'text.usetex': USETEX,
    'figure.dpi': 110, 'savefig.dpi': 300,
})

# Colours ordered by GREYSCALE LUMINANCE with equal contrast steps, so the
# figures survive black-and-white printing. Hues follow the navy -> teal ->
# crimson -> orange -> gold -> blue anthology.
#
# Six is the limit, not a preference: spanning the usable luminance range on
# white paper gives adjacent contrast ratios of 1.61 at six colours but only
# 1.39 at eight, which is below what the eye separates in grey. Beyond six,
# distinction has to come from LINE STYLE, which is why LINESTYLES cycles in
# step with the colours.
# RAINBOW ORDER, warm to cool, with green omitted: dark red, red, orange,
# gold, blue, violet. This is hue order, which is what a reader expects from a
# sequence of configurations, and it is deliberately NOT luminance order --
# the two are different orderings and only one can be had.
#
# Consequence, stated rather than hidden: in greyscale the first four separate
# well (worst adjacent pair 1.51), but the blue at slot 5 (L = 0.069) has almost
# the same luminance as the dark red at slot 1 (0.046), and the pale blue at
# slot 6 (0.369) sits between the orange (0.299) and the gold (0.478). With five
# or six runs on one panel colour ALONE will not survive a black-and-white
# print, which is why LINESTYLES cycles in step: two runs then differ in hue and
# in dash pattern. Up to four runs, colour alone is enough.
#
# Slots 5 and 6 are BOTH blue. That is deliberate here -- they read as a pair,
# dark and light -- and it is safe because the sector colours, not this list,
# handle the two- and three-run comparisons where confusion would matter.
PALETTE = ['#7e0314',   # dark red  L = 0.046
           '#e60615',   # red       L = 0.170
           '#f66a00',   # orange    L = 0.299
           '#e8af06',   # gold      L = 0.478
           '#004993',   # blue      L = 0.069
           '#78a7dd']   # pale blue L = 0.369
LINESTYLES = ['-', '--', '-.', (0, (3, 1, 1, 1)), ':', (0, (5, 1))]

# --- colour by MEANING, not by position in a list ------------------------
# Rainbow order above is for an EVOLVING sequence (curves at successive
# redshifts, say). For a handful of configurations the reader needs to tell
# them apart at a glance, so the sector fixes the hue and the lensing choice
# fixes the dash. That way the same run is the same colour in every panel of
# the paper, and a caption need not be consulted.
# ---- print style of the paper figures --------------------------------------
# ONE place for every size that reaches the page. The notebook that draws the
# paper (07) sets it once, F.PAPER.update(...), and every figure function reads
# it whenever its own `width`/`fs` is left at None. Widths are the PRINTED
# widths (revtex: one column 3.4 in, the page 7.0 in), so a font set here is the
# font on paper.
PAPER = dict(col_w=3.4, page_w=7.0, fs=8.0, tick_len=2.5, tick_minor=1.4,
             tick_w=0.5, spine_w=0.6, lw=1.1, err_w=0.6, dpi=600)
# These defaults ARE the paper's style, so a notebook that does not set them
# (R1, S1, the EoR budget) draws its figures exactly like notebook 07 does.


def _ticks(ax, fs, minor=True):
    """The one tick style: inward, on all four sides, sizes from PAPER."""
    ax.tick_params(direction='in', top=True, right=True, which='both',
                   labelsize=fs - 0.5, length=PAPER['tick_len'],
                   width=PAPER['tick_w'], pad=1.5)
    if minor:
        ax.tick_params(which='minor', length=PAPER['tick_minor'])
    for sp in ax.spines.values():
        sp.set_linewidth(PAPER['spine_w'])


SECTOR_COLOR = {'uvlf':   '#004993',      # blue   -- UV LF only
                'halpha': '#e60615',      # red    -- Halpha sector only
                'joint':  '#111111',      # near-black -- the joint fit
                'galaxy': '#e8af06'}      # gold -- per-galaxy samples, which
                                          # are neither a UV nor an Halpha LF

# For 2-3 arbitrary runs, take hues that are FAR apart rather than adjacent
# rainbow neighbours: blue, red, gold.
DISTINCT = ['#004993', '#e60615', '#e8af06', '#7e0314', '#f66a00', '#78a7dd']

# Explicit styling for the UV LF section, where the comparison is between DATA
# SELECTIONS and between FORMS of sigma(z) rather than between sectors. Keyed on
# a substring of the tag.
# HUE = which data.  DASH and FILL = whether the growth parameter is present.
#   blue  #004993  HST+JWST -- the BASELINE, the same blue as every other section
#   gold  #e8af06  HST only -- a separate hue, not a pale blue: a lighter shade
#                  of the baseline reads as the same run rather than another one
#   red   #e60615  HST+JWST under the LINEAR form: a different model, not a subset
# Dropping the growth parameter is shown as the SAME colour with an empty dashed
# contour, because 'the same model with one ingredient removed' reads better
# than a third hue.
UVLF_STYLE = [
    ('hstonly_nolensUV_dsigB8', dict(color='#e8af06', ls='-',  filled=True)),
    ('hstonly_nolensUV_dustz',  dict(color='#e8af06', ls='--', filled=False)),
    ('nolensUV_dsigB8',         dict(color='#004993', ls='-',  filled=True)),
    ('nolensUV_dsig_dustz',     dict(color='#e60615', ls='-',  filled=True)),
    ('nolensUV_dustz',          dict(color='#004993', ls='--', filled=False)),
]


def apply_uvlf_style(runs):
    """Stamp UVLF_STYLE onto a list of runs, in place, and return it.

    Matching is on the FIRST key whose substring appears in the tag, so the
    more specific 'hstonly_...' entries must come before the general ones --
    'nolensUV_dsigB8' is a substring of the hstonly tag too.
    """
    for r in runs:
        for key, st in UVLF_STYLE:
            if key in r.tag:
                r.color, r.ls, r.filled = st['color'], st['ls'], st['filled']
                r.styled = True          # deliberate, so the triangle honours it
                break
    return runs


def run_style(flags, i=0, by_sector=True):
    """Colour and dash for a run.

    Dash always encodes the DATA SELECTION: solid for the fiducial one, dashed
    when the lensed UV LF is ADDED, dash-dot when the lensed Halpha (MAGNIF) is
    REMOVED. That is independent of the colour and holds in every panel.

    Colour depends on what is being compared, which load_runs decides:

      by_sector=True  -- the list SPANS sectors, so the hue identifies the
          sector: UV LF blue, Halpha red, joint near-black. This is the
          convention for any figure that puts the sectors side by side.
      by_sector=False -- every run in the list is the SAME sector, so a sector
          hue would paint them all identically. Fall back to DISTINCT, whose
          first three are far apart in hue. The appendix triangles need this:
          each compares three runs from one sector.
    """
    sec = flags.get('sector')
    col = (SECTOR_COLOR.get(sec, DISTINCT[i % len(DISTINCT)]) if by_sector
           else DISTINCT[i % len(DISTINCT)])
    if flags.get('lens_uvlf', True):
        ls = '--'                       # lensed UV LF included
    elif not flags.get('lens_half', True):
        ls = '-.'                       # MAGNIF removed
    else:
        ls = '-'                        # the fiducial selection
    return col, ls

# Named roles, so no figure hardcodes a matplotlib 'C0'/'C3' -- those resolve to
# the DEFAULT cycle, not this palette.
C_FIT, C_PRED = PALETTE[0], PALETTE[1]      # fitted vs predicted / out-of-sample
C_DATA, C_REF = '0.15', '0.45'              # measurements; literature reference

plt.rcParams['axes.prop_cycle'] = plt.cycler(color=PALETTE)


def style(i):
    """Colour and line style for the i-th overlaid run. Both cycle together, so
    two runs differ in hue AND in dash pattern -- the second is what carries the
    distinction in a greyscale print."""
    return dict(color=PALETTE[i % len(PALETTE)],
                ls=LINESTYLES[i % len(LINESTYLES)])


# ==========================================================================
# 1. Runs
# ==========================================================================
@dataclass
class Run:
    tag: str
    chain: np.ndarray
    cols: dict
    pinned: dict = field(default_factory=dict)
    label: str = ''
    color: str = DISTINCT[0]
    ls: str = '-'
    filled: bool = True
    styled: bool = False
    flags: dict = field(default_factory=dict)

    def __post_init__(self):
        self.label = self.label or self.tag
        self.w = self.chain[:, 0] / self.chain[:, 0].sum()

    def has(self, name):
        return name in self.cols or name in self.pinned

    def col(self, name):
        """Per-sample values. A pinned parameter broadcasts to a constant."""
        if name in self.cols:
            return self.chain[:, self.cols[name]]
        if name in self.pinned:
            return np.full(len(self.chain), self.pinned[name])
        raise KeyError(f'{self.tag}: {name} neither sampled nor pinned')

    def med(self, name):
        x = self.col(name)
        i = np.argsort(x)
        cw = np.cumsum(self.w[i])
        return float(np.interp(0.5, cw / cw[-1], x[i]))

    def quant(self, name, q):
        x = self.col(name)
        i = np.argsort(x)
        cw = np.cumsum(self.w[i])
        return float(np.interp(q, cw / cw[-1], x[i]))

    def best(self):
        return self.chain[np.argmin(self.chain[:, 1])]

    def sample(self, n, seed=11):
        return np.random.default_rng(seed).choice(len(self.chain), n, p=self.w)


def _pinned_from_param(tag):
    """Parameters declared with sigma = 0. They never reach the chain."""
    p = f'{C.ANALYSIS_DIR}/{C.resolve_tag(tag)}.param'
    out = {}
    if not os.path.exists(p):
        return out
    for line in open(p):
        m = re.match(r"data\.parameters\['(\w+)'\] = \[([^\]]*)\]", line.strip())
        if not m:
            continue
        f = [x.strip() for x in m.group(2).split(',')]
        if float(f[3]) == 0 and f[5].strip("'\" ") == 'nuisance':
            out[m.group(1)] = float(f[0]) * float(f[4])
    return out


def _check_manifest_priors(tag, manifest_path):
    """Warn if a chain was run under priors that differ from config's.

    config.run_guard() refuses to LOAD such a chain -- but it is only called by
    launch.run(), never by this module. So a figure or a table could be produced
    from a chain whose prior boxes no longer match config, silently, and then
    tab_posterior() would score its prior-edge occupancy against the CURRENT
    ranges. Prior boxes have moved more than once, and the dust sector was
    reparametrised entirely.

    A warning rather than an assertion, deliberately: comparing an old run with
    a new one is a legitimate thing to want, and the appendix does it -- but it
    must be visible.
    """
    if not os.path.exists(manifest_path):
        print(f'WARNING {tag}: no manifest.json -- priors NOT verified against '
              'config. Figures from this run may be scored against ranges it '
              'was not sampled under.')
        return
    m = json.load(open(manifest_path))
    if 'priors' not in m or 'flags' not in m:
        print(f'WARNING {tag}: manifest predates prior tracking; priors NOT '
              'verified.')
        return
    try:
        now = {k: list(v) for k, v in C.varying(C.Flags(**m['flags'])).items()}
    except TypeError as e:
        print(f'WARNING {tag}: manifest flags do not match the current Flags '
              f'definition ({e}). This run predates a flag change.')
        return
    diff = {k: (m['priors'][k], now[k]) for k in now
            if k in m['priors'] and m['priors'][k] != now[k]}
    gone = sorted(set(m['priors']) - set(now))
    added = sorted(set(now) - set(m['priors']))
    if diff or gone or added:
        print(f'WARNING {tag}: chain priors differ from config. '
              + (f'changed={diff} ' if diff else '')
              + (f'no longer sampled={gone} ' if gone else '')
              + (f'newly sampled={added}' if added else ''))


def load_runs(tags, labels=None, colors=None):
    """tags -> [Run]. Accepts 'tag' or ('tag', 'label').

    Colour is decided for the LIST, not per run: if the tags span more than one
    sector the hue identifies the sector, and if they are all the same sector
    it would paint them identically, so DISTINCT is used instead.
    """
    # first pass: read the manifests so the sector mix is known before styling
    _flags = []
    for t in tags:
        tag = t if isinstance(t, str) else t[0]
        mf = f'{C.CHAIN_DIR}/{C.resolve_tag(tag)}/manifest.json'
        _flags.append(json.load(open(mf)).get('flags', {})
                      if os.path.exists(mf) else {})
    by_sector = len({f.get('sector') for f in _flags}) > 1

    runs = []
    for i, t in enumerate(tags):
        tag, lab = (t, None) if isinstance(t, str) else t
        resolved = C.resolve_tag(tag)
        assert glob.glob(f'{C.CHAIN_DIR}/{resolved}/*__*.txt'), f'no chains for {tag}'
        cols, _ = mt.chain_columns(f'{C.ANALYSIS_DIR}/{resolved}.param')
        chain, _ = mt.load_chains(f'{C.CHAIN_DIR}/{resolved}/*__*.txt')
        mf = f'{C.CHAIN_DIR}/{resolved}/manifest.json'
        flags = json.load(open(mf)).get('flags', {}) if os.path.exists(mf) else {}
        _check_manifest_priors(tag, mf)
        runs.append(Run(tag=tag, chain=chain, cols=cols,
                        pinned=_pinned_from_param(tag),
                        label=(labels[i] if labels else lab) or tag,
                        color=(colors[i] if colors
                               else run_style(flags, i, by_sector)[0]),
                        ls=run_style(flags, i, by_sector)[1],
                        flags=flags))
    return runs


SIGMA_KEYS = ('sigma_z_model', 'sigma_acc', 'sigma_acc_index',
              'dsigma_MUV_dz', 'sigma_break')


def sigma_keys(run, row=None):
    """The sigma(z) entries of a theta dict, from the RUN's own manifest.

    forecast.sigma_MUV_of ASSERTS these rather than defaulting them -- a missing
    key would evaluate one model with the other one's parameter -- so every
    consumer needs them, and this is the ONE place that reads them.

    A manifest without a 'sigma_z_model' key predates the 'acc' form, so the
    broken form is selected EXPLICITLY rather than left to the class default
    ('acc'): a chain is read under the form it was fitted with.

    Returns only the keys the selected model uses. A theta built from this is
    complete for forecast.sigma_MUV_of and carries nothing meaningless.
    """
    g = (lambda n: float(row[run.cols[n]]) if (row is not None and n in run.cols)
         else (run.pinned[n] if n in run.pinned else run.med(n)))
    smod = run.flags.get('sigma_z_model')
    if smod is None:
        assert 'sigma_break' in run.flags, (
            f'{run.tag}: manifest has neither sigma_z_model nor sigma_break, '
            'so the sigma(z) form it was fitted under is unknown')
        smod = 'broken'
    assert smod in C.SIGMA_Z_MODELS, f'{run.tag}: sigma_z_model={smod!r}'
    if smod == 'acc':
        idx = float(run.flags.get('sigma_acc_index', C.SIGMA_ACC_INDEX))
        if not run.has('sigma_acc'):
            # A run that did not sample the growth parameter. sigma_acc = 0 is
            # the NESTED NULL -- exactly constant scatter -- not a missing
            # value: the A.2 "no growth" runs are precisely this, and asserting
            # here would break them. It is an error only if dsig says the run
            # DID sample it.
            assert not run.flags.get('dsig'), (
                f'{run.tag} has dsig=True and sigma_z_model=acc but neither a '
                'sigma_acc column nor a pinned value')
            return dict(sigma_z_model='acc', sigma_acc=0.0,
                        sigma_acc_index=idx)
        return dict(sigma_z_model='acc', sigma_acc=g('sigma_acc'),
                    sigma_acc_index=idx)
    # BROKEN. A run with a PINNED backbone inherits the break from its SOURCE,
    # not from its own flags, which normalise sigma_break away when dsig is off.
    brk = float(run.flags.get('sigma_break', 0.) or 0.)
    if brk == 0. and 'dsigma_MUV_dz' in run.pinned:
        brk = float(C.source_flag(run.flags.get('backbone_from', 'uvlf'),
                                  'sigma_break', 0.))
    return dict(sigma_z_model='broken', sigma_break=brk,
                dsigma_MUV_dz=(g('dsigma_MUV_dz') if run.has('dsigma_MUV_dz')
                               else 0.))


def astro_at_z(run, z, row=None):
    """Backbone dict for mz.* at redshift z.

    sigma_MUV is evaluated AT z, using dsigma_MUV_dz when the run has it either
    sampled or pinned. A dsig run evaluated at a scalar sigma is a different
    model, and reports different chi2 for the same chain.
    """
    g = (lambda n: float(row[run.cols[n]]) if (row is not None and n in run.cols)
         else (run.pinned[n] if n in run.pinned else run.med(n)))
    # WHICH MODEL. A property of the RUN, from its manifest, never of the
    # code that reads it. A manifest without a 'sigma_z_model' key predates
    # the 'acc' form; for it the presence of sigma_break is asserted and
    # 'broken' selected explicitly.
    # WHICH MODEL, and its parameters: one rule, in sigma_keys() above.
    sk = sigma_keys(run, row)
    # ONE implementation of sigma_MUV(z): mz.sigma_MUV_of_z, which applies the
    # freeze and the floor. The four likelihood modules carry their own copies
    # because they cannot import this package; a convention test pins them.
    sig = (mz.sigma_MUV_of_z(z, g('sigma_MUV'), model='acc',
                             sigma_acc=sk['sigma_acc'],
                             index=sk['sigma_acc_index'],
                             z_freeze=C.z_uvlf_max())
           if sk['sigma_z_model'] == 'acc'
           else mz.sigma_MUV_of_z(z, g('sigma_MUV'), sk['dsigma_MUV_dz'],
                                  sk['sigma_break'], z_freeze=C.z_uvlf_max()))
    return dict(epsstar=10**g('log10_epsstar'),
                dlog10epsstardz=g('dlog10epsstardz'),
                Mc=10**g('log10_Mc'), alphastar=g('alphastar'),
                betastar=g('betastar'),
                dlog10Mc_dz=g('dlog10Mc_dz') if run.has('dlog10Mc_dz') else 0.,
                sigma_MUV=float(sig))


def line_pars(run, row=None):
    g = (lambda n: float(row[run.cols[n]]) if (row is not None and n in run.cols)
         else (run.pinned[n] if n in run.pinned else run.med(n)))
    # A_Ha TIED to A_UV (Flags.aha_tie): no A1, q, r. .get(): a manifest that
    # predates the flag was fitted with the free law.
    tie = run.flags.get('aha_tie', '')
    return dict(dkappa=g('dkappa'), p_Ha=g('p_Ha'), f_Ha=g('f_Ha'),
                A1=None if tie else g('A1_dust'), q=None if tie else g('q_dust'),
                sigma_A=g('sigma_A'), aha_tie=tie,
                r=g('r_dust') if run.has('r_dust') else 0.,
                beta1=g('beta1') if run.has('beta1') else 0.,
                # config.NATT_PRIOR[0], never a literal. Reached only by a
                # run that does not sample n_att, i.e. a UVLF-only fit, whose
                # derived quantities then carry an ASSUMED attenuation curve.
                n_att=g('n_att') if run.has('n_att') else C.NATT_PRIOR[0])


def th_of(run, z, row=None):
    """The parameter dict src/forecast.py expects, built from a Run.

    ONE place where a Run is translated into forecast parameters, so the figure
    code and the forecast evaluate the same functions rather than each writing
    p_eff and the scatter budget out again.

    NOTE on sigma_MUV. astro_at_z() has already evaluated sigma_MUV AT z,
    including the pinned-backbone inheritance of the sigma(z) FORM from the
    source run. So the value handed over is the evaluated one and the slope is
    set to zero, which makes forecast.sigma_MUV_of() a no-op rather than
    applying the redshift growth a second time.
    """
    a = astro_at_z(run, z, row)
    lp = line_pars(run, row)
    # sigma_MUV comes back ALREADY evaluated at z, so the growth is switched
    # off here and forecast.sigma_MUV_of becomes a no-op rather than applying
    # the redshift dependence a second time. 'broken' with both terms zero is
    # the identity for either model.
    return dict(sigma_z_model='broken',
                dkappa=lp['dkappa'], p_Ha=lp['p_Ha'], f_Ha=lp['f_Ha'],
                A1_dust=lp['A1'], q_dust=lp['q'], r_dust=lp['r'], aha_tie=lp['aha_tie'],
                sigma_A=lp['sigma_A'], beta1=lp['beta1'], n_att=lp['n_att'],
                sigma_MUV=a['sigma_MUV'], dsigma_MUV_dz=0.0, sigma_break=0.0)


# ==========================================================================
# 2. Cosmology-only machinery, cached
# ==========================================================================
_COSMO, _TABS = None, {}


def cosmo():
    global _COSMO
    if _COSMO is None:
        _COSMO = mz.run_CLASS_z21()
        C.assert_cosmology(_COSMO)
    return _COSMO


def tab(z):
    zk = round(float(z), 10)
    if zk not in _TABS:
        _TABS[zk] = mz.sfr_cosmo_tables_z21(zk, cosmo())
    return _TABS[zk]


_P25, _W25 = np.polynomial.legendre.leggauss(25)


# The frame the published luminosity functions are quoted in, from config.
H_REF, OM_REF = C.DATA_REF_COSMO


def rcom(z, h, Om):
    x = z / 2. * _P25 + z / 2.
    return mz.C_KMS * (z / 2.) * np.dot(
        1. / np.sqrt(Om * (1 + x)**3 + 1. - Om), _W25) / (100. * h)


def dVdz(z, h, Om):
    return rcom(z, h, Om)**2 / np.sqrt(Om * (1 + z)**3 + 1. - Om)


def gl_nodes(z1, z2, h, Om):
    n = 2 if (z2 - z1) <= 1.01 else 3
    x, glw = np.polynomial.legendre.leggauss(n)
    zk = (z2 - z1) / 2. * x + (z2 + z1) / 2.
    wv = glw * np.array([dVdz(z, h, Om) for z in zk])
    return zk, wv / wv.sum()


_BETA = None


def AUV(z, MUV, dustz=False):
    """Overzier+11 undusting, identical to the UVLF likelihood.

    dustz=False applies no correction above the beta tabulation's z = 8
    endpoint. dustz=True sets beta(z>8) = beta(z=8) -- see the AUV docstring in
    the likelihood modules. dustz='cullen' is a run with Flags.dust_cullen: the
    Cullen+24 slopes at z >= 9, linear in z between z = 8 and 9. Both the
    endpoint and the rate are read from the data file, so this cannot drift from
    what the MCMC used.
    """
    global _BETA
    if _BETA is None:
        b = np.loadtxt(f'{C.MP_DIR}/data/UVLF/Beta_parameters.txt', unpack=True)
        # zmax is CACHED WITH the interpolators, not recomputed at the call
        # site: it is the last redshift the beta table covers and it decides
        # where the dustz branch switches, so a copy of it anywhere else is a
        # second definition of the same endpoint.
        _BETA = (PchipInterpolator(b[0], b[1]), PchipInterpolator(b[0], b[2]),
                 float(b[0][-1]))
    bi, dbi, zmax = _BETA

    def _beta(zz):
        if MUV < -19.5:
            return dbi(zz) * (MUV + 19.5) + bi(zz)
        return (bi(zz) + 2.33) * np.exp((dbi(zz) * (MUV + 19.5))
                                        / (bi(zz) + 2.33)) - 2.33
    if z < 2.5:
        return 0.0
    if z > zmax:
        if not dustz:
            return 0.0
        beta = float(_beta(zmax))
        if dustz == 'cullen':
            # identical to the likelihood modules' use_dust_cullen branch
            beta_c = (np.interp(z, (9.0, 10.4, 11.6), (-2.19, -2.45, -2.64))
                      - 0.15 * (MUV + 19.0))
            w = min(1.0, (z - zmax) / (9.0 - zmax))
            beta = (1.0 - w) * beta + w * beta_c
    else:
        beta = float(_beta(z))
    # IDENTICAL to the three UVLF likelihood modules, down to the naming of
    # sigmabeta, so a textual comparison can pin them together. The log-normal
    # scatter term is NOT decoration: it moves the A_UV zero point from
    # beta = -2.193 to -2.303, the value both papers quote.
    sigmabeta = 0.34
    return max(0.0, 4.54 + 0.2 * np.log(10) * (2.07**2) * (sigmabeta**2)
               + 2.07 * beta)  # Overzier 2011


def auv_mode(flags):
    """The `dustz` argument of AUV that reproduces the undusting of a run with
    these Flags: 'cullen' when z > 8 is undusted with the Cullen+24 slopes (the
    baselines), else the dustz switch itself. Every caller that converts M_UV to
    SFR for a given run goes through this, never through flags.dustz alone."""
    return 'cullen' if flags.dust_cullen else flags.dustz


def dAUV_dlogsfr(z, logsfr, dustz):
    """d A_UV / d log10 SFR at fixed z, as the UV LF undusting implies it.

    A_UV is a function of the OBSERVED magnitude and log SFR of the INTRINSIC one,
    M_int = M_obs - A_UV(M_obs), so dA/ds = -2.5 A' / (1 - A'), A' = dA_UV/dM_obs.
    On the bright branch of the beta relation (M_obs < -19.5) A' = 2.07 dbeta/dM
    is constant, so the slope is too: 0.56 mag/dex at z = 5. Returns (slope,
    M_obs of a galaxy at that SFR)."""
    def s_of(M):
        return (C.MAG_ZP - (M - AUV(z, M, dustz))) / 2.5 + np.log10(C.KAPPA_UV)
    M = brentq(lambda m: s_of(m) - logsfr, -26., -12.)
    h = 0.01
    Ap = (AUV(z, M + h, dustz) - AUV(z, M - h, dustz)) / (2. * h)
    return -2.5 * Ap / (1. - Ap), M


def beta_obs(z, MUV, dustz):
    """Mean OBSERVED UV slope at observed M_UV (z scalar, M_UV an array): the beta
    of AUV, vectorised, for the three undusting modes. Above the end of the
    Bouwens+14 table (z = 8) it exists only for dustz = True (held at z = 8) and
    'cullen' (Cullen+24, linear in z between z = 8 and 9). Pinned to AUV by
    tests/test_conventions.py::test_vectorised_auv_is_auv."""
    AUV(6.0, -19.0, True)                      # loads the beta table into _BETA
    bi, dbi, zmax = _BETA
    M = np.asarray(MUV, dtype=float)
    assert z <= zmax or dustz, f'no beta above z = {zmax} with dustz = False'

    def _b(zz):
        b, db = float(bi(zz)), float(dbi(zz))
        return np.where(M < -19.5, db * (M + 19.5) + b,
                        (b + 2.33) * np.exp(db * (M + 19.5) / (b + 2.33)) - 2.33)
    if z <= zmax:
        return _b(z)
    beta = _b(zmax)
    if dustz == 'cullen':
        beta_c = (np.interp(z, (9.0, 10.4, 11.6), (-2.19, -2.45, -2.64))
                  - 0.15 * (M + 19.0))
        w = min(1.0, (z - zmax) / (9.0 - zmax))
        beta = (1.0 - w) * beta + w * beta_c
    return beta


def AUV_vec(z, MUV, dustz):
    """AUV over an array of OBSERVED M_UV at one z: the same expression, the same
    switches (zero below z = 2.5, and above the table end with dustz = False)."""
    M = np.asarray(MUV, dtype=float)
    AUV(6.0, -19.0, True)
    if z < 2.5 or (z > _BETA[2] and not dustz):
        return np.zeros_like(M)
    beta = beta_obs(z, M, dustz)
    sigmabeta = 0.34
    return np.maximum(0.0, 4.54 + 0.2 * np.log(10) * (2.07**2) * (sigmabeta**2)
                      + 2.07 * beta)


# ==========================================================================
# 3. Data, prepared exactly as the likelihoods prepare it
# ==========================================================================
def dec_data(dec_tsujita, tsu_nonpara=False):
    """The decrement rows the likelihood sees, prepared as its __init__ does.

    Which FILE depends on the flag, so this takes it rather than defaulting --
    the same lesson as uvlf_data. The per-row sigma in column 6 is used only
    when the Tsujita rows are in, matching launch.install's use_row_sigma.

    tsu_nonpara selects the SFH-variant input (Tsujita rows with their
    non-parametric SFRs), as launch.install does for Flags.tsu_nonpara.

    Returns (z, logsfr_salpeter, logD_obs, sig_logD).
    """
    f = ('sandles_decrement_data.txt' if not dec_tsujita else
         'decrement_sandles_tsujita_nonpara.txt' if tsu_nonpara else
         'decrement_sandles_tsujita.txt')
    d = np.loadtxt(f'{C.DATA_DIR}/{f}')
    sig = np.full(len(d), C.DEC_FRAC_ERR / np.log(10.))
    if dec_tsujita:
        assert d.shape[1] >= 7, f'{f}: no per-row sigma column'
        sig = np.where(d[:, 6] > 0., d[:, 6], sig)
    return d[:, 0], d[:, 1] + C.CHABRIER_TO_SALPETER, np.log10(d[:, 4]), sig


def _dustz_of(runs):
    """The dustz flag shared by a list of runs, or by one run.

    ASSERTS that they agree: dustz changes the data, so a figure overlaying a
    dustz run on a non-dustz one needs two prepared arrays, not one, and silently
    picking either is wrong. r.flags['dustz'] rather than .get(): a run with no
    recorded flag must fail, not default.
    """
    rs = runs if isinstance(runs, (list, tuple)) else [runs]
    # 'cullen' for a run with Flags.dust_cullen, which AUV reads as dustz=True
    # plus the Cullen+24 slopes above z = 8. .get() HERE, unlike dustz: a run
    # whose manifest predates the flag was fitted without it.
    dz = {('cullen' if r.flags.get('dust_cullen', False) else bool(r.flags['dustz']))
          for r in rs}
    assert len(dz) == 1, (
        f'runs disagree on dustz {dz}: prepare the data per run, as the model '
        'curves already are')
    return dz.pop()


def uvlf_data(era, dustz):
    """Floor -> undust -> AP, in the likelihood's order. Returns the array the
    model is compared against, NOT the raw file.

    dustz HAS NO DEFAULT, deliberately. It changes the DATA: with dustz=True the
    beta tabulation is held at its z = 8 endpoint and the undusting continues
    above it, with dustz=False the correction is set to zero there. Every caller
    must pass the flag of the run whose data it is preparing.

    No default: every fitted run uses dustz=True, and preparing the JWST rows
    without the correction would shift M_UV by up to 0.75 mag at the bright end
    (below z = 8 the two agree exactly, so the HST rows would hide the error).
    """
    h, Om = cosmo().h(), cosmo().Omega_m()
    if era == 'hst':
        a = np.loadtxt(f'{C.DATA_DIR}/UVLF_HST.txt')
        a[:, 4] = np.maximum(C.MIN_ERROR * a[:, 3], a[:, 4])
        for i in range(len(a)):
            z, M, wdt = a[i, 0], a[i, 1], a[i, 2]
            nw = wdt - AUV(z, M + wdt / 2, dustz) + AUV(z, M - wdt / 2, dustz)
            a[i, 1] -= AUV(z, M, dustz); a[i, 2] = nw
            a[i, 3] *= wdt / nw; a[i, 4] *= wdt / nw
        for z in np.unique(a[:, 0]):
            s = a[:, 0] == z
            Vr = ((rcom(z + .5, H_REF, OM_REF)**3 - rcom(z - .5, H_REF, OM_REF)**3)
                  / (rcom(z + .5, h, Om)**3 - rcom(z - .5, h, Om)**3))
            a[s, 3:] *= Vr
            a[s, 1] -= 5. * np.log10(rcom(z, h, Om) / rcom(z, H_REF, OM_REF))
        return a
    a = np.loadtxt(f'{C.DATA_DIR}/UVLF_JWST.txt')
    # PER DATASET, exactly as UVLF_JWST_ST_Z21 does it: the lensed rows
    # (Bouwens+22 HFF and GLIMPSE) carry the larger floor because their published
    # errors omit the magnification systematic. A flat floor here would draw the
    # lensed points with error bars smaller than the likelihood used.
    _lens = np.isin(a[:, 7].astype(int), C.LENSED_IDS['UVLF_JWST_ST_Z21'])
    _floor = np.where(_lens, C.MIN_ERROR_LENSED, C.MIN_ERROR)
    for k in (6, 8):               # sigma_plus, sigma_minus: each side floored
        a[:, k] = np.maximum(_floor * a[:, 5], a[:, k])
    for i in range(len(a)):
        z, M, wdt = a[i, 0], a[i, 3], a[i, 4]
        if AUV(z, M, dustz) == 0.0 and AUV(z, M - wdt / 2, dustz) == 0.0:
            continue
        nw = wdt - AUV(z, M + wdt / 2, dustz) + AUV(z, M - wdt / 2, dustz)
        a[i, 3] -= AUV(z, M, dustz); a[i, 4] = nw
        a[i, [5, 6, 8]] *= wdt / nw
    for i in range(len(a)):
        ze, z1, z2 = a[i, 0], a[i, 1], a[i, 2]
        Vr = ((rcom(z2, H_REF, OM_REF)**3 - rcom(z1, H_REF, OM_REF)**3)
              / (rcom(z2, h, Om)**3 - rcom(z1, h, Om)**3))
        a[i, [5, 6, 8]] *= Vr
        a[i, 3] -= 5. * np.log10(rcom(ze, h, Om) / rcom(ze, H_REF, OM_REF))
    return a


def half_data():
    """The HaLF rows as the likelihood uses them: the per-dataset error floor
    (MIN_ERROR, or MIN_ERROR_LENSED for LENSED_IDS['HaLF_JWST_Z21']), then the
    cosmology conversion. No undusting: the model predicts OBSERVED light.
    Columns: z_eff z1 z2 logL dlogL Phi sigma_plus dataset sigma_minus."""
    h, Om = cosmo().h(), cosmo().Omega_m()
    a = np.loadtxt(f'{C.DATA_DIR}/HaLF.txt')
    floor = np.where(np.isin(a[:, 7].astype(int), C.LENSED_IDS['HaLF_JWST_Z21']),
                     C.MIN_ERROR_LENSED, C.MIN_ERROR)
    for k in (6, 8):               # sigma_plus, sigma_minus: each side floored
        a[:, k] = np.maximum(floor * a[:, 5], a[:, k])
    for i in range(len(a)):
        z, z1, z2 = a[i, 0], a[i, 1], a[i, 2]
        Vr = ((rcom(z2, H_REF, OM_REF)**3 - rcom(z1, H_REF, OM_REF)**3)
              / (rcom(z2, h, Om)**3 - rcom(z1, h, Om)**3))
        a[i, [5, 6, 8]] *= Vr
        a[i, 3] += 2. * np.log10(rcom(z, h, Om) / rcom(z, H_REF, OM_REF))
    return a


# ==========================================================================
# 4. Model evaluation
# ==========================================================================
# sd of A = max(0, X), X ~ N(x, sigma_A). RE-EXPORTED from src/model.py, where
# it lives so that src/forecast.py can use it without pulling in matplotlib and
# CLASS. The name is kept here so existing call sites keep working.
sd_A_trunc = mz.sd_A_trunc


def phi_uvlf(run, zrow, Mgrid, dM, row=None):
    """Model UVLF. Donnan rows (dataset 1) are dV/dz-weighted over their window;
    the lensed sets are evaluated at z_eff, matching the likelihood."""
    ze, z1, z2, dset = zrow
    if int(dset) != 1:
        a = astro_at_z(run, ze, row)
        t = tab(ze)
        return np.array([mz.phi_uvlf_z21(t, M, dM, a) for M in np.atleast_1d(Mgrid)])
    zk, wv = gl_nodes(z1, z2, cosmo().h(), cosmo().Omega_m())
    out = 0.
    for z, wz in zip(zk, wv):
        a = astro_at_z(run, z, row)
        t = tab(z)
        out = out + wz * np.array([mz.phi_uvlf_z21(t, M, dM, a)
                                   for M in np.atleast_1d(Mgrid)])
    return out


def phi_half(run, z1, z2, Lc, dL, row=None, sig_extra=0.):
    """sig_extra [dex]: an Halpha scatter independent of the UV, added in
    quadrature inside the convolution. Zero reproduces the fitted model."""
    zk, wv = gl_nodes(z1, z2, cosmo().h(), cosmo().Omega_m())
    m = 0.
    for z, wz in zip(zk, wv):
        a = astro_at_z(run, z, row)
        t = tab(z)
        ls = mz.logSFR_from_tables_z21(t, a)
        # freeze_z=None: the figures show the model as fitted, unfrozen in z.
        # The forecast freezes; that difference is an ARGUMENT to the shared
        # function, not a second copy of it.
        th = th_of(run, z, row)
        mu = FC.make_logL_of(th, None, freeze_z=None)('Ha', ls, z) \
            + FC.LOG_LSUN_ERG
        sHa = np.hypot(FC.sigma_line_dex(th, 'Ha', None, logsfr=ls, z=z,
                                         freeze_z=None), sig_extra)
        g = 0.5 * (erf((mu - (Lc - dL / 2)) / (sHa * np.sqrt(2)))
                   - erf((mu - (Lc + dL / 2)) / (sHa * np.sqrt(2))))
        m += wz * simpson(t['H'] * g / dL, x=t['Mh'])
    return m


# ==========================================================================
# 5. Figures -- parameter space
# ==========================================================================
LATEX = {'alphastar': r'$\alpha_*$', 'betastar': r'$\beta_*$',
         'log10_epsstar': r'$\log_{10}\epsilon_*$',
         'dlog10epsstardz': r'$d\log_{10}\epsilon_*/dz$',
         'log10_Mc': r'$\log_{10}M_c$', 'sigma_MUV': r'$\sigma_{M_{\rm UV}}$',
         'sigma_acc': r'$\sigma_{\rm acc}$',
         'dsigma_MUV_dz': r'$d\sigma_{M_{\rm UV}}/dz$',
         'dkappa': r'$\Delta\kappa$', 'p_Ha': r'$p_{{\rm H}\alpha}$',
         'f_Ha': r'$f_{{\rm H}\alpha}$', 'A1_dust': r'$A_1$', 'q_dust': r'$q$', 'r_dust': r'$r$',
         'sigma_A': r'$\sigma_A$', 'beta1': r'$\beta_1$',
         'n_att': r'$n_{\rm att}$'}


def fig_triangle(runs, params=None, out=None, width=None, fs=None):
    """Corner plot. Colours come from run_style, so a run is the same colour
    here as in every other panel; with unrelated runs the fallback is DISTINCT,
    whose first three (blue, red, gold) are far apart in hue rather than being
    adjacent rainbow neighbours.

    Overlay. mt.triangle handles per-run missing parameters natively, but a
    run that sampled NONE of `params` would contribute an empty panel set, so
    those are dropped."""
    params = params or [n for n in runs[0].cols
                        if n not in ('mult', 'mloglkl', 'sigma8', 'Omega_m')]
    sel = [r for r in runs if any(p in r.cols for p in params)]
    # Dashes in a corner plot cost readability, so they are used ONLY where they
    # carry information: when a style was set deliberately (apply_uvlf_style),
    # two runs share a colour and the dash plus the empty contour is what
    # separates them. The dash that run_style derives from the data selection is
    # for LINE plots, where colours may repeat across panels; here every run
    # already has its own colour, so the contours stay solid and filled.
    # SIZED FOR THE PAGE: `width` is the printed width (default the full page,
    # since a corner of 7-9 parameters is unreadable in one column), split
    # evenly into panels; label and tick fonts and tick sizes from PAPER.
    width, fs = width or PAPER['page_w'], fs or PAPER['fs']
    fig = mt.triangle([(r.label, r.chain, r.cols, r.color,
                        dict(filled=getattr(r, 'filled', True),
                             ls=r.ls if getattr(r, 'styled', False) else '-'))
                       for r in sel],
                      [(p, LATEX.get(p, p.replace('_', r'\_'))) for p in params],
                      out=None, panel=width / len(params), label_fs=fs,
                      tick_fs=fs - 1.5, thin_to=20000)
    # margins as small as the labels allow, so the cropped figure is close to
    # `width` and prints at the font set in PAPER; gaps wide enough that the
    # rotated tick labels of neighbouring panels do not touch
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.075, top=0.995,
                        wspace=0.12, hspace=0.12)
    for ax in fig.axes:
        ax.tick_params(length=PAPER['tick_len'], width=PAPER['tick_w'], pad=1.5)
        for sp in ax.spines.values():
            sp.set_linewidth(PAPER['spine_w'])
    if out:
        fig.savefig(out, dpi=PAPER['dpi'], bbox_inches='tight', pad_inches=0.015)
    return fig


def fig_sfr_mh(runs, zs=(5., 7., 9.), out=None, n_draw=120):
    """SFR(Mh) with the mass range the data actually anchor.

    The shaded band is the halo-mass range whose mean M_UV falls inside the
    fitted UVLF magnitudes at that redshift: outside it the relation is an
    extrapolation, which matters because the forecast integrates over all Mh.
    """
    # dustz per RUN: it changes the DATA, so a run fitted with it on must not be
    # compared against points prepared with it off.
    _dz = _dustz_of(runs)
    jw, hst = uvlf_data('jwst', _dz), uvlf_data('hst', _dz)
    fig, axes = plt.subplots(1, len(zs), figsize=(4.1 * len(zs), 3.9),
                             sharey=True, constrained_layout=True)
    for ax, z in zip(np.atleast_1d(axes), zs):
        t = tab(z)
        for r in runs:
            idx = r.sample(n_draw)
            cur = []
            for i in idx:
                a = astro_at_z(r, z, r.chain[i])
                cur.append(mz.logSFR_from_tables_z21(t, a))
            cur = np.array(cur)
            ax.fill_between(t['Mh'], np.percentile(cur, 16, axis=0),
                            np.percentile(cur, 84, axis=0), color=r.color,
                            alpha=0.30, lw=0)
            ax.plot(t['Mh'], np.median(cur, axis=0), color=r.color, lw=1.8,
                    label=r.label)
        # anchored range, from the fiducial run's mean relation
        a0 = astro_at_z(runs[0], z)
        muv = mz.muUV_from_tables_z21(t, a0)
        dat = np.vstack([np.c_[hst[:, 0], hst[:, 1]], np.c_[jw[:, 0], jw[:, 3]]])
        near = dat[np.abs(dat[:, 0] - z) < 0.75]
        if len(near):
            lo, hi = near[:, 1].min(), near[:, 1].max()
            inside = t['Mh'][(muv <= hi) & (muv >= lo)]
            if len(inside):
                ax.axvspan(inside.min(), inside.max(), color='0.85', zorder=0)
                ax.text(inside.min(), ax.get_ylim()[0], ' anchored by data',
                        fontsize=7, va='bottom', color=C_DATA)
        ax.set(xscale='log', xlabel=r'$M_h\ [M_\odot]$', title=f'$z={z:g}$')
    np.atleast_1d(axes)[0].set_ylabel(r'$\log_{10}\,$SFR $[M_\odot\,{\rm yr}^{-1}]$')
    np.atleast_1d(axes)[0].legend(fontsize=7.5, frameon=False)
    if out:
        fig.savefig(out, dpi=300, bbox_inches='tight')
    return fig


def fig_epsstar(runs, zs=(5., 8., 11.), out=None, n_draw=120):
    """f_star(Mh, z): the double power law itself, with its band."""
    fig, axes = plt.subplots(1, len(zs), figsize=(4.1 * len(zs), 3.9),
                             sharey=True, constrained_layout=True)
    for ax, z in zip(np.atleast_1d(axes), zs):
        t = tab(z)
        for r in runs:
            idx = r.sample(n_draw)
            cur = np.array([mz.fstar_z21(z, t['Mh'], astro_at_z(r, z, r.chain[i]),
                                         t['OmB_over_OmM']) for i in idx])
            ax.fill_between(t['Mh'], np.percentile(cur, 16, axis=0),
                            np.percentile(cur, 84, axis=0), color=r.color,
                            alpha=0.30, lw=0)
            ax.plot(t['Mh'], np.median(cur, axis=0), color=r.color, lw=1.8,
                    label=r.label)
            ax.axvline(10**r.med('log10_Mc'), color=r.color, ls=':', lw=1)
        ax.set(xscale='log', yscale='log', xlabel=r'$M_h\ [M_\odot]$',
               title=f'$z={z:g}$')
    np.atleast_1d(axes)[0].set_ylabel(r'$f_*$')
    np.atleast_1d(axes)[0].legend(fontsize=7.5, frameon=False)
    np.atleast_1d(axes)[0].text(0.03, 0.03, r'dotted: $M_c$', fontsize=7,
                                transform=np.atleast_1d(axes)[0].transAxes)
    if out:
        fig.savefig(out, dpi=300, bbox_inches='tight')
    return fig


# Bregou, Boylan-Kolchin & Munoz 2026 (arXiv:2612.15678), Eq. 14 at the pivot mass 10^11 Msun:
#     sigma_UV(z) = max[ min(sigma_UV), sigma_UV,0 + dsigma_UV/dz (z - 8) ]      [mag]
# the scatter of M_UV at fixed halo mass, i.e. the quantity of our sigma~_MUV(z), fitted to the
# UV LFs we fit (Bouwens+21 at z = 4-8, Donnan+24 at z = 9-12.5; their Sec. 2.3).
# Only their over-parameterized model is drawn: all 14 parameters free, i.e. the star formation
# efficiency (alpha, beta, M_c, epsilon_* and their four redshift slopes), the scatter (sigma_UV,0,
# dsigma_UV/dz, dsigma_UV/dlog10 M_h, min(sigma_UV)) and the dust (C_0, C_1).
# Values: (median, +error, -error) of their Table B1 (median and 1 sigma). The halo-mass slope is
# 0.00 +0.25 -0.27 about 10^11 Msun, so at the pivot mass it does not enter.
BREGOU26_Z_PIV = 8.
BREGOU26 = dict(s0=(0.40, 0.20, 0.21),        # sigma_UV,0
                dsdz=(0.35, 0.09, 0.11),      # dsigma_UV/dz
                smin=(0.70, 0.11, 0.12),      # min(sigma_UV)
                label=('Bregou+26, general model'))

# Nikolic, Mesinger & Murray 2026 (arXiv:2611.18850), Fig. 13: total scatter of M_UV at fixed halo
# mass (10^10.8 Msun), from UV LFs at z = 8-12 and clustering at z = 6-10.5. The band of the figure
# is a posterior, not a formula; the one number they quote is at z = 10: (z, median, +error, -error).
NIKOLIC26 = (10., 1.36, 0.36, 0.39)

def fig_sigma_muv(runs, zg=None, out=None, n_draw=200, width=None, fs=None, xlim=None,
                  band_pct=(16., 84.), bregou=True, nickolic=True):
    """sigma_MUV(z), per draw, through mz.sigma_MUV_of_z.

    The form is read from the RUN's manifest via sigma_keys and evaluated by the
    one implementation, which carries the floor and the freeze with it. Writing
    either form out here would give an accretion-form run a flat line -- on the
    figure that IS the sigma(z) result.

    Each run is drawn only over the redshifts its UV LF reaches: to C.z_uvlf_max()
    (frozen above it, dotted line) when the JWST bins are in, to the last HST
    redshift when they are not -- beyond it an HST-only curve would be an
    extrapolation of a growth the HST data do not measure. Solid = the growth
    parameter was sampled, dashed = held. Sizes from PAPER; the line styles are
    explained in the caption, not in a title.

    bregou=True adds the sigma_UV(z) of the over-parameterized model of Bregou+26
    (grey), over the redshifts of the UV LFs they fit, which are ours (z = 4 to
    C.z_uvlf_max()): the curve at the median parameters of their Table B1, and a
    band from the quoted errors. The errors of sigma_UV,0 and of the slope are
    added in quadrature on the rising branch (no covariance is published), those
    of min(sigma_UV) hold on the floor, and each edge of the band is the larger
    of the two branches, as the curve is.

    ylim is left free: sigma(12.5) reaches ~2 under the fitted accretion form,
    so a fixed ceiling clips the upper percentile.
    """
    width, fs = width or PAPER['col_w'], fs or PAPER['fs']
    zg = np.linspace(3.5, 13., 100) if zg is None else zg
    z_hst = float(np.max(uvlf_data('hst', False)[:, 0]))
    fig, ax = plt.subplots(figsize=(width, 0.68 * width))
    for r in runs:
        sk = sigma_keys(r)
        acc = sk['sigma_z_model'] == 'acc'
        grow = C.sigma_z_name(sk['sigma_z_model'])
        gv = (r.col(grow) if r.has(grow)
              else np.full(len(r.chain), float(sk[grow])))
        s0 = r.col('sigma_MUV')
        zr = zg if r.flags.get('jwst_uvlf', True) else zg[zg <= z_hst]
        cur = np.array([
            mz.sigma_MUV_of_z(zr, s0[i], model='acc', sigma_acc=gv[i],
                              index=sk['sigma_acc_index'],
                              z_freeze=C.z_uvlf_max())
            if acc else
            mz.sigma_MUV_of_z(zr, s0[i], gv[i], sk['sigma_break'],
                              z_freeze=C.z_uvlf_max())
            for i in r.sample(n_draw)])
        lo, hi = np.percentile(cur, list(band_pct), axis=0)
        ax.fill_between(zr, lo, hi, color=r.color, alpha=0.3, lw=0, zorder=2)
        ax.plot(zr, np.median(cur, axis=0), color=r.color, lw=PAPER['lw'],
                ls='-' if r.has(grow) else '--', label=r.label, zorder= 2)
    if bregou:
        (b0, b0p, b0m), (bs, bsp, bsm), (bf, bfp, bfm) = (BREGOU26[k] for k in ('s0', 'dsdz', 'smin'))
        zb = np.linspace(4., C.z_uvlf_max(), 200)
        dz = zb - BREGOU26_Z_PIV
        lin = b0 + bs * dz                                         # rising branch of Eq. 14
        up = np.hypot(b0p, dz * np.where(dz > 0., bsp, bsm))       # its +error and -error
        dn = np.hypot(b0m, dz * np.where(dz > 0., bsm, bsp))
        ax.fill_between(zb, np.maximum(bf - bfm, lin - dn), np.maximum(bf + bfp, lin + up),
                        color='k', alpha=0.1, lw=0, zorder=0)
        ax.plot(zb, np.maximum(bf, lin), color='k', lw=0.3 * PAPER['lw'], ls='-.',
                label=BREGOU26['label'], zorder=0)

    if nickolic:
        zn, sn, snp, snm = NIKOLIC26
        ax.errorbar([zn], [sn], yerr=[[snm], [snp]], fmt='s', ms=3., color='0.35', mfc='white',
                    elinewidth=0.85 * PAPER['lw'], capsize=1.5, label="Nikoli\\'c+26", zorder=2)
        
    ax.axvline(C.z_uvlf_max(), color='0.6', lw=PAPER['spine_w'], ls=':', zorder=2)
    ax.set_xlabel('$z$', fontsize=fs, labelpad=1.)
    ax.set_ylabel(r'$\tilde\sigma_{M_{\rm UV}}(z)$ [mag]', fontsize=fs, labelpad=1.5)
    ax.set_ylim(bottom=0.)
    _ticks(ax, fs)
    ax.legend(fontsize=fs - 0.5, frameon=False, loc='upper left', handlelength=1.6,
              labelspacing=0.3)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.98, bottom=0.15)
    if xlim:
        ax.set_xlim(*xlim)
    if out:
        fig.savefig(out, dpi=PAPER['dpi'], bbox_inches='tight', pad_inches=0.015)
    return fig

# ==========================================================================
# 6. Figures -- data space
# ==========================================================================
DSET_UV = {1: 'Donnan+24', 2: 'Bouwens+22 HFF', 3: 'GLIMPSE'}
DSET_HA = {1: 'Covelo-Paz+25', 2: 'MAGNIF (Fu+25)'}


def logL_OIII_obs(run, z, logsfr, rr, row=None):
    """OBSERVED log10 L_[OIII]5008, single line (no doublet factor).

    Built from the OBSERVED Halpha luminosity, which already carries A_Ha:

        log L_OIII = log L_Ha,obs - log10(R0) + log10(R3) - 0.4 A_Ha (r - 1)

    with R0 the dust-free Balmer decrement (Case B plus the fitted beta1
    z-trend), R3 = [OIII]5007/Hbeta from the direct calibration of notebook 05,
    and r = (lambda_OIII/lambda_Ha)^(-n_att) the attenuation ratio.

    The LAST term applies ONLY the EXTRA reddening [OIII] suffers beyond
    Halpha, because the Halpha attenuation is already inside logLHa. It
    therefore vanishes exactly when A_Ha = 0, which is the property that makes
    the dust-free limit a clean prediction rather than a cancellation of two
    large numbers. Writing 0.4 A_OIII instead would double-count A_Ha.

    R3 is evaluated with z clipped to the calibration range: extrapolating the
    ratio fit beyond the redshifts it was fitted over would silently invent a
    trend.
    """
    # ONE implementation, in src/forecast.py: the same closure the forecast
    # evaluates, asked for the UNFROZEN dust because the appendix exists to show
    # that extrapolation. It applies the R3 SFR clip and the decrement freeze and
    # passes aq INTO r3_direct rather than bolting the quadratic on afterwards.
    th = th_of(run, z, row)
    return (FC.make_logL_of(th, rr, freeze_z=None)('OIII', logsfr, z)
            + FC.LOG_LSUN_ERG)


def sigma_OIII(run, z, logsfr, rr, row=None):
    """Scatter in log L_[OIII] at fixed halo mass, in dex.

    Three terms: the SFR stochasticity propagated through the effective slope
    p_eff = p_Ha + a1 (exactly, since R3 is a power law in SFR), the intrinsic
    scatter of the R3 calibration, and the dust scatter.

    The dust term uses the TRUNCATED scatter. A = max(0, X) is a Gaussian
    truncated at zero, so its dispersion is sd_A_trunc(x, sigma_A): sigma_A well
    above the switch-on, 0.584 sigma_A at it, tending to zero below. It is NOT a
    half-normal, which would give 0.603 sigma_A independent of x.
    """
    # ONE implementation of the effective slope and the scatter, in
    # src/forecast.py. freeze_z=None because the figures show the model as
    # fitted; the forecast freezes the dust redshift trend.
    th = th_of(run, z, row)
    return FC.sigma_line_dex(th, 'OIII', rr, logsfr=logsfr, z=z, freeze_z=None)


def phi_oiii(run, z1, z2, Lc, dL, rr, row=None):
    """Predicted OBSERVED [OIII]5008 luminosity function, dV/dz-weighted over
    the redshift window exactly as the HaLF likelihood does.

    Never fitted: R3 comes from notebook 05, the attenuation ratio from n_att,
    and the abundance from the backbone, so this tests three independent pieces
    at once.
    """
    zk, wv = gl_nodes(z1, z2, cosmo().h(), cosmo().Omega_m())
    m = 0.
    for z, wz in zip(zk, wv):
        a = astro_at_z(run, z, row)
        t = tab(z)
        ls = mz.logSFR_from_tables_z21(t, a)
        mu = logL_OIII_obs(run, z, ls, rr, row)
        sg = sigma_OIII(run, z, ls, rr, row)
        g = 0.5 * (erf((mu - (Lc - dL / 2)) / (sg * np.sqrt(2)))
                   - erf((mu - (Lc + dL / 2)) / (sg * np.sqrt(2))))
        m += wz * simpson(t['H'] * g / dL, x=t['Mh'])
    return m


def _has_module(run, module):
    """Is this likelihood module in the run's configuration at all?

    The data switches cannot answer this: Flags.__post_init__ normalises
    lens_uvlf / jwst_uvlf / hst_uvlf to True for a sector that has no UV data,
    so a Halpha-only run looks as though it fitted the UV LF. The experiments
    list is the only honest test. A run with no recorded flags falls back to
    "everything".
    """
    if not run.flags:
        return True
    return module in C.experiments(C.Flags(**run.flags))


def _fitted(run, module, dset):
    """Was this dataset in that run's likelihood? Dotted curves mark predictions."""
    if not _has_module(run, module):
        return False
    f = run.flags
    if module == 'UVLF_JWST_ST_Z21':
        return dset == 1 or f.get('lens_uvlf', True)
    if module == 'HaLF_JWST_Z21':
        return dset == 1 or f.get('lens_half', True)
    return True


def fig_uvlf(runs, out=None, n_draw=60, which='all', ncol=None, band=True,
             width=None, fs=None, xlim=None, ylim=None, chi2='best',
             band_pct=(16., 84.)):
    """Model against the UV LF data, one panel per redshift.

    SIZED FOR THE PAGE, NOT FOR THE SCREEN. The figure is built at the width it
    will be printed at -- `width` inches, 3.4 being a PRD single column -- so a
    7 pt label is 7 pt on paper.
    Everything that carries a size derives from `fs`.

    HST and Donnan SHARE a panel where their redshifts coincide (z = 9, 10).
    They are independent measurements of the same quantity in the same volume
    element, so separating them invites the reader to compare each against the
    model rather than against EACH OTHER -- and their disagreement at z = 10 is
    the point. Marker shape AND fill distinguish the source: a filled dark
    circle for the JWST-era blank field (Donnan+24), an open grey square for
    HST, a filled diamond for the lensed sets (shape alone is not enough at
    this size).

    SOLID = the dataset was in that run's likelihood, DASHED = it was not, so
    the curve is a prediction. ONLY the lensed sets can be unfitted, so in the
    'unlensed' panel set every curve is solid and the distinction never
    appears. The HST panels pass dataset id 2 as a sentinel telling phi_uvlf
    to evaluate at z_eff instead of averaging over a window; that sentinel and
    the provenance read by _fitted are separate variables, so it is never taken
    for "Bouwens+22, lensed, not in this likelihood".

    which  'all'       every panel: 9 blank-field + 3 lensed
           'unlensed'  blank field only -> 5 HST + 4 Donnan = a 3x3 grid
           'lensed'    the lensed sets  -> Bouwens x2 + GLIMPSE = a 1x3 row
    band   shade the posterior band, with its edges drawn as hairlines: the
           fit is tight enough that a filled band alone is invisible at column
           width.
    band_pct  which percentiles. (16, 84) is the posterior on Phi; (2.5, 97.5)
           is the same object at 95 per cent and roughly twice as visible,
           which on a 7-decade axis is the difference between 2 and 4 pixels.
           NOT a place to add cosmic variance to make the band match the data
           errors: CV is already inside the published errors, so that would
           double-count it. A band narrower than the error bars is the expected
           appearance of a 7-parameter curve averaged over 79 points.
    chi2   annotate each panel with chi2 over the points IN THAT PANEL,
           divided by their number. 'best' evaluates at the best-fit sample,
           matching tab_chi2(at='best') so the figure and the table agree;
           'median' uses the posterior medians, which is the curve drawn but
           NOT what the table reports; None turns it off. Only rows that
           entered the likelihood are counted, so the HST points shown at
           z = 9, 10 -- above HST_ZLE8_CUT, hence outside the module the run
           actually used -- are excluded, and a panel with no fitted rows is
           left unannotated. N is the point count, not a degree-of-freedom
           count: the parameters are global, so this is not a reduced chi2 and
           the label does not call it one.
    xlim   default: the span of the plotted points, padded 0.4 mag.
    ylim   default: the decades spanned by the plotted points, plus half a
           decade each way so the end tick labels clear the panel boundary.
           The axes stay SHARED -- the empty upper decades in the high-z panels
           are the luminosity function falling, which is the result, not wasted
           space.
    """
    assert which in ('all', 'unlensed', 'lensed'), which
    width, fs = width or PAPER['col_w'], fs or PAPER['fs']
    # dustz per RUN: it changes the DATA, so a run fitted with it on must not be
    # compared against points prepared with it off.
    _dz = _dustz_of(runs)
    jw, hst = uvlf_data('jwst', _dz), uvlf_data('hst', _dz)
    z_hst = np.unique(hst[:, 0])
    z_don = np.unique(jw[jw[:, 7] == 1][:, 0])
    shared = [z for z in z_hst if np.any(np.isclose(z_don, z, atol=0.3))]
    # HST alone below the JWST block, then one panel per Donnan bin (carrying
    # the HST rows at the same z), then the lensed sets
    blank = [('HST', z) for z in z_hst if z not in shared] + \
            [('BOTH', z) for z in z_don]
    lensed = sorted({(int(r[7]), r[0]) for r in jw if int(r[7]) != 1},
                    key=lambda t: (t[0], t[1]))
    panels = {'all': blank + lensed, 'unlensed': blank, 'lensed': lensed}[which]
    ncol = ncol or {'all': 4, 'unlensed': 3, 'lensed': 3}[which]
    nrow = int(np.ceil(len(panels) / ncol))

    # marker per source: SHAPE and FILL together, because at a 1 inch panel two
    # near-black markers of different shape are one smudge
    MK = {'JWST':   dict(marker='o', ms=2.6, mfc='0.15', mec='0.15', mew=0.),
          'HST':     dict(marker='s', ms=2.6, mfc='white', mec='0.45', mew=0.7),
          'lensed':  dict(marker='D', ms=2.4, mfc='0.35', mec='0.35', mew=0.)}

    # Margins reserved in INCHES, then converted, because subplots_adjust takes
    # fractions: a fraction tuned on the 3x3 grid leaves the 1x3 row with a
    # third of the space and drops the legend on top of the x labels.
    _PANEL = width * 0.99 / ncol          # panel height, in
    _BOT, _LEG = 0.44, 0.20               # axes bottom, legend anchor, in
    _H = _PANEL * nrow + _BOT
    fig, axes = plt.subplots(nrow, ncol, sharex=True, sharey=True,
                             figsize=(width, _H))
    axes = np.atleast_1d(axes).ravel()

    seenX, seenY = [], []
    for ax, pan in zip(axes, panels):
        # (X, Y, E, dM per row, zrow for THIS layer, marker key). Each layer
        # needs its own zrow and widths: in a shared panel the Donnan rows are
        # dV/dz-averaged over their window while the HST rows are evaluated at
        # z_eff, so one call cannot serve both, and the HST widths vary row to
        # row where Donnan's do not.
        layers = []
        # pred_dset: the dataset whose PROVENANCE decides solid vs dashed, or
        # None where the question does not arise. Kept apart from zrow[3],
        # which is the evaluation sentinel phi_uvlf reads.
        pred_dset = None
        if pan[0] == 'HST':
            z = pan[1]
            m = hst[:, 0] == z
            zrow = (z, z, z, 2)
            layers.append((hst[m, 1], hst[m, 3], np.vstack([hst[m, 4], hst[m, 4]]),
                           hst[m, 2], zrow, 'HST'))
            title, dM = f'$z={z:g}$', np.median(hst[m, 2])
        elif pan[0] == 'BOTH':
            z = pan[1]
            m = (jw[:, 7] == 1) & (jw[:, 0] == z)
            zrow, dM = (z, jw[m, 1][0], jw[m, 2][0], 1), jw[m, 4][0]
            layers.append((jw[m, 3], jw[m, 5], np.vstack([jw[m, 8], jw[m, 6]]),
                           jw[m, 4], zrow, 'JWST'))
            mh = np.isclose(hst[:, 0], z, atol=0.3)
            if mh.any():
                layers.append((hst[mh, 1], hst[mh, 3],
                               np.vstack([hst[mh, 4], hst[mh, 4]]), hst[mh, 2],
                               (z, z, z, 2), 'HST'))
            title = f'$z={z:g}$'
        else:
            dset, ze = pan
            m = (jw[:, 7] == dset) & (jw[:, 0] == ze)
            zrow, dM = (ze, jw[m, 1][0], jw[m, 2][0], dset), jw[m, 4][0]
            layers.append((jw[m, 3], jw[m, 5], np.vstack([jw[m, 8], jw[m, 6]]),
                           jw[m, 4], zrow, 'lensed'))
            title = f'{DSET_UV[dset]}\n$z={ze:g}$'
            pred_dset = dset
        allX = np.concatenate([L[0] for L in layers])
        Mg = np.linspace(allX.min() - .5, allX.max() + .5, 40)
        for r in runs:
            pred = (pred_dset is not None
                    and not _fitted(r, 'UVLF_JWST_ST_Z21', pred_dset))
            idx = r.sample(n_draw)
            cur = np.array([phi_uvlf(r, zrow, Mg, dM, r.chain[i]) for i in idx])
            lo, hi = np.percentile(cur, list(band_pct), axis=0)
            if band:
                ax.fill_between(Mg, lo, hi, color=r.color, alpha=0.30, lw=0)
            ax.plot(Mg, np.median(cur, axis=0), color=r.color, lw=PAPER['lw'],
                    ls='--' if pred else '-')
        # E is (2, N): [sigma_minus, sigma_plus]; symmetric for HST
        for X, Y, E, _dMa, _zr, key in layers:
            ax.errorbar(X, Y, yerr=E, ls='None', zorder=5, color=MK[key]['mec'],
                        elinewidth=PAPER['err_w'], capsize=0., **MK[key])
            seenX.append(X)
            # a bar whose lower end is <= 0 has no lower end on a log axis, so
            # it must not enter the minimum -- clipping it to a small number
            # instead put that number in, and the axis ran to 1e-31
            _lo = Y - E[0]
            seenY.append(np.concatenate([Y, Y + E[1], _lo[_lo > 0]]))
        ax.set_yscale('log')
        ax.yaxis.set_minor_locator(plt.NullLocator())   # a full log comb in a
        _ticks(ax, fs)                                   # 1 inch panel smears
        ax.text(0.05, 0.93, title, transform=ax.transAxes, fontsize=fs - 0.5,
                va='top', ha='left')

        # ---- chi2 over the FITTED points in this panel ---------------------
        # Evaluated through phi_uvlf, the same call the curve uses, so the
        # number cannot drift from the model drawn. Grouped by bin width
        # because phi_uvlf takes a scalar dM and the HST widths vary row to row.
        #
        # ONLY ROWS THAT ENTERED THE LIKELIHOOD COUNT. With the JWST block in,
        # the HST module is UVLF_HST_zle8_ST_Z21, which cuts at HST_ZLE8_CUT --
        # so the HST points drawn in the z = 9 and z = 10 panels are shown for
        # comparison but were never fitted, and counting them would make this
        # the chi2 of something the fit never saw. A panel with no fitted rows
        # gets no annotation, which is how the lensed panels read under the
        # baseline.
        def _fitted_layer(r, key, zl):
            if key == 'JWST':
                return _fitted(r, 'UVLF_JWST_ST_Z21', 1)
            if key == 'lensed':
                return _fitted(r, 'UVLF_JWST_ST_Z21', pred_dset)
            if _has_module(r, 'UVLF_HST_zle8_ST_Z21'):
                return zl <= C.HST_ZLE8_CUT
            return _has_module(r, 'UVLF_HST_ST_Z21')

        if chi2:
            _y0 = 0.93 - 0.115 * (title.count('\n') + 1)
            for _i, r in enumerate(runs):
                _row = r.best() if chi2 == 'best' else None
                c2, npt, used = 0., 0, []
                for X, Y, E, dMa, zr, _k in layers:
                    if not _fitted_layer(r, _k, zr[0]):
                        continue
                    used.append(_k)
                    for dm in np.unique(dMa):
                        sel = dMa == dm
                        mod = phi_uvlf(r, zr, X[sel], float(dm), _row)
                        # E[1] = sigma_plus, E[0] = sigma_minus (equal for HST)
                        c2 += float(np.sum(mz.barlow_chi2(mod, Y[sel], E[1][sel],
                                                          E[0][sel])))
                        npt += int(sel.sum())
                if not npt:
                    continue
                # The subscript names the datasets that ACTUALLY entered this
                # number, taken from `used` rather than from the loop variable:
                # after the loop that variable holds the LAST layer's key, which
                # in a shared panel is HST -- the one dataset the sum does not
                # contain. In the shared panels (z = 9, 10, both above
                # HST_ZLE8_CUT) only the JWST rows are fitted, so the label
                # comes out JWST on its own without being forced to.
                _SUB = {'JWST': r'\rm JWST', 'HST': r'\rm HST',
                        'lensed': r'\rm lens'}
                _sub = '+'.join(_SUB[k] for k in ('JWST', 'HST', 'lensed')
                                if k in used)
                ax.text(0.05, _y0 - 0.115 * _i,
                        rf'$\chi^2_{{{_sub}}}/N={c2/npt:.1f}$', transform=ax.transAxes,
                        fontsize=fs - 1.0, va='top', ha='left', color=r.color)

    # ---- limits from the DATA, not from a round number a decade away --------
    X = np.concatenate(seenX)
    Y = np.concatenate(seenY)
    Y = Y[Y > 0]
    xlim = xlim or (X.max() + 0.4, X.min() - 0.4)
    # HALF A DECADE of pad, not a tenth: with hspace = 0 a tick label sitting
    # on the axis limit lands on the label of the panel below it.
    ylim = ylim or (10**(np.floor(np.log10(Y.min())) - 0.5),
                    10**(np.ceil(np.log10(Y.max())) + 0.5))
    axes[0].set(xlim=xlim, ylim=ylim)
    # every 3 mag and every 2 decades: at a 1 inch panel more labels collide
    axes[0].xaxis.set_major_locator(plt.MultipleLocator(3))
    axes[0].yaxis.set_major_locator(plt.LogLocator(base=10., numticks=99,
                                                   subs=(1.,)))
    _dec = np.arange(np.ceil(np.log10(ylim[0])), np.floor(np.log10(ylim[1])) + 1)
    axes[0].set_yticks(10.**_dec[::2])

    for ax in axes[len(panels):]:
        ax.axis('off')
    for k in range(len(panels)):
        ax = axes[k]
        if k % ncol == 0:
            ax.set_ylabel(r'$\Phi_{\rm UV}$ [Mpc$^{-3}$ mag$^{-1}$]', fontsize=fs,
                          labelpad=1.5)
        if k + ncol >= len(panels):
            ax.set_xlabel(r'$M_{\rm UV}$', fontsize=fs, labelpad=1.)
            ax.tick_params(labelbottom=True)

    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=r.color, ls=r.ls, lw=1.3) for r in runs]
    lab = [r.label for r in runs]
    # 'fitted / predicted' is meaningful ONLY where an unfitted dataset is on
    # the page, which is to say only when a lensed panel is shown.
    _kinds = {p[0] if isinstance(p[0], str) else 'LENS' for p in panels}
    if 'LENS' in _kinds:
        h += [Line2D([], [], color='0.3', lw=1.3, ls='-'),
              Line2D([], [], color='0.3', lw=1.3, ls='--')]
        lab += ['fitted', 'predicted']
    for key, name in (('JWST', 'JWST'), ('HST', 'HST'), ('lensed', 'lensed')):
        if (key == 'JWST' and 'BOTH' not in _kinds) \
           or (key == 'HST' and not ({'HST', 'BOTH'} & _kinds)) \
           or (key == 'lensed' and 'LENS' not in _kinds):
            continue
        h.append(Line2D([], [], ls='None', color=MK[key]['mec'], **MK[key]))
        lab.append(name)

    # Margins set explicitly so the legend sits a known distance below the
    # grid. bbox_inches='tight' only crops; it cannot close a gap that the
    # layout opened, which is what left a band of white here before.
    fig.subplots_adjust(left=0.155, right=0.995, top=0.995, bottom=_BOT / _H,
                        wspace=0., hspace=0.)
    fig.legend(h, lab, loc='upper center', frameon=False, fontsize=fs,
               ncol=min(len(lab), 4), bbox_to_anchor=(0.575, _LEG / _H),
               handlelength=1.6, handletextpad=0.5, columnspacing=1.2,
               borderaxespad=0.)
    if out:
        fig.savefig(out, dpi=PAPER['dpi'], bbox_inches='tight', pad_inches=0.015)
    return fig


def fig_half(runs, out=None, n_draw=60, ncol=2, band=True, width=None, fs=None,
             xlim=None, ylim=None, chi2='best', band_pct=(16., 84.),
             merge=((4.45, 4.50),), mean_stop=True):
    """Model against the Halpha luminosity function, one panel per redshift.

    Styled to match fig_uvlf: built at the width it will be printed at, all
    sizes derived from `fs`, limits taken from the data, margins reserved in
    inches so the legend sits a known distance below the grid.

    Marker follows the UV LF convention so the two figures read as one system:
    a filled dark circle for the blank field (Covelo-Paz+25), a filled diamond
    for the lensed set (MAGNIF). Solid = fitted, dashed = predicted.

    merge  z_eff values to draw in ONE panel, as a tuple of tuples. The default
           merges the Covelo-Paz z = 4.45 bin with MAGNIF's z = 4.50, giving
           four panels on a 2x2 grid.

           BE AWARE that this is a display choice with no objective criterion
           behind it. The other pair, Covelo-Paz z = 6.15 ([5.70, 6.60]) and
           MAGNIF z = 6.30 ([6.00, 6.62]), overlaps just as heavily -- the
           MAGNIF window is almost entirely inside the Covelo-Paz one in BOTH
           cases -- so any rule that merges the first pair merges the second
           too. Merging both would give three panels; merging neither gives
           five. Pass merge=() or merge=((4.45, 4.50), (6.15, 6.30)) to choose
           differently.
    mean_stop  mark where the MEAN L(SFR) relation stops. Bins beyond it are
           reached only by upward scatter, so they constrain sigma rather than
           the relation. One line per run, at the panel's representative z.
    chi2   as in fig_uvlf: over the points in the panel that entered the
           likelihood, divided by their number. N is 3 to 9 here, so
           sigma(chi2/N) runs 0.5 to 0.8 -- read these as very noisy.
    """
    width, fs = width or PAPER['col_w'], fs or PAPER['fs']
    ha = half_data()
    # (z1, z2, dset, z_eff) per bin, then grouped into panels
    bins = sorted({(r[1], r[2], int(r[7]), r[0]) for r in ha},
                  key=lambda t: (t[3], t[2]))
    _m = {z for g in merge for z in g}
    groups = []
    for g in merge:
        sel = [b for b in bins if any(np.isclose(b[3], z) for z in g)]
        if sel:
            groups.append(sel)
    groups += [[b] for b in bins if not any(np.isclose(b[3], z) for z in _m)]
    groups.sort(key=lambda G: np.mean([b[3] for b in G]))

    # SHAPE AND FILL, as in fig_uvlf: two dark filled markers of different
    # shape are one smudge at this size, so the lensed set is drawn open.
    MK = {1: dict(marker='o', ms=3.2, mfc='0.15', mec='0.15', mew=0.),
          2: dict(marker='D', ms=3.2, mfc='white', mec='0.15', mew=0.8)}
    SUB = {1: r'\rm CP', 2: r'\rm MAG'}          # short, for the chi2 subscript

    nrow = int(np.ceil(len(groups) / ncol))
    _PANEL = width * 0.99 / ncol
    _BOT, _LEG = 0.44, 0.20
    _H = _PANEL * nrow + _BOT
    fig, axes = plt.subplots(nrow, ncol, sharex=True, sharey=True,
                             figsize=(width, _H))
    axes = np.atleast_1d(axes).ravel()

    seenX, seenY = [], []
    for ax, G in zip(axes, groups):
        rows = {b: ha[(ha[:, 1] == b[0]) & (ha[:, 2] == b[1])
                      & (ha[:, 7] == b[2])] for b in G}
        allX = np.concatenate([d[:, 3] for d in rows.values()])
        Lg = np.linspace(allX.min() - .25, allX.max() + .25, 26)
        ze_p = float(np.mean([b[3] for b in G]))

        # ---- ONE curve for the panel ---------------------------------------
        # phi_half returns Phi AVERAGED over a bin of width dL, so the curve
        # depends on dL as well as on the redshift window -- and more strongly:
        # across this panel, changing the window alone moves it by up to 39 per
        # cent, changing dL alone by up to 205. The bin widths are not even
        # constant within a dataset (MAGNIF at z = 4.5 has dlogL = 1.0, 0.5,
        # 0.5, 0.5), so no single curve is the right comparison for every
        # point. The curve is drawn at the NARROWEST dL in the panel, which is
        # the least smoothed and therefore closest to Phi(L) itself, using that
        # bin's window; points measured in wider bins are compared against a
        # more smoothed model in the chi2 below, which does use each row's own
        # width. Say which in the caption.
        _b_ref = min(G, key=lambda b: rows[b][:, 4].min())
        z1r, z2r = _b_ref[0], _b_ref[1]
        dLr = float(rows[_b_ref][:, 4].min())
        for r in runs:
            pred = all(not _fitted(r, 'HaLF_JWST_Z21', b[2]) for b in G)
            idx = r.sample(n_draw)
            cur = np.array([[phi_half(r, z1r, z2r, Lc, dLr, r.chain[i])
                             for Lc in Lg] for i in idx])
            lo, hi = np.percentile(cur, list(band_pct), axis=0)
            if band:
                ax.fill_between(Lg, lo, hi, color=r.color, alpha=0.30, lw=0)
            ax.plot(Lg, np.median(cur, axis=0), color=r.color, lw=PAPER['lw'],
                    ls='--' if pred else '-')

        for b in G:
            d = rows[b]
            X, Y, E = d[:, 3], d[:, 5], np.vstack([d[:, 8], d[:, 6]])   # [sigma-, sigma+]
            ax.errorbar(X, Y, yerr=E, ls='None', zorder=5,
                        color=MK[b[2]]['mec'], elinewidth=PAPER['err_w'], capsize=0.,
                        **MK[b[2]])
            seenX.append(X)
            _lo = Y - E[0]
            seenY.append(np.concatenate([Y, Y + E[1], _lo[_lo > 0]]))

        if mean_stop:
            # where the MEAN relation stops: bins beyond it are reachable only
            # by upscattering, a property of sigma rather than of L(SFR)
            for r in runs:
                lp, a = line_pars(r), astro_at_z(r, ze_p)
                ls = mz.logSFR_from_tables_z21(tab(ze_p), a)
                mu = mz.logLHa_logSFR(ze_p, ls, lp['A1'], lp['q'], lp['r'],
                                      lp['dkappa'], lp['p_Ha'])
                ax.axvline(float(np.max(mu)), color=r.color, ls=':', lw=0.8,
                           alpha=0.8)

        title = '$z=' + '$, $z='.join(f'{b[3]:g}' for b in G) + '$'
        ax.set_yscale('log')
        ax.yaxis.set_minor_locator(plt.NullLocator())
        _ticks(ax, fs)
        ax.text(0.05, 0.93, title, transform=ax.transAxes, fontsize=fs - 0.5,
                va='top', ha='left')

        if chi2:
            for _i, r in enumerate(runs):
                _row = r.best() if chi2 == 'best' else None
                c2, npt, used = 0., 0, []
                for z1, z2, dset, ze in G:
                    if not _fitted(r, 'HaLF_JWST_Z21', dset):
                        continue
                    used.append(dset)
                    d = rows[(z1, z2, dset, ze)]
                    # PER ROW: bin widths differ within a dataset (MAGNIF at
                    # z = 4.5 runs 1.0, 0.5, 0.5, 0.5).
                    for Lc, dLi, Yi, Sp, Sm in zip(d[:, 3], d[:, 4], d[:, 5], d[:, 6], d[:, 8]):
                        mod = phi_half(r, z1, z2, Lc, float(dLi), _row)
                        c2 += mz.barlow_chi2(float(mod), Yi, Sp, Sm)
                        npt += 1
                if not npt:
                    continue
                _sub = '+'.join(SUB[d] for d in sorted(set(used)))
                # TOP RIGHT, opposite the panel label. The luminosity function
                # falls, so the upper right of every panel is empty while the
                # upper left holds the brightest point -- at z = 4.5 the MAGNIF
                # point sits directly under the label.
                ax.text(0.95, 0.93 - 0.10 * _i,
                        rf'$\chi^2_{{{_sub}}}/N={c2 / npt:.1f}$',
                        transform=ax.transAxes, fontsize=fs - 1.0, va='top',
                        ha='right', color=r.color)

    X = np.concatenate(seenX)
    Y = np.concatenate(seenY)
    Y = Y[Y > 0]
    # Padded from the DATA in dex, not snapped out to the next decade: the
    # points span 2.4 decades and snapping gave a 5-decade axis.
    axes[0].set(xlim=xlim or (X.min() - 0.15, X.max() + 0.15),
                # ASYMMETRIC: more headroom at the top, because the panel
                # label and the chi2 sit in the upper left and the brightest
                # points reach it -- at z = 4.5 the MAGNIF point and its bar
                # ran straight through the annotation.
                ylim=ylim or (10**(np.log10(Y.min()) - 0.30),
                              10**(np.log10(Y.max()) + 0.75)))
    axes[0].xaxis.set_major_locator(plt.MultipleLocator(1))
    _yl = np.log10(axes[0].get_ylim())
    # every decade while the range is short enough to label, else every second;
    # a tick within 0.12 dex of a limit is dropped, or its label lands on the
    # label of the panel across the shared boundary
    _dec = np.arange(np.ceil(_yl[0]), np.floor(_yl[1]) + 1)
    _dec = _dec[(_dec > _yl[0] + 0.12) & (_dec < _yl[1] - 0.12)]
    axes[0].set_yticks(10.**(_dec if _yl[1] - _yl[0] <= 5.2 else _dec[::2]))

    for ax in axes[len(groups):]:
        ax.axis('off')
    for k in range(len(groups)):
        if k % ncol == 0:
            axes[k].set_ylabel(r'$\Phi_{\rm H\alpha}$ [Mpc$^{-3}$ dex$^{-1}$]', fontsize=fs,
                               labelpad=1.5)
        if k + ncol >= len(groups):
            axes[k].set_xlabel(r'$\log_{10}(L_{{\rm H}\alpha}/{\rm erg\,s^{-1}})$',
                               fontsize=fs, labelpad=1.)
            axes[k].tick_params(labelbottom=True)

    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=r.color, ls=r.ls, lw=1.3) for r in runs]
    lab = [r.label for r in runs]
    for d in sorted({b[2] for G in groups for b in G}):
        h.append(Line2D([], [], ls='None', color=MK[d]['mec'], **MK[d]))
        lab.append(DSET_HA[d].split(' (')[0])
    if mean_stop:
        h.append(Line2D([], [], color='0.3', ls=':', lw=0.9))
        lab.append('mean relation ends')

    fig.subplots_adjust(left=0.155, right=0.995, top=0.995, bottom=_BOT / _H,
                        wspace=0., hspace=0.)
    fig.legend(h, lab, loc='upper center', frameon=False, fontsize=fs,
               ncol=min(len(lab), 2), bbox_to_anchor=(0.575, _LEG / _H),
               handlelength=1.6, handletextpad=0.5, columnspacing=1.2,
               borderaxespad=0.)
    if out:
        fig.savefig(out, dpi=PAPER['dpi'], bbox_inches='tight', pad_inches=0.015)
    return fig


def fig_decrement(runs, out=None, n_draw=200, ncol=1, band=True, width=None,
                  fs=None, height=3.8, xlim=None, ylim=None, chi2='best',
                  band_pct=(16., 84.), scatter=True, zbins=None,
                  data_file='decrement_sandles_tsujita.txt'):
    """Balmer decrement vs SFR, one panel per redshift bin.

    Styled to match fig_uvlf and fig_half: built at the width it is printed at,
    sizes derived from `fs`, limits taken from the data, margins in inches.
    ncol=1 stacks the three bins for a single column; ncol=3, width=7.0,
    height=1.8 puts them side by side for a full-width figure.

    height  TOTAL figure height, in, legend included. The default 3.8 is the
            saved height of fig_uvlf at width = 3.4.

    Marker = sample, as in the LF figures: a filled dark circle for Sandles+24,
    an open diamond for Tsujita+25. They are kept apart because their errors
    are not the same object -- a flat 20 per cent for the digitised Sandles rows,
    the published value for Tsujita -- and because an offset between the two
    samples is the failure mode this figure has to be able to show.

    LOG y-AXIS. The likelihood is Gaussian in log10 D, so on a log axis the
    error bars are the ones the fit used (symmetric) and the model is straight
    above the dust switch-on and flat below it. One Tsujita row has D = 7.0
    with sigma = 0.39 dex; on a linear axis it alone set the top of every panel.

    Two bands, answering different questions:
      dark   where the MEAN relation is: its spread over posterior draws.
             Shrinks as data are added.
      light  (scatter=True) where individual GALAXIES are: the posterior
             PREDICTIVE band. Each draw's mean is scattered by that draw's own
             per-galaxy scatter, sigma_int^2 + sigma_sfr^2, and band_pct is
             taken over the pooled realisations. It contains the dark band by
             construction and does not shrink with more data.
    Residuals of individual points are to be read against the light band plus
    their own bars (sigma_meas), which is exactly the variance the chi2 uses.
    The light band is NOT the scatter at the median parameters added around
    the median curve: that version is narrower than the dark band wherever the
    parameter uncertainty exceeds the scatter (log SFR > 2 here) and hides.

    One curve per panel, at the MEDIAN redshift of the galaxies in the bin, so
    the r_dust and beta1 trends are read directly off the figure.

    chi2   'best' -> chi2/N at the best fit, over the galaxies in the panel that
           entered the likelihood, with the same variance the likelihood uses
           (sigma_meas^2 + sigma_int^2 + sigma_sfr^2). The Tsujita rows count
           only for runs with dec_tsujita on. None -> no annotation.
    """
    width, fs = width or PAPER['col_w'], fs or PAPER['fs']
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullLocator, FormatStrFormatter

    dec = np.loadtxt(f'{C.DATA_DIR}/{data_file}')
    z_d, ls_d, D_d = dec[:, 0], dec[:, 1] + C.CHABRIER_TO_SALPETER, dec[:, 4]
    # column 6 > 0 marks a Tsujita row and carries its published sigma(log10 D)
    is_tsu = dec[:, 6] > 0.
    sig_d = np.where(is_tsu, dec[:, 6], C.DEC_FRAC_ERR / np.log(10.))

    zbins = zbins or [(3.9, 4.5), (4.5, 5.5), (5.5, 7.1)]
    xlim = xlim or (ls_d.min() - 0.15, ls_d.max() + 0.15)
    sg = np.linspace(xlim[0], xlim[1], 60)
    rng = np.random.default_rng(7)           # predictive realisations
    n_real = 20                               # per posterior draw

    MK = {False: dict(marker='o', ms=3.2, mfc='0.15', mec='0.15', mew=0.),
          True: dict(marker='D', ms=3.0, mfc='white', mec='0.15', mew=0.8)}
    LAB = {False: 'Sandles+24', True: 'Tsujita+25'}

    nrow = int(np.ceil(len(zbins) / ncol))
    _L, _R = 0.13, 0.995                     # axes edges, fractions of width
    # legend INSIDE the figure, so the saved height is `height`: two legend
    # rows need ~0.28 in below the anchor
    _BOT, _LEG = 0.62, 0.31                  # axes bottom, legend anchor, in
    _TOP = 0.03
    _H = height
    fig, axes = plt.subplots(nrow, ncol, sharex=True, sharey=True,
                             figsize=(width, _H), squeeze=False)
    axes = axes.ravel()

    for ax, (z1, z2) in zip(axes, zbins):
        m = (z_d >= z1) & (z_d < z2)
        zc = float(np.median(z_d[m]))

        # ---- model, one curve per run -------------------------------------
        for r in runs:
            if not r.has('n_att'):
                continue
            cur, pred = [], []
            for i in r.sample(n_draw):
                p = line_pars(r, r.chain[i])
                mu = mz.logD_model(zc, sg, p['A1'], p['q'], p['r'],
                                   p['beta1'], p['n_att'])
                cur.append(10**mu)
                # this draw's per-galaxy scatter, as in the likelihood minus
                # sigma_meas (the data bars carry that)
                x_dust = (p['A1'] + p['q'] * (sg - C.LOGSFR_PIV_DUST)
                          + p['r'] * (zc - C.Z_PIV))
                s_tot = np.hypot(
                    mz.sigma_logD_int(x_dust, p['sigma_A'], p['n_att']),
                    mz.sigma_logD_sfr(x_dust, p['q'], p['n_att'], p['sigma_A'], C.SIGMA_LOGSFR_DEC))
                pred.append(10**(mu + s_tot
                                 * rng.standard_normal((n_real, len(sg)))))
            cur = np.array(cur)
            med = np.median(cur, axis=0)
            if scatter:
                plo, phi = np.percentile(np.concatenate(pred),
                                         list(band_pct), axis=0)
                ax.fill_between(sg, plo, phi, color=r.color, alpha=0.12, lw=0,
                                zorder=1)
            if band:
                lo, hi = np.percentile(cur, list(band_pct), axis=0)
                ax.fill_between(sg, lo, hi, color=r.color, alpha=0.30, lw=0,
                                zorder=2)
                ax.plot(sg, lo, color=r.color, lw=0.35, alpha=0.9, zorder=2)
                ax.plot(sg, hi, color=r.color, lw=0.35, alpha=0.9, zorder=2)
            ax.plot(sg, med, color=r.color, lw=PAPER['lw'], ls=r.ls, zorder=4)

        # ---- data: bars are sigma_meas, asymmetric in D, symmetric in log D -
        for tsu in (False, True):
            s = m & (is_tsu == tsu)
            ax.errorbar(ls_d[s], D_d[s],
                        yerr=[D_d[s] * (1. - 10**-sig_d[s]),
                              D_d[s] * (10**sig_d[s] - 1.)],
                        ls='None', color='0.15', elinewidth=PAPER['err_w'], capsize=0.,
                        zorder=5, **MK[tsu])

        ax.axhline(mz.CASE_B_DECREMENT, color='0.35', ls='--', lw=0.7, zorder=0)
        ax.set_yscale('log')
        _ticks(ax, fs)
        ax.text(0.04, 0.92, rf'${z1:g}\leq z<{z2:g}$', transform=ax.transAxes,
                fontsize=fs - 0.5, va='top', ha='left')

        if chi2:
            for _i, r in enumerate(runs):
                if not r.has('n_att'):
                    continue
                lp = line_pars(r, r.best())
                s = m & (~is_tsu | bool(r.flags.get('dec_tsujita', True)))
                mod = mz.logD_model(z_d[s], ls_d[s], lp['A1'], lp['q'],
                                    lp['r'], lp['beta1'], lp['n_att'])
                x = (lp['A1'] + lp['q'] * (ls_d[s] - C.LOGSFR_PIV_DUST)
                     + lp['r'] * (z_d[s] - C.Z_PIV))
                var = (sig_d[s]**2
                       + mz.sigma_logD_int(x, lp['sigma_A'], lp['n_att'])**2
                        + mz.sigma_logD_sfr(x, lp['q'], lp['n_att'], lp['sigma_A'],C.SIGMA_LOGSFR_DEC)**2)
                c2 = float(np.sum((np.log10(D_d[s]) - mod)**2 / var))
                # BOTTOM right: the top right holds the D = 7 Tsujita point
                # of the middle panel, and on a log axis nothing reaches
                # D < 2 at high SFR in any panel
                ax.text(0.96, 0.05 + 0.12 * _i,
                        rf'$\chi^2/N={c2 / s.sum():.1f}$',
                        transform=ax.transAxes, fontsize=fs - 1.0,
                        va='bottom', ha='right', color=r.color)

    # ---- limits from the DATA, padded in dex -------------------------------
    _lo = np.log10(D_d.min()) - 0.05
    _hi = np.log10(D_d.max()) + 0.06        # headroom for the panel label
    axes[0].set(xlim=xlim, ylim=ylim or (10**_lo, 10**_hi))
    axes[0].xaxis.set_major_locator(plt.MultipleLocator(1))
    _yl = axes[0].get_ylim()
    axes[0].set_yticks([t for t in (1.5, 2, 3, 4, 5, 6) if _yl[0] < t < _yl[1]])
    axes[0].yaxis.set_major_formatter(FormatStrFormatter('%g'))
    axes[0].yaxis.set_minor_locator(NullLocator())

    for ax in axes[len(zbins):]:
        ax.axis('off')
    # one y label, on the middle row, rather than three identical ones
    axes[(nrow // 2) * ncol].set_ylabel(r'H$\alpha$/H$\beta$', fontsize=fs,
                                        labelpad=1.5)
    for k in range(len(zbins)):
        if k + ncol >= len(zbins):
            axes[k].set_xlabel(r'$\log_{10}({\rm SFR}/M_\odot\,{\rm yr}^{-1})$',
                               fontsize=fs, labelpad=1.)
            axes[k].tick_params(labelbottom=True)

    # the dark band sits UNDER the line in the legend too, so the legend says
    # which band is the mean relation and which the galaxies
    h, lab = [], []
    for r in runs:
        if r.has('n_att'):
            h.append((Patch(color=r.color, alpha=0.30, lw=0) if band else
                      Patch(alpha=0.),
                      Line2D([], [], color=r.color, ls=r.ls, lw=1.3)))
            lab.append(r.label)
    if scatter and h:
        h.append(Patch(color=runs[0].color, alpha=0.12, lw=0))
        lab.append('+ galaxy scatter')
    for tsu in (False, True):
        h.append(Line2D([], [], ls='None', color='0.15', **MK[tsu]))
        lab.append(LAB[tsu])
    h.append(Line2D([], [], color='0.35', ls='--', lw=0.8))
    lab.append('Case B')

    fig.subplots_adjust(left=_L, right=_R, top=1. - _TOP / _H,
                        bottom=_BOT / _H, wspace=0., hspace=0.)
    fig.legend(h, lab, loc='upper center', frameon=False, fontsize=fs,
               ncol=3, bbox_to_anchor=(0.5 * (_L + _R), _LEG / _H),
               handlelength=1.6, handletextpad=0.5, columnspacing=1.0,
               borderaxespad=0.)
    if out:
        fig.savefig(out, dpi=PAPER['dpi'], bbox_inches='tight', pad_inches=0.015)
    return fig



def fig_xi_ion(runs, zs=(5., 7., 9.), out=None, n_draw=120, xi_obs=(25.4, 25.8),
               mh_lim=(1e9, 1e13)):
    """xi_ion (1 - f_esc) at fixed HALO MASS.

    Both luminosities are pinned by their own luminosity function at that Mh, so
    the SFR cancels and with it kappa_UV, the Halpha conversion and the IMF.
    Evaluating at fixed SFR would reintroduce kappa_UV and give a number that
    depends on a calibration choice rather than on the data.

    The measured quantity is the PRODUCT. The right-hand axis shows the f_esc
    implied IF xi_ion = 10^25.5, so the degeneracy is visible rather than
    resolved by fiat.

    mh_lim bounds the halo masses drawn. The model is defined on
    model.MH_DEFAULT = 1e7 to 1e14, but log10 xi = const + (p_Ha - 1) log10 SFR
    and f_duty drives the SFR to nothing at the bottom of that grid, so the
    unrestricted panel is 5-8 dex tall and the interesting decade occupies a
    tenth of it. Passing mh_lim=None restores the full range.
    """
    Q_PER_L = 1. / C.ERG_PER_HA
    fig, ax = plt.subplots(figsize=(6.8, 4.6), constrained_layout=True)

    def _logxi(z, ls, lp, dust=True):
        """log10[xi_ion (1 - f_esc)] on a log-SFR grid.

        The two A_Ha evaluations use the SAME freeze (none), so the dust
        cancels: logLHa_logSFR subtracts 0.4 A and this adds it back. dust=False
        evaluates the same expression with the attenuation switched off, which
        must give the identical answer -- asserted by the caller.
        """
        A1, q, r = (lp['A1'], lp['q'], lp['r']) if dust else (0., 0., 0.)
        A = mz.A_Ha(z, ls, A1, q, r)
        logLHa_int = mz.logLHa_logSFR(z, ls, A1, q, r,
                                      lp['dkappa'], lp['p_Ha']) + 0.4 * A
        return np.log10(10**logLHa_int * Q_PER_L / (10**ls / C.KAPPA_UV))

    for r in runs:
        for z, lw in zip(zs, (2.0, 1.4, 1.0)):
            t = tab(z)
            keep = (np.ones_like(t['Mh'], dtype=bool) if mh_lim is None
                    else (t['Mh'] >= mh_lim[0]) & (t['Mh'] <= mh_lim[1]))
            assert keep.sum() > 10, f'mh_lim leaves {keep.sum()} halo bins'
            mh = t['Mh'][keep]
            cur = []
            for i in r.sample(n_draw):
                a = astro_at_z(r, z, r.chain[i])
                lp = line_pars(r, r.chain[i])
                ls = mz.logSFR_from_tables_z21(t, a)[keep]
                cur.append(_logxi(z, ls, lp))
            cur = np.array(cur)
            assert np.isfinite(cur).all(), (
                f'{r.tag} z={z}: non-finite xi_ion inside mh_lim; the halo grid '
                'reaches masses where f_duty has driven the SFR to zero')
            # the dust MUST cancel -- proved, not assumed
            _lp0 = line_pars(r)
            _a0 = astro_at_z(r, z)
            _ls0 = mz.logSFR_from_tables_z21(t, _a0)[keep]
            assert np.allclose(_logxi(z, _ls0, _lp0, dust=True),
                               _logxi(z, _ls0, _lp0, dust=False),
                               rtol=0, atol=1e-12), (
                'the dust no longer cancels in xi_ion: logLHa_logSFR and the '
                'A_Ha added back here are using different freeze redshifts')
            ax.fill_between(mh, np.percentile(cur, 16, axis=0),
                            np.percentile(cur, 84, axis=0), color=r.color,
                            alpha=0.18, lw=0)
            ax.plot(mh, np.median(cur, axis=0), color=r.color, lw=lw,
                    label=f'{r.label} $z={z:g}$')

    ax.axhspan(*xi_obs, color='0.85', zorder=0)
    # axes-x, data-y: no dependence on xlim, which at this point is still the
    # default (0, 1) because xscale='log' has not been set yet.
    ax.text(0.02, np.mean(xi_obs), r'measured $\xi_{\rm ion}$', fontsize=8,
            va='center', ha='left', color='0.3',
            transform=ax.get_yaxis_transform())
    ax.set(xscale='log', xlabel=r'$M_h\ [M_\odot]$',
           ylabel=r'$\log_{10}[\xi_{\rm ion}(1-f_{\rm esc})]$  [Hz erg$^{-1}$]')

    ax2 = ax.twinx()
    lo, hi = ax.get_ylim()
    ax2.set_ylim(lo, hi)
    # AT MOST ~8 ticks, and only where f_esc is distinguishable from 1: below
    # xi_ref - 1 the label is 1.00 to two decimals for every value, so a fixed
    # 0.2 dex step over a tall axis produced dozens of identical labels.
    xi_ref = 25.5
    # capped ABOVE at xi_ref too: f_esc = 1 - 10^(v - xi_ref) goes negative
    # there, which is not a small f_esc but a statement that xi_ion must exceed
    # xi_ref. Labelling it "-0.26" invites the reader to take it as a value.
    t_lo, t_hi = max(lo, xi_ref - 1.0), min(hi, xi_ref)
    step = max(0.2, np.round((t_hi - t_lo) / 8., 1)) if t_hi > t_lo else 0.2
    ticks = np.arange(np.ceil(t_lo / step) * step, t_hi, step)
    ax2.set_yticks(ticks)
    ax2.set_yticklabels([f'{1 - 10**(v - xi_ref):.2f}' for v in ticks],
                        fontsize=8)
    ax2.set_ylabel(rf'implied $f_{{\rm esc}}$ IF $\xi_{{\rm ion}}=10^{{{xi_ref:g}}}$',
                   fontsize=9)
    if hi > xi_ref:
        # the curve reaches above xi_ref somewhere in the panel: no escape
        # fraction reproduces it and xi_ion itself has to be larger. Said, not
        # left as a blank stretch of unlabelled axis.
        ax2.axhline(xi_ref, color='0.6', lw=0.8, ls=':')
        ax2.text(1.0, xi_ref, r' $f_{\rm esc}=0$ ', fontsize=7, color='0.4',
                 va='bottom', ha='right', transform=ax2.get_yaxis_transform())
    ax.legend(fontsize=7.5, frameon=False, loc='lower right')
    if out:
        fig.savefig(out, dpi=300, bbox_inches='tight')
    return fig

# ==========================================================================
# 7. Tables
# ==========================================================================
# ==========================================================================
# 8. Appendix figures: coverage, priors, goodness of fit, degeneracies
# ==========================================================================
def sfr_of_MUV(MUV):
    """Intrinsic M_UV -> log10 SFR, the model's own inverse.

    The forward relation is mz.muUV_z21; there is no inverse in model.py, so
    it is written here -- but the zero point comes from config, not from a
    local copy of 51.63.
    """
    return (C.MAG_ZP - np.asarray(MUV)) / 2.5 + np.log10(C.KAPPA_UV)


def sfr_of_logL(run, logL, z=5.0, row=None):
    """OBSERVED log L_Ha -> log10 SFR, inverting the attenuated relation.

        logL = KAPPA_HA_LOG + dkappa + s_p + p_Ha (s - s_p) - 0.4 A_Ha(s, z)

    A_Ha depends on s, so the inversion is iterated. It converges in a few
    steps because dA/ds is bounded by q.
    """
    lp = line_pars(run, row)
    s = C.LOGSFR_PIV_HA + (logL - C.KAPPA_HA_LOG - lp['dkappa']
                           - C.LOGSFR_PIV_HA) / lp['p_Ha']
    for _ in range(60):
        A = mz.A_Ha(z, s, lp['A1'], lp['q'], lp['r'])
        s = C.LOGSFR_PIV_HA + (logL - C.KAPPA_HA_LOG - lp['dkappa']
                               - C.LOGSFR_PIV_HA + 0.4 * A) / lp['p_Ha']
    return s


def Mh_of_sfr(run, sfr, z=5.0, row=None):
    """log10 SFR -> log10 M_h, on the MONOTONE branch only.

    SFR(M_h) ~ M_h^(1+beta*) above M_c, so it is monotonic only for
    beta* > -1 and otherwise turns over near M_c. Requests above the peak have NO
    solution and return NaN rather than clipping to the peak mass, which would
    make unrelated datasets appear to share an upper bound.
    """
    a = astro_at_z(run, z, row)
    t = tab(z)
    s = mz.logSFR_from_tables_z21(t, a)
    i = int(np.argmax(s))
    sm, Mm = s[:i + 1], t['Mh'][:i + 1]
    out = np.interp(np.atleast_1d(sfr), sm, Mm, left=Mm[0], right=np.nan)
    out = np.where(np.atleast_1d(sfr) > sm[-1], np.nan, out)
    return np.log10(out)


def fig_halo_coverage(run, z=5.0, out=None, extra=None):
    """Which halo masses each dataset probes.

    This figure IS the matched-coverage argument: the lensed UV sets reach a
    decade lower in halo mass than any Halpha data, while MAGNIF's lower edge
    meets the blank-field UV LF. Keeping MAGNIF while dropping the lensed UV
    sets is therefore not "trusting lensing selectively" -- it is keeping the
    lensed data that overlap the other sector and dropping those that extend
    the backbone into a regime no line observation can check.
    """
    row = run.best()
    # dustz per RUN: it changes the DATA, so a run fitted with it on must not be
    # compared against points prepared with it off.
    _dz = _dustz_of(run)
    jw, hst = uvlf_data('jwst', _dz), uvlf_data('hst', _dz)
    ha = half_data()
    sets = []
    for lab, M in (('HST (blank field)', hst[:, 1]),
                   ('Donnan+24 (blank)', jw[jw[:, 7] == 1][:, 3]),
                   ('Bouwens+22 HFF (lensed)', jw[jw[:, 7] == 2][:, 3]),
                   ('GLIMPSE (lensed)', jw[jw[:, 7] == 3][:, 3])):
        s1, s2 = sfr_of_MUV(M.max()), sfr_of_MUV(M.min())
        sets.append((lab, 'UV', 'lensed' in lab, s1, s2))
    for lab, L in (('Covelo-Paz+25 (blank)', ha[ha[:, 7] == 1][:, 3]),
                   ('MAGNIF (lensed)', ha[ha[:, 7] == 2][:, 3])):
        s1 = sfr_of_logL(run, L.min(), z, row)
        s2 = sfr_of_logL(run, L.max(), z, row)
        sets.append((lab, 'Ha', 'lensed' in lab, s1, s2))
    # PER-GALAXY samples, passed in as (label, sector, log10 SFR array). These
    # are individual objects rather than binned counts, so the bar shows the
    # 16-84 range of the sample and the mapping is through the MEAN SFR(Mh)
    # relation -- the same approximation as every other bar here, but worth
    # remembering that real galaxies scatter about it.
    for lab, sec, sfr in (extra or []):
        v = np.asarray(sfr)
        v = v[np.isfinite(v)]
        if len(v) < 3:
            continue
        s1, s2 = np.percentile(v, [16, 84])
        sets.append((lab, 'gal', False, float(s1), float(s2)))

    # height scales with the number of bars, so they stay TOUCHING (height = 1
    # in data units) while each is physically thin. Fixing the figure height
    # instead makes every bar fatter as datasets are added.
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(sets) + 1.5),
                           constrained_layout=True)
    for k, (lab, sec, lens, s1, s2) in enumerate(sets):
        m1 = float(Mh_of_sfr(run, s1, z, row)[0])
        m2 = float(Mh_of_sfr(run, s2, z, row)[0])
        col = {'UV': SECTOR_COLOR['uvlf'], 'Ha': SECTOR_COLOR['halpha'],
               'gal': SECTOR_COLOR['galaxy']}[sec]
        hatch = '///' if lens else None
        if np.isnan(m2):                       # beyond the SFR turnover
            m2 = float(np.nanmax(Mh_of_sfr(run, np.linspace(s1, s2, 200),
                                           z, row)))
            ax.annotate('', xy=(m2 + 0.18, k), xytext=(m2, k),
                        arrowprops=dict(arrowstyle='->', color=col, lw=1.2))
        # height = 1 so the bars ABUT: this figure is about ranges and their
        # overlap, and white gaps between rows read as gaps in coverage
        ax.barh(k, m2 - m1, left=m1, height=1.0, color=col, alpha=0.35,
                hatch=hatch, edgecolor=col, linewidth=0.8)
        ax.text(m1 - 0.06, k, lab, ha='right', va='center', fontsize=8)
    # invert y so the first dataset is at the TOP, and pin the limits so
    # the full-height bars are not clipped
    ax.set(yticks=[], xlabel=r'$\log_{10} M_h\ [M_\odot]$ at $z=%g$' % z,
           xlim=(8.6, 12.6), ylim=(len(sets) - 0.5, -0.5))
    # caption ABOVE the axes: the bar labels sit inside, on the left, and a
    # dataset reaching far enough left will collide with anything placed there
    ax.set_title('blue = UV LF,   red = H' + r'$\alpha$' + ' LF,   '
                 'gold = per-galaxy sample (16-84 range)\n'
                 'hatched = lensed,   arrow = beyond the SFR turnover, '
                 'no solution', fontsize=8, linespacing=1.5)
    if out:
        fig.savefig(out, dpi=300, bbox_inches='tight')
    print(f'{"dataset":26s} {"logSFR":>16s} {"log10 Mh":>18s}')
    for lab, sec, lens, s1, s2 in sets:
        m1 = float(Mh_of_sfr(run, s1, z, row)[0])
        m2 = float(Mh_of_sfr(run, s2, z, row)[0])
        r2 = 'no solution' if np.isnan(m2) else f'{m2:.2f}'
        print(f'{lab:26s} {f"{s1:+.2f} to {s2:+.2f}":>16s} '
              f'{f"{m1:.2f} - {r2}":>18s}')
    return fig


def fig_covariance(run, params=None, out=None, ratios=False, width=None, fs=None,
                   digits=2, lead0=False):
    """Correlation matrix of one run, blocks labelled by the likelihoods their
    parameters enter. Built at single-column width, sizes from `fs`.

    The point is which BLOCKS talk to each other. The eye finds block structure
    in a matrix and cannot find it in a table of numbers.

    BLOCKS ARE DERIVED, NOT WRITTEN. For this run's own flags,
    config.experiments() and config.use_nuisance() give the parameter list each
    likelihood module is handed. Parameters read by the same set of modules form
    one block, outlined on the diagonal and labelled above the matrix with that
    set: for the joint baseline "UV + Halpha LF" (the backbone), "Halpha LF"
    (calibration and scatter), "Halpha LF + D" (the dust law) and "D" (beta1),
    D being the Balmer decrement. A run without the decrement loses the D blocks.
    The optional A1 prior (off in every Paper I run) would be imposed inside the
    Halpha LF module, so it would count under "Halpha LF".

    Every off-diagonal cell carries its value to `digits` decimals, in a font
    sized to the cell, without the leading zero unless lead0=True (".51",
    "-.72"). The diagonal is 1 by definition and is greyed out.

    ratios    append the [OIII]/[OII] calibration (notebook 05). It is fitted
              SEPARATELY, so its cross-correlation with the MCMC parameters is
              zero BY CONSTRUCTION -- drawn hatched and left without numbers.
              Columns are selected BY NAME from the draws-file header (the file
              order is a0 a1 a2 aq b0 b1 b2).
    """
    width, fs = width or PAPER['col_w'], fs or PAPER['fs']
    from matplotlib.patches import Rectangle
    from matplotlib.textpath import TextPath

    f = C.Flags(**run.flags)
    OBS = {'UVLF': 'UV', 'HaLF': 'Ha', 'BalmerDec': 'D'}
    reads = {}                                   # observable -> set of params
    for mod in C.experiments(f):
        reads.setdefault(OBS[mod.split('_')[0]], set()).update(
            C.use_nuisance(f, mod))

    pp = params or [n for n in run.cols
                    if any(n in s for s in reads.values())]
    # group by the set of likelihoods read, keeping chain order inside a group
    pat = {q: frozenset(o for o in reads if q in reads[o]) for q in pp}
    groups = list(dict.fromkeys(pat[q] for q in pp))
    pp = [q for g in groups for q in pp if pat[q] == g]

    X = np.column_stack([run.col(q) for q in pp])
    Xc = X - np.average(X, axis=0, weights=run.w)
    cov = (Xc * run.w[:, None]).T @ Xc / run.w.sum()
    sd = np.sqrt(np.diag(cov))
    cor = cov / np.outer(sd, sd)
    labels = [LATEX[q] for q in pp]
    blocks = [pat[q] for q in pp]                # one entry per row

    k = len(pp)
    if ratios:
        RAT = ['a0', 'a1', 'a2', 'aq', 'b0', 'b1', 'b2']
        rr, hdr = C.read_draws(f'{C.CHAIN_DIR}/R3R2/r3r2_posterior_draws.txt',
                               pivot_sfr=C.LOGSFR_PIV_RATIO, pivot_z=C.Z_PIV)
        rr = np.asarray(rr)[:, [hdr.index(q) for q in RAT]]
        big = np.zeros((k + len(RAT),) * 2)
        big[:k, :k] = cor
        big[k:, k:] = np.corrcoef(rr, rowvar=False)
        cor = big
        labels += [_R.PAR_TEX[q] for q in RAT]
        blocks += [frozenset({'ratios'})] * len(RAT)
    n = len(labels)

    def block_label(g):
        lf = [t for o, t in (('UV', 'UV'), ('Ha', r'H$\alpha$')) if o in g]
        parts = ([' + '.join(lf) + ' LF'] if lf else []) \
            + (['$D$'] if 'D' in g else []) \
            + (['line ratios'] if 'ratios' in g else [])
        return ' + '.join(parts)

    # ---- layout in inches ---------------------------------------------------
    _L, _T, _B = 0.62, 0.20, 0.64       # y labels, block labels, x labels
    _R = 0.50                           # gap + colour bar + its ticks and label
    _M = width - _L - _R                # matrix side
    _c = _M / n                         # cell, in
    _H = _T + _M + _B
    fig = plt.figure(figsize=(width, _H))
    ax = fig.add_axes([_L / width, _B / _H, _M / width, _M / _H])
    cax = fig.add_axes([(_L + _M + 0.06) / width, _B / _H, 0.07 / width,
                        _M / _H])

    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('0.82')
    show = cor.copy()
    np.fill_diagonal(show, np.nan)
    im = ax.imshow(show, cmap=cmap, vmin=-1, vmax=1, interpolation='none')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=fs - 0.5)
    ax.set_yticklabels(labels, fontsize=fs - 0.5)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_linewidth(PAPER['spine_w'])

    # ---- a number in every cell ---------------------------------------------
    # the widest string, e.g. "-.88", MEASURED in the current font at 1 pt,
    # so the font is the largest that fills 78 per cent of a cell. The leading
    # zero is dropped (lead0=False): |r| <= 1, so it carries no information and
    # costs a quarter of the width.
    _z = '0' if lead0 else ''
    _w1 = TextPath((0, 0), '−' + _z + '.' + '8' * digits,
                   size=1).get_extents().width
    _fn = min(fs - 1.5, 0.78 * _c * 72. / _w1)
    print(f'fig_covariance: {n} parameters, cell {_c * 72.:.1f} pt, '
          f'numbers at {_fn:.1f} pt')
    for i in range(n):
        for j in range(n):
            if i == j or (ratios and (i < k) != (j < k)):
                continue
            v = np.round(cor[i, j], digits) + 0.     # no "-0.00"
            s = f'{v:.{digits}f}'
            s = s if lead0 else s.replace('0.', '.', 1)
            ax.text(j, i, s.replace('-', '−'),
                    ha='center', va='center', fontsize=_fn,
                    color='white' if abs(cor[i, j]) > 0.6 else 'black')
    if ratios:
        for xy, w, h in (((k - 0.5, -0.5), n - k, k), ((-0.5, k - 0.5), k, n - k)):
            ax.add_patch(Rectangle(xy, w, h, fill=False, hatch='////',
                                   ec='0.7', lw=0))

    # ---- blocks: outlined on the diagonal, named above the matrix -----------
    starts = [0] + [i for i in range(1, n) if blocks[i] != blocks[i - 1]] + [n]
    for a, b in zip(starts[:-1], starts[1:]):
        ax.add_patch(Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False,
                               ec='0.1', lw=0.9, zorder=4))
        # a bracket over the block's columns, and its label on top
        ax.plot([a - 0.4, b - 0.6], [-0.9, -0.9], color='0.1', lw=0.7,
                clip_on=False, solid_capstyle='butt')
        ax.text(0.5 * (a + b) - 0.5, -1.1, block_label(blocks[a]),
                ha='center', va='bottom', fontsize=fs - 1.0, clip_on=False)

    # the brackets sit outside the image; keep the plot from autoscaling to them
    ax.set(xlim=(-0.5, n - 0.5), ylim=(n - 0.5, -0.5))

    cb = fig.colorbar(im, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.tick_params(labelsize=fs - 1.0, length=PAPER['tick_len'], width=PAPER['tick_w'], pad=1)
    cb.outline.set_linewidth(PAPER['spine_w'])
    cb.set_label('correlation coefficient', fontsize=fs - 0.5, labelpad=2)
    if out:
        fig.savefig(out, dpi=PAPER['dpi'], bbox_inches='tight', pad_inches=0.015)
    return fig


def fig_prior_posterior(runs, params=None, out=None, ncol=4):
    """Marginal posteriors with the PRIOR range drawn behind each.

    Several parameters here are bounds rather than measurements, and a table of
    medians with 16/84 intervals cannot show the difference. Reading the panels:

      posterior FILLS the grey band  -> unconstrained. The data added nothing;
          what is plotted is the prior, and quoting a median would be quoting
          the prior's midpoint.
      posterior PILES against one edge -> a one-sided limit. Report the 95 per
          cent bound, not a central value with error bars.
      posterior PEAKS inside the band -> a measurement, and only then does
          median +- sigma mean what it appears to mean.

    In this analysis betastar fills its range, A1_dust and sigma_A pile against
    zero (a PHYSICAL boundary, not an arbitrary wall), and alphastar, log10_Mc
    and dsigma_MUV_dz peak well inside.
    """
    params = params or [n for n in runs[0].cols
                        if n not in ('mult', 'mloglkl', 'sigma8', 'Omega_m')]
    nrow = int(np.ceil(len(params) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.5 * nrow),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, n in zip(axes, params):
        box = None
        for r in runs:
            pr = C.varying(C.Flags(**r.flags)) if r.flags else {}
            if n in pr:
                box = pr[n][1:3]
                break
        if box:
            ax.axvspan(box[0], box[1], color='0.90', zorder=0)
            ax.axvline(box[0], color='0.6', lw=0.8)
            ax.axvline(box[1], color='0.6', lw=0.8)
        for r in runs:
            if n not in r.cols:
                continue
            x = r.col(n)
            h, e = np.histogram(x, bins=45, weights=r.w, density=True)
            # dash only where it carries information (see fig_triangle): in a
            # panel where every run already has its own colour it only makes
            # the curves harder to follow
            ax.step(0.5 * (e[1:] + e[:-1]), h, where='mid', color=r.color,
                    ls=r.ls if getattr(r, 'styled', False) else '-',
                    lw=1.6, label=r.label)
        # name inside the panel: a row of titles eats vertical space and
        # separates each label from the curve it describes
        ax.set(yticks=[])
        # top-right corner, in AXES coordinates. No margins call: that
        # rescales the y axis, which changes what the panel shows in order to
        # make room for a label.
        ax.text(0.96, 0.94, LATEX.get(n, n.replace('_', r'\_')),
                transform=ax.transAxes, ha='right', va='top', fontsize=12)
        if box:
            ax.set_xlim(box[0] - 0.05 * (box[1] - box[0]),
                        box[1] + 0.05 * (box[1] - box[0]))
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=r.color, ls=r.ls, lw=1.8) for r in runs]
    spare = list(axes[len(params):])
    for ax in spare:
        ax.axis('off')
    # Legend across the TOP, outside the grid. 'outside upper center' is handled
    # by constrained_layout, which RESERVES the space; bbox_to_anchor places it
    # outside the canvas, where savefig(bbox_inches='tight') crops it away on
    # some backends.
    fig.legend(handles, [r.label for r in runs], loc='outside upper center',
               frameon=False, ncol=min(len(runs), 4), fontsize=10)
    # The explanation goes BELOW, via supxlabel: constrained_layout reserves
    # space for it, and it cannot collide with the legend the way a suptitle
    # did. It is worth carrying on the figure rather than only in the caption,
    # because the grey band is meaningless without it.
    fig.supxlabel(
        'grey band = prior range.   posterior FILLING it: unconstrained, the '
        'posterior is the prior.   piled against ONE edge: a one-sided limit.   '
        'a peak INSIDE: a measurement.', fontsize=9)
    if out:
        fig.savefig(out, dpi=300, bbox_inches='tight')
    return fig


def fig_goodness(runs, out=None):
    """Goodness of fit across configurations, split into COMMON and
    OUT-OF-SAMPLE.

    A single total chi2 across configurations that use different data measures
    data VOLUME, not model quality. Here the FILLED symbol is chi2 on the subset
    present in every configuration shown, and the OPEN symbol is chi2 on
    everything a given run did not fit. Only the first is comparable along the x
    axis; the second says whether a run predicts what it never saw.

    HOW TO READ THE NUMBERS. Each point contributes ((model - data)/sigma)^2, so
    chi2 per point near 1 means the residuals are about 1 sigma -- the model
    fits within its error bars. The useful test is not the ratio but the
    DEVIATION: for n points and p free parameters, chi2 is expected to be
    n - p with a spread of sqrt(2(n-p)), so the printed table gives the
    significance

        (chi2 - (n - p)) / sqrt(2 (n - p))     in units of sigma.

    Out-of-sample rows use p = 0: nothing was fitted to them, so the expectation
    is n +- sqrt(2n) and any excess is a genuine prediction failure. A chi2 of
    46 on 25 held-out points is 3.0 sigma high; the same 46 on 79 fitted points
    with 16 parameters would be 1.4 sigma LOW, i.e. a comfortable fit. The
    number alone means nothing without n and p.

    Values well BELOW the expectation are not a triumph: they usually mean the
    quoted errors are conservative, which for these data they are -- the 20 and
    30 per cent floors are imposed precisely because the published errors omit
    known systematics.
    """
    # dustz per RUN: it changes the DATA, so a run fitted with it on must not be
    # compared against points prepared with it off.
    _dz = _dustz_of(runs)
    jw, hst = uvlf_data('jwst', _dz), uvlf_data('hst', _dz)
    ha = half_data()
    rows = []
    for r in runs:
        f = r.flags
        rows.append(dict(
            uvlf_hst=(f.get('hst_uvlf', True) and 'UVLF_HST' in
                      ' '.join(C.experiments(C.Flags(**f)))),
            lens_uv=f.get('lens_uvlf', True), lens_ha=f.get('lens_half', True),
            has_ha='HaLF_JWST_Z21' in C.experiments(C.Flags(**f))))
    common_uv = hst[hst[:, 0] < C.HST_ZLE8_CUT]
    common_don = jw[jw[:, 7] == 1]
    # the blank-field HaLF is in every configuration too, and A.1 is partly
    # about the Halpha data -- leaving it out of the common subset would make
    # this panel a UV-only comparison
    common_ha = ha[ha[:, 7] == 1]
    n_par = {r.tag: len([n for n in r.cols
                         if n not in ('mult', 'mloglkl', 'sigma8', 'Omega_m')])
             for r in runs}
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    print(f'{"run":34s} {"common":>8s} {"n":>4s} {"p":>3s} {"sigma":>7s}'
          f' | {"out":>8s} {"n":>4s} {"sigma":>7s}')

    def _sig(c, n, p):
        """(chi2 - expectation)/spread, the only scale-free way to read a chi2."""
        dof = max(n - p, 1)
        return (c - dof) / np.sqrt(2. * dof)
    for k, (r, meta) in enumerate(zip(runs, rows)):
        row = r.best()
        c_in = c_out = 0.
        n_in = n_out = 0
        for q in common_uv:
            m = float(np.atleast_1d(phi_uvlf(r, (q[0], q[0], q[0], 2), q[1],
                                             q[2], row))[0])
            c_in += ((m - q[3]) / q[4])**2
            n_in += 1
        for q in common_don:
            m = float(np.atleast_1d(phi_uvlf(r, (q[0], q[1], q[2], 1), q[3],
                                             q[4], row))[0])
            c_in += mz.barlow_chi2(m, q[5], q[6], q[8])
            n_in += 1
        if meta['has_ha']:
            for q in common_ha:
                m = phi_half(r, q[1], q[2], q[3], q[4], row)
                c_in += mz.barlow_chi2(m, q[5], q[6], q[8])
                n_in += 1
        for dset in (2, 3):
            if meta['lens_uv']:
                continue
            for q in jw[jw[:, 7] == dset]:
                m = float(np.atleast_1d(phi_uvlf(r, (q[0], q[1], q[2], dset),
                                                 q[3], q[4], row))[0])
                c_out += mz.barlow_chi2(m, q[5], q[6], q[8])
                n_out += 1
        if meta['has_ha'] and not meta['lens_ha']:
            for q in ha[ha[:, 7] == 2]:
                m = phi_half(r, q[1], q[2], q[3], q[4], row)
                c_out += mz.barlow_chi2(m, q[5], q[6], q[8])
                n_out += 1
        ax.plot(k, c_in / max(n_in, 1), 'o', ms=9, color=C_FIT, zorder=3)
        if n_out:
            ax.plot(k, c_out / n_out, 'o', ms=9, mfc='none', mec=C_PRED,
                    mew=1.8, zorder=3)
        p_in = n_par[r.tag]
        so = f'{_sig(c_out, n_out, 0):+7.1f}' if n_out else '     --'
        co = f'{c_out:8.1f}' if n_out else '       -'
        no = f'{n_out:4d}' if n_out else '   0'
        print(f'{r.label[:34]:34s} {c_in:8.1f} {n_in:4d} {p_in:3d} '
              f'{_sig(c_in, n_in, p_in):+7.1f} | {co} {no} {so}')
    print('\n  sigma = (chi2 - (n - p)) / sqrt(2(n - p)): how far the fit is from')
    print('  its own expectation. |sigma| < 2 is unremarkable. Out-of-sample rows')
    print('  use p = 0. A run with nothing held out prints "--", not a failure.')
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([r.label for r in runs], rotation=30, ha='right',
                       fontsize=8)
    ax.set_ylabel(r'$\chi^2$ per point')
    ax.axhline(1., color='0.6', ls=':', lw=1)
    ax.text(0.99, 1.0, ' 1 = residuals of 1$\\sigma$', transform=ax.get_yaxis_transform(),
            fontsize=7.5, va='bottom', ha='right', color='0.45')
    for k, (r, meta) in enumerate(zip(runs, rows)):
        if meta['lens_uv'] and meta['lens_ha']:
            ax.annotate('fits all\ndata', (k, ax.get_ylim()[0]), fontsize=7,
                        ha='center', va='bottom', color=C_PRED)
    ax.plot([], [], 'o', color=C_FIT, label='common subset (comparable)')
    ax.plot([], [], 'o', mfc='none', mec=C_PRED, label='out of sample')
    ax.legend(fontsize=8, frameon=False)
    if out:
        fig.savefig(out, dpi=300, bbox_inches='tight')
    return fig


def fig_sigma_A_natt(runs, out=None):
    """The sigma_A - n_att degeneracy, as CONTOURS.

    The Balmer decrement constrains the product
        sigma_logD_int = 0.4 (LAM^n_att - 1) sd(A)
    and not either parameter, so the posterior lies along a line of constant
    product. This figure exists to make that visible, and NOT to compare runs:
    the configurations differ by less than 0.01 in both parameters, so
    scattering them on top of each other produced one indistinguishable cloud.
    Only the FIRST run is drawn, as 68 and 95 per cent contours; the others are
    listed in the printed table instead.

    HOW TO READ IT. A contour elongated ALONG one dashed line means only the
    product is determined -- report sigma_A and n_att as a pair, never
    separately. A contour that closes ACROSS the dashed lines means they are
    separately measured. The horizontal lines mark the n_att corresponding to
    the Calzetti curve and to the greyest curve AURORA measure, so it is
    visible whether the posterior sits inside the range attenuation curves are
    known to take.
    """
    sel = [r for r in runs if r.has('sigma_A') and r.has('n_att')]
    assert sel, 'no run samples both sigma_A and n_att'
    r = sel[0]
    fig, ax = plt.subplots(figsize=(6.0, 4.8), constrained_layout=True)

    sg = np.linspace(0.02, 2.0, 200)
    # the grid spans the WHOLE n_att prior box, from config, not a hand-set
    # upper edge of 2.0 that truncated the prior this figure exists to show
    _n_lo, _n_hi = C.DEC_PARS['n_att'][1], C.DEC_PARS['n_att'][2]
    nn = np.linspace(_n_lo, _n_hi, 200)
    S, N = np.meshgrid(sg, nn)
    # the SIGMA_A-FLAT limit of mz.sigma_logD_int, which is what a contour in
    # the (sigma_A, n_att) plane can show: sd(A) -> sigma_A far above the
    # switch-on, so a large x recovers 0.4 (LAM^n - 1) sigma_A exactly.
    cs = ax.contour(S, N, mz.sigma_logD_int(1e3 * S, S, N),
                    levels=[0.02, 0.04, 0.06, 0.09, 0.15],
                    colors='0.6', linewidths=0.9, linestyles='--')
    ax.clabel(cs, fmt='%.2f', fontsize=7)

    x, y, w = r.col('sigma_A'), r.col('n_att'), r.w
    from scipy.stats import gaussian_kde
    k = gaussian_kde(np.vstack([x, y]), weights=w)
    X, Y = np.meshgrid(np.linspace(x.min(), x.max(), 80),
                       np.linspace(y.min(), y.max(), 80))
    Z = k(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    Zs = np.sort(Z.ravel())[::-1]
    c = np.cumsum(Zs) / Zs.sum()
    lv = [Zs[np.searchsorted(c, 0.95)], Zs[np.searchsorted(c, 0.68)]]
    ax.contourf(X, Y, Z, levels=lv + [Z.max()], colors=[r.color], alpha=0.35)
    ax.contour(X, Y, Z, levels=lv, colors=[r.color], linewidths=1.5)
    ax.plot([], [], color=r.color, lw=6, alpha=0.5, label=f'{r.label}, 68 and 95%')

    def _k(l, RV):
        u = 1. / l
        f = (2.659 * (-1.857 + 1.040 * u) if l >= 0.63 else
             2.659 * (-2.156 + 1.509 * u - 0.198 * u**2 + 0.011 * u**3))
        return f + RV
    for RV, lab in ((4.05, 'Calzetti'), (16.4, 'AURORA greyest')):
        n_eq = np.log(_k(C.LAM['Hb'] * 1e-4, RV) / _k(C.LAM['Ha'] * 1e-4, RV)) / np.log(C.LAM['Ha'] / C.LAM['Hb'])
        ax.axhline(n_eq, color=C_REF, ls=':', lw=1.3)
        ax.text(1.97, n_eq + 0.03, f'$R_V$ = {RV:g} ({lab})', fontsize=8,
                ha='right', color=C_REF)
    ax.set(xlabel=r'$\sigma_A$ [mag]', ylabel=r'$n_{\rm att}$',
           xlim=(0., 2.0), ylim=(_n_lo, _n_hi),
           title='dashed: constant intrinsic decrement scatter [dex]')
    ax.legend(fontsize=8.5, frameon=False, loc='upper right')
    if out:
        fig.savefig(out, dpi=300, bbox_inches='tight')
    return fig


def fig_A_Ha(runs, zs=(4.5, 5.3, 6.3), out=None, n_draw=200):
    """A_Ha(logSFR) for each configuration, with every published constraint
    marked at the star-formation rate it was measured at."""
    sg = np.linspace(-0.5, 2.2, 120)
    fig, axes = plt.subplots(1, len(zs), figsize=(4.2 * len(zs), 4.0),
                             sharey=True, constrained_layout=True)
    for ax, z in zip(np.atleast_1d(axes), zs):
        for r in runs:
            if not r.has('A1_dust'):
                continue
            idx = r.sample(n_draw)
            A1 = r.col('A1_dust')
            q = r.col('q_dust')
            rr = r.col('r_dust') if r.has('r_dust') else np.zeros(len(r.chain))
            cur = np.array([np.maximum(0., A1[i] + q[i] * (sg - C.LOGSFR_PIV_DUST)
                                       + rr[i] * (z - C.Z_PIV)) for i in idx])
            ax.fill_between(sg, np.percentile(cur, 16, axis=0),
                            np.percentile(cur, 84, axis=0), color=r.color,
                            alpha=0.22, lw=0)
            ax.plot(sg, np.median(cur, axis=0), color=r.color, lw=1.7,
                    label=r.label)
        # Covelo-Paz+25 at their median detected galaxy, on our SFR scale
        s_cp, a_cp = C.A_HA_PRIOR_LOGSFR, C.A_HA_PRIOR[0]
        ax.errorbar([s_cp], [a_cp], yerr=[C.A_HA_PRIOR[1]], fmt='s', ms=6, color='k',
                    label='Covelo-Paz+25 median' if z == zs[0] else None)
        ax.errorbar([-0.1], [0.05], yerr=[0.08], fmt='D', ms=6, color=C_REF,
                    label='Sandles+24' if z == zs[0] else None)
        ax.fill_between([1.3, 2.1], 0., 3., color=C_REF, alpha=0.12, lw=0)
        if z == zs[0]:
            ax.text(1.7, 2.6, 'Fu+25\nrange', fontsize=7, ha='center',
                    color=C_REF)
        # dA_UV/dlogSFR at z = 5 and log SFR = 1 (constant on the bright branch),
        # through the Covelo-Paz point
        k_uv = dAUV_dlogsfr(C.Z_PIV, C.LOGSFR_PIV_DUST, auv_mode(C.BASELINE_UVLF))[0]
        ax.plot(sg, k_uv * (sg - s_cp) + a_cp, 'k--', lw=1.,
                label=r'slope $= dA_{\rm UV}/d\log$SFR' if z == zs[0] else None)
        ax.set(xlabel=r'$\log_{10}$SFR $[M_\odot\,{\rm yr}^{-1}]$',
               title=f'$z={z:g}$', ylim=(-0.25, 3.0))
        # A_Ha cannot be negative, but Sandles' measurement is 0.05 +- 0.08,
        # so its lower error bar reaches below zero. Clipping the axis at 0
        # hid it; the floor is drawn instead.
        ax.axhline(0., color='0.7', lw=0.8, zorder=0)
    np.atleast_1d(axes)[0].set_ylabel(r'$A_{{\rm H}\alpha}$ [mag]')
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    if out:
        fig.savefig(out, dpi=300, bbox_inches='tight')
    return fig


def _sci(x):
    """x as $a.b\\times10^{n}$, for the LaTeX tables."""
    e = int(np.floor(np.log10(x)))
    return f'${x / 10**e:.1f}\\times10^{{{e}}}$'


def tab_runs(rows, tex=None):
    """The run table of Paper I: one row per entry of config.PAPER_RUNS.

    rows: (key, name, data, change, used), the text columns, written in LaTeX.
    The numbers are computed here from the chains, each with its ONE
    implementation:
      N_par     len(config.varying(flags)), the sampled parameters;
      max R-1   chains.mp_report, (W + B)/W - 1 with weighted chain moments
                after the -lnL burn-in cut: the values the text quotes;
      N_eff     the Kish effective sample size from the same report, an upper
                bound (it ignores the autocorrelation of accepted points);
      chi2/N    tab_chi2 at the best fit, summed over the FITTED points only
                (out-of-sample rows, such as those above a bright-end cut, are
                left out). It is NOT -2 lnL: the decrement likelihood keeps its
                log-determinant (see tab_chi2).
    mp_report and tab_chi2 print their full output for every run; that output
    is the log behind each number of the table.
    """
    recs = []
    for key, name, data, change, used in rows:
        f = C.PAPER_RUNS[key]
        tag = C.make_tag(f)
        res = C.resolve_tag(tag)
        print(f'\n{"=" * 30} {key}: {tag} {"=" * 30}')
        rep = mt.mp_report(f'{C.CHAIN_DIR}/{res}/*__*.txt', f'{C.ANALYSIS_DIR}/{res}.param')
        worst = max(rep['R1'], key=rep['R1'].get)
        chi = tab_chi2(load_runs([tag]))[tag]
        fit = [v for v in chi.values() if not v[1]]
        recs.append(dict(name=name, data=data, change=change, used=used,
                         npar=len(C.varying(f)), r1=rep['R1'][worst], worst=worst,
                         ess=float(sum(rep['ess'])),
                         chi2=sum(v[0] for v in fit), nfit=sum(v[2] for v in fit)))

    print(f'\n{"run":14s}{"N_par":>6s}{"max R-1":>9s}  {"(param)":16s}{"N_eff":>9s}{"chi2":>8s}{"N_fit":>6s}')
    for (key, *_), r in zip(rows, recs):
        print(f'{key:14s}{r["npar"]:6d}{r["r1"]:9.4f}  ({r["worst"]:14s}){r["ess"]:9.0f}'
              f'{r["chi2"]:8.1f}{r["nfit"]:6d}')
    if tex:
        with open(tex, 'w') as fh:
            fh.write('\\begin{tabular}{llllcccc}\n\\hline\n')
            fh.write('Run & Data & Change & Used in & $N_{\\rm par}$ & $\\max(R-1)$ & '
                     '$N_{\\rm eff}$ & $\\chi^2/N_{\\rm fit}$ \\\\\n\\hline\n')
            for r in recs:
                fh.write(f'{r["name"]} & {r["data"]} & {r["change"]} & {r["used"]} & '
                         f'{r["npar"]} & {r["r1"]:.4f} & {_sci(r["ess"])} & '
                         f'{r["chi2"]:.1f}/{r["nfit"]} \\\\\n')
            fh.write('\\hline\n\\end{tabular}\n')
        print(f'\n-> {tex}')
    return recs


def tab_posterior(runs, tex=None):
    """Median with 16/84, and a one-sided 95% limit where the posterior piles
    against a prior edge -- quoting median +- sigma there would imply a
    detection the data do not support."""
    names = []
    for r in runs:
        for n in r.cols:
            if n not in ('mult', 'mloglkl', 'sigma8', 'Omega_m') and n not in names:
                names.append(n)
    rows = []
    print(f'{"parameter":18s}' + ''.join(f'{r.label[:26]:>28s}' for r in runs))
    for n in names:
        line = f'{n:18s}'
        rec = {'parameter': n}
        for r in runs:
            if n not in r.cols:
                line += f'{"--":>28s}'; continue
            med, lo, hi = r.med(n), r.quant(n, 0.16), r.quant(n, 0.84)
            pr = C.varying(C.Flags(**{**r.flags})) if r.flags else None
            q = f'{med:+.3f} +{hi-med:.3f} -{med-lo:.3f}'
            if pr and n in pr:
                # config.EDGE_FRAC_QUOTE, not a bare 0.02 repeated here and in
                # notebook 03 while chains.mp_report used 0.05 under the same
                # name. See the comment on the two constants in config.py.
                span = pr[n][2] - pr[n][1]
                e = C.EDGE_FRAC_QUOTE
                x = r.col(n)
                if float(r.w[(x - pr[n][1]) < e * span].sum()) > e:
                    q = f'< {r.quant(n, 0.95):+.3f} (95%)'
                elif float(r.w[(pr[n][2] - x) < e * span].sum()) > e:
                    q = f'> {r.quant(n, 0.05):+.3f} (95%)'
            rec[r.tag] = q
            line += f'{q:>28s}'
        print(line)
        rows.append(rec)
    if tex:
        with open(tex, 'w') as fh:
            fh.write('\\begin{tabular}{l' + 'c' * len(runs) + '}\n\\hline\n')
            fh.write('Parameter & ' + ' & '.join(r.label for r in runs) + ' \\\\\n\\hline\n')
            for rec in rows:
                fh.write(LATEX.get(rec['parameter'], rec['parameter']).replace('\\', '\\')
                         + ' & ' + ' & '.join(str(rec.get(r.tag, '--')) for r in runs)
                         + ' \\\\\n')
            fh.write('\\hline\n\\end{tabular}\n')
        print(f'\n-> {tex}')
    return rows


def tab_chi2(runs, tex=None, at='best'):
    """Per-dataset chi2 at each run's best fit, evaluated with the SAME forward
    model the likelihood uses (window rule, undusting, AP, sigma_MUV(z)).

    A starred entry means the dataset was NOT in that run's likelihood, so the
    number is an out-of-sample prediction. A dash means the run cannot predict
    that dataset AT ALL: a UVLF-only fit has no dkappa, p_Ha, A1_dust or
    sigma_A, so there is no Halpha luminosity function to evaluate. The table
    reports the row as empty rather than raising: a missing prediction is a
    property of the configuration, not an error.

    The reverse is fine and IS evaluated: a Halpha-only run pins the whole
    backbone, so its UV LF is a genuine out-of-sample prediction and is starred.

    at='best' evaluates at the maximum-likelihood row, so the total is
    comparable with 2 x min(-lnL) from mp_report -- THE check that this forward
    model and the likelihood agree. at='median' evaluates at the marginal
    medians instead, which is what the figures show; on a curved ridge the two
    differ, and the difference is a property of the posterior rather than a
    disagreement between codes. Run both before quoting any chi2.
    """
    assert at in ('best', 'median'), at
    _dz = _dustz_of(runs)
    jw, hst, ha = uvlf_data('jwst', _dz), uvlf_data('hst', _dz), half_data()
    # the PUBLISHED log L of each HaLF row (half_data converts it for cosmology):
    # the module applies the run's bright-end cut, half_logl_max, on this column
    ha_logl_raw = np.loadtxt(f'{C.DATA_DIR}/HaLF.txt')[:, 3]
    assert len(ha_logl_raw) == len(ha), 'HaLF.txt and half_data() differ in rows'
    # the Halpha block needs the line sector; the UV block needs the backbone.
    # Both are asked of the RUN rather than of its flags, because a pinned
    # parameter is available to the model even though it was never sampled.
    HA_PARS = ('dkappa', 'p_Ha', 'f_Ha', 'sigma_A')
    # ... plus a dust law: A1 and q, or the law tied to A_UV
    _dust = lambda r: (r.has('A1_dust') and r.has('q_dust')) or bool(r.flags.get('aha_tie', ''))
    UV_PARS = ('alphastar', 'betastar', 'log10_epsstar', 'dlog10epsstardz',
               'log10_Mc', 'sigma_MUV')
    out, keys = {}, []

    def _key(k):
        if k not in keys:
            keys.append(k)
        return k

    for r in runs:
        # row = None routes every getter to the marginal medians; see th_of
        row = r.best() if at == 'best' else None
        rec = {}
        if all(r.has(p) for p in UV_PARS):
            for z in np.unique(hst[:, 0]):
                s = hst[:, 0] == z
                m = np.array([phi_uvlf(r, (z, z, z, 2), M, wd, row)[0]
                              for M, wd in zip(hst[s, 1], hst[s, 2])])
                # OUT-OF-SAMPLE has two ways of happening for the HST rows,
                # and the second is easy to miss: a run may carry no HST module
                # at all, OR it may carry the z<8.5 one, which never sees the
                # z = 9 and 10 bins. Those ten rows are then a prediction --
                # and for the baseline they are the single largest residual in
                # the whole comparison, so mislabelling them as fitted would
                # hide exactly the thing worth reporting.
                _hst_all = _has_module(r, 'UVLF_HST_ST_Z21')
                _hst_cut = _has_module(r, 'UVLF_HST_zle8_ST_Z21')
                pred_hst = not (_hst_all or (_hst_cut and z < C.HST_ZLE8_CUT))
                rec[_key(f'HST z={z:g}')] = (
                    float(np.sum(((m - hst[s, 3]) / hst[s, 4])**2)), pred_hst,
                    int(s.sum()))
            for dset, ze in sorted({(int(x[7]), x[0]) for x in jw}):
                s = (jw[:, 7] == dset) & (jw[:, 0] == ze)
                pred = not _fitted(r, 'UVLF_JWST_ST_Z21', dset)
                c2 = sum(mz.barlow_chi2(float(phi_uvlf(r, (ze, q[1], q[2], dset),
                                                       q[3], q[4], row)[0]),
                                        q[5], q[6], q[8]) for q in jw[s])
                rec[_key(f'{DSET_UV[dset]} z={ze:g}')] = (float(c2), pred,
                                                          int(s.sum()))
        if all(r.has(p) for p in HA_PARS) and _dust(r):
            # Rows above the run's bright-end cut were NOT in its likelihood: they
            # are predictions, reported on their own starred row. With the default
            # cut (= LOGL_MAX, the file's own) nothing is split and the labels
            # are unchanged. Inclusive cut on the published log L, as in the module.
            # .get: a manifest written before the flag existed means the run used
            # its default, LOGL_MAX (the rule in config.run_guard)
            cut = float(r.flags.get('half_logl_max', C.LOGL_MAX))
            for z1, z2, dset, ze in sorted({(x[1], x[2], int(x[7]), x[0])
                                            for x in ha}):
                s = (ha[:, 1] == z1) & (ha[:, 2] == z2) & (ha[:, 7] == dset)
                pred = not _fitted(r, 'HaLF_JWST_Z21', dset)
                for above in (False, True):
                    ss = s & ((ha_logl_raw > cut + 1e-9) == above)
                    if not ss.any():
                        continue
                    c2 = sum(mz.barlow_chi2(phi_half(r, z1, z2, q[3], q[4], row),
                                            q[5], q[6], q[8]) for q in ha[ss])
                    lab = f'{DSET_HA[dset]} z={ze:g}'
                    if cut < C.LOGL_MAX:
                        lab += f' (above {cut:g})' if above else f' (below {cut:g})'
                    rec[_key(lab)] = (float(c2), pred or above, int(ss.sum()))
        out[r.tag] = rec

    # chi2 ALONE MEANS NOTHING. Printed with n, and with the deviation in units
    # of its own spread: for n points and p free parameters chi2 is expected to
    # be n - p with a spread sqrt(2(n-p)), so the significance is
    #     (chi2 - (n - p)) / sqrt(2 (n - p)).
    # Out-of-sample rows use p = 0 -- nothing was fitted to them, so any excess
    # is a genuine prediction failure. p is charged to the FITTED rows only, and
    # shared across them: no single dataset owns the free parameters, so the
    # per-row significance below is an upper bound on how bad a fitted row is.
    n_fit = sum(v[2] for r in runs for k, v in out[r.tag].items() if not v[1])
    p_fit = {r.tag: len(C.varying(r.flags_obj) if hasattr(r, 'flags_obj')
                        else [k for k in r.cols
                              if k not in ('mult', 'mloglkl', 'sigma8', 'Omega_m')])
             for r in runs}

    def _sig(v, tag):
        chi2, pred, n = v
        # p shared over the fitted points in proportion to n
        p = 0. if pred else p_fit[tag] * n / max(n_fit, 1)
        dof = max(n - p, 1e-9)
        return chi2 / n, (chi2 - dof) / np.sqrt(2. * dof)

    # ---- the Balmer decrement --------------------------------------------
    # NOT derivable from -lnL: that likelihood carries the log-determinant term
    # -0.5 sum(log 2 pi var), because var depends on the sampled parameters. Its
    # -lnL is negative and is not chi2/2. The chi2 has to be built here.
    for r in runs:
        if not _dust(r):
            continue                       # no dust sector, no decrement
        tie = r.flags.get('aha_tie', '')
        row = r.best() if at == 'best' else None
        g = (lambda n: float(row[r.cols[n]]) if n in r.cols else float(r.pinned[n])) \
            if row is not None else (lambda n: r.med(n) if n in r.cols
                                     else float(r.pinned[n]))
        tsu = bool(r.flags['dec_tsujita'])
        # a manifest without tsu_nonpara used the parametric file, i.e. the
        # flag's default
        z, sfr, logD, sig = dec_data(tsu, bool(r.flags.get('tsu_nonpara', False)))
        sA, na = g('sigma_A'), g('n_att')
        b1 = g('beta1') if r.has('beta1') else 0.
        if tie:
            # the tied law: per-galaxy A_Ha and its local slope (BalmerDec module)
            x, qd = mz.tied_A_Ha(z, sfr, tie)
            logD_m = mz.logD_model_tied(z, sfr, tie, b1, na)
        else:
            A1, qd = g('A1_dust'), g('q_dust')
            rd = g('r_dust') if r.has('r_dust') else 0.
            # model.logD_model takes the pivots and the Case B value from config
            # itself -- 7 arguments, not the module's 10. A convention test pins the
            # two implementations together.
            logD_m = mz.logD_model(z, sfr, A1, qd, rd, b1, na)
            x = A1 + qd * (sfr - C.LOGSFR_PIV_DUST) + rd * (z - C.Z_PIV)
        var = (sig**2 + mz.sigma_logD_int(x, sA, na)**2
               +  mz.sigma_logD_sfr(x, qd, na, sA, C.SIGMA_LOGSFR_DEC)**2)
        c2 = float(np.sum((logD - logD_m)**2 / var))
        lab = _key('Balmer dec.' + (' +Tsujita' if tsu else ' (Sandles+24)'))
        out[r.tag][lab] = (c2, not _fitted(r, 'BalmerDec_JWST_Z21', None), len(z))
        keys = keys + [lab] if lab not in keys else keys

    wk = max(26, max(len(k) for k in keys) + 1)      # the split HaLF labels are longer
    print(f'{"dataset":{wk}s}{"n":>4s}' +
          ''.join(f'{r.label[:22]:>26s}' for r in runs))
    for k in keys:
        n_k = next((out[r.tag][k][2] for r in runs if k in out[r.tag]), 0)
        line = f'{k:{wk}s}{n_k:4d}'
        for r in runs:
            v = out[r.tag].get(k)
            if v is None:
                line += f'{"--":>26s}'
            else:
                pp, sg = _sig(v, r.tag)
                line += (f'{v[0]:12.1f}{"*" if v[1] else " "}'
                         f' /n={pp:5.1f} {sg:+5.1f}s')
        print(line)
    print("\n* = dataset NOT in that run's likelihood -> out-of-sample prediction"
          "\n-- = the run carries no model for that dataset (no line sector)"
          "\n/n = chi2 per point;  s = (chi2 - dof) / sqrt(2 dof), the deviation"
          " in units of its own spread"
          "\n     (out-of-sample rows carry p = 0; fitted rows share p in"
          " proportion to n, so their s is an upper bound)")
    for r in runs:
        fit = [(k, v) for k, v in out[r.tag].items() if not v[1]]
        c2 = sum(v[0] for _, v in fit)
        n = sum(v[2] for _, v in fit)
        pn = p_fit[r.tag]
        dof = max(n - pn, 1e-9)
        print(f'{r.label:26s} FITTED total chi2 = {c2:.1f} on n = {n}, '
              f'p = {pn} -> dof = {dof:.0f}, '
              f'{(c2 - dof) / np.sqrt(2 * dof):+.1f} sigma'
              + (f'   [at={at}; compare 2 x min(-lnL) from mp_report]'
                 if at == 'best' else f'   [at={at}; NOT comparable with '
                 '2 x min(-lnL), which is at the best fit]'))

    if tex:
        with open(tex, 'w') as fh:
            fh.write('\\begin{tabular}{l' + 'c' * len(runs) + '}\n\\hline\n')
            fh.write('Dataset & ' + ' & '.join(r.label for r in runs)
                     + ' \\\\\n\\hline\n')
            for k in keys:
                cells = []
                for r in runs:
                    v = out[r.tag].get(k)
                    cells.append('--' if v is None
                                 else (f'{v[0]:.1f}$^\\ast$' if v[1]
                                       else f'{v[0]:.1f}')
                                 + (f' ({v[2]})' if v is not None else ''))
                lab = re.sub(r'z=([0-9.]+)', r'$z=\1$',
                             k.replace('+', '$+$'))
                fh.write(lab + ' & ' + ' & '.join(cells) + ' \\\\\n')
            fh.write('\\hline\n\\end{tabular}\n')
        print(f'\n-> {tex}')
    return out


def tab_derived(runs, logsfr=(0.5, 1.5)):
    """The quantities the forecast consumes: effective slopes and the per-line
    scatter budget, at each run's MEDIAN.

    Evaluated at TWO star-formation rates, because both depend on whether the
    dust has switched on. Above the threshold the mean relation bends, so

        p_eff = p_Ha + (a1 + 2 aq u) - 0.4 q r_l      for [OIII]
              = p_Ha + b1            - 0.4 q r_l      for [OII]
              = p_Ha                 - 0.4 q r_l      for Halpha and Hbeta

    with u = logSFR - LOGSFR_PIV_RATIO. The ratio slope is LOCAL: the quadratic
    makes the [OIII] one depend on SFR. Below the threshold r_l drops out of the
    slope and the dust scatter is small, so quoting a single number would hide a
    factor ~2 in sigma_l.

    Both p_eff and sigma_l come from src/forecast.py, which is the single
    implementation. The paper's Table of the scatter budget is this function's
    output at logsfr=(1.0,), so pass that when regenerating it.
    """
    # Evaluated at this redshift throughout; named, because the paper quotes it.
    Z_EVAL = 5.3
    f = f'{C.CHAIN_DIR}/R3R2/r3r2_posterior_draws.txt'
    # ASSERT, not a graceful skip: forecast._p_eff indexes rr for [OIII] and
    # [OII], so rr = None raises a TypeError anyway. A fallback that cannot work
    # is worse than no fallback.
    assert os.path.exists(f), (
        f'{f} missing: run notebook 05 first. This table reports the oxygen '
        'scatter budget and cannot be produced without the ratio calibration.')
    rr, _ = C.read_draws(f, pivot_sfr=C.LOGSFR_PIV_RATIO, pivot_z=C.Z_PIV)
    rr = np.median(rr, axis=0)
    print(f'{"run":22s} {"line":6s} {"logSFR":>7s} {"A_Ha":>7s} '
          f'{"p_eff":>8s} {"sigma_l":>9s}')
    for r in runs:
        if not r.has('A1_dust'):
            continue
        th = th_of(r, Z_EVAL)
        for s_ in logsfr:
            xd = FC._x_dust(th, s_, Z_EVAL, freeze_z=None)
            A = max(0., float(xd))
            for L in ('Ha', 'Hb', 'OIII', 'OII'):
                # LOCAL slope of the ratio at this SFR. R3 carries a quadratic
                # term, so its slope is a1 + 2 aq u and varies with SFR; R2 is
                # linear and its slope is just b1. Using a1 alone would report
                # the pivot value everywhere.
                # src/forecast.py is the ONE implementation of p_eff and of
                # the scatter budget, evaluated at sigma_MUV(z) rather than at
                # the pivot value.
                # freeze_z=None: the model as fitted, matching the other figures.
                peff = FC._p_eff(th, L, rr, s_, xd, Z_EVAL)
                sig = FC.sigma_line_dex(th, L, rr, logsfr=s_, z=Z_EVAL,
                                        freeze_z=None)
                print(f'{r.label[:22]:22s} {L:6s} {s_:7.2f} {A:7.3f} '
                      f'{peff:8.3f} {sig:9.3f}')
        print()