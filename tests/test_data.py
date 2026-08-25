"""
tests/test_data.py -- integrity of the observables in data_jwst/.

Needs the data files (which are versioned in the repo, so a fresh clone has
them) but NOT MontePython, CLASS, chains or a fitted model.

    pytest tests/test_data.py -v
    python tests/test_data.py

Why these particular checks
---------------------------
The worst bug in this project's history was a silently shifted column: a
transcription lost one field partway down a table, so every subsequent row had
its metallicity read as an ionization ratio. Nothing raised; the numbers stayed
plausible and the fits still converged. Column-level invariants -- row counts,
dataset-id sets, and above all the R23 closure identity, which ties three
independently parsed columns together -- are what catch that class of error.

Reference values live in config.REGRESSION so the tests and the notebooks
cannot disagree about what "correct" means.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C                                          # noqa: E402

D = C.DATA_DIR
REG = C.REGRESSION


def _need(fname):
    p = f'{D}/{fname}'
    assert os.path.exists(p), (
        f'{p} missing. Run 01_build_datasets, or check that the committed '
        'inputs are present (UVLF_HST.txt, sandles_decrement_data.txt, '
        'ratios_nakajima23.csv).')
    return p


# ---------------------------------------------------------------- UVLF
def test_uvlf_hst_shape():
    a = np.loadtxt(_need('UVLF_HST.txt'))
    assert a.shape[1] == 5, 'expected z MUV dMUV Phi sigma'
    assert len(a) == REG['uvlf_hst_points_all'], len(a)
    # the joint runs use the z<8.5 module; the hstonly variant uses all z. Both
    # counts are quoted in the paper, so both are pinned here.
    assert int((a[:, 0] < 8.5).sum()) == REG['uvlf_hst_points'], \
        int((a[:, 0] < 8.5).sum())
    assert np.all(a[:, 3] > 0) and np.all(a[:, 4] > 0), 'non-positive Phi or sigma'
    assert np.all(a[:, 2] > 0), 'non-positive bin width'


def test_uvlf_jwst_datasets():
    """GLIMPSE is dataset 3. A stale header once claimed 4 while the writing
    code emitted 3 and every consumer used 3."""
    a = np.loadtxt(_need('UVLF_JWST.txt'))
    assert a.shape[1] == 8, 'expected z_eff z_min z_max MUV dMUV Phi sigma dataset'
    assert len(a) == REG['uvlf_jwst_points'], len(a)
    assert set(np.unique(a[:, 7]).astype(int)) == {1, 2, 3}
    assert np.all(a[:, 1] < a[:, 2]), 'z_min >= z_max somewhere'
    assert np.all((a[:, 0] >= a[:, 1]) & (a[:, 0] <= a[:, 2])), \
        'z_eff outside its own window'
    assert np.all(a[:, 5] > 0) and np.all(a[:, 6] > 0)


def test_uvlf_per_paper_files_sum_to_the_likelihood_input():
    """The concatenated file must be exactly the three per-paper files, or the
    transcription a reader checks is not the one the likelihood reads."""
    parts = [np.loadtxt(_need(f)) for f in
             ('uvlf_donnan24.txt', 'uvlf_bouwens22.txt', 'uvlf_atek26.txt')]
    total = sum(len(p) for p in parts)
    a = np.loadtxt(_need('UVLF_JWST.txt'))
    assert total == len(a), f'{total} rows in the per-paper files, {len(a)} combined'
    for i, p in zip((1, 2, 3), parts):
        assert int((a[:, 7] == i).sum()) == len(p)
        assert np.allclose(np.sort(p[:, 3]), np.sort(a[a[:, 7] == i][:, 3])), \
            f'dataset {i}: magnitudes differ between the per-paper and merged files'


# ---------------------------------------------------------------- HaLF
def test_half_datasets_and_cut():
    a = np.loadtxt(_need('HaLF.txt'))
    assert a.shape[1] == 8
    assert len(a) == REG['half_points'], len(a)
    assert set(np.unique(a[:, 7]).astype(int)) == {1, 2}
    assert a[:, 3].max() <= 43.0 + 1e-9, (
        'a row above the AGN-contamination cut survived')
    # MAGNIF (dataset 2) is the ONLY source of the faint end
    faint = a[a[:, 3] < 41.5]
    assert len(faint) and set(np.unique(faint[:, 7]).astype(int)) == {2}, \
        'the faintest Halpha bins should come only from MAGNIF'


# ---------------------------------------------------------------- decrement
def test_decrement_rows_and_flags():
    a = np.loadtxt(_need('sandles_decrement_data.txt'))
    assert len(a) == REG['decrement_points'], len(a)
    assert a.shape[1] == 6, 'expected z logSFR D_fig2 D_fig3 D_mean flag'
    flags = a[:, 5].astype(int)
    assert set(np.unique(flags)) <= {0, 1, 2, 3, 4}
    # NO row is dropped: the likelihood inflates the error for flag != 0 instead
    assert len(a) == 51
    assert np.all(a[:, 4] > 0), 'non-positive decrement'
    assert np.all((a[:, 0] > 3.5) & (a[:, 0] < 8.0)), 'redshift outside the sample'
    # The LAST redshift this sample reaches is where beta1's trend must be
    # frozen when the forecast evaluates the model beyond the fitted range. It
    # used to be frozen at the RATIO calibration's ceiling (8.9) instead --
    # a different sector's data range, about two units of redshift too far.
    # Notebook 01 measures it and records it; nothing may hardcode a copy.
    mf = f'{D}/manifest_01.json'
    if os.path.exists(mf) and 'facts' in json.load(open(mf)):
        assert abs(C.data_fact('z_dec_max') - float(a[:, 0].max())) < 1e-9, (
            'manifest_01 facts.z_dec_max disagrees with the data file; '
            're-run 01_build_datasets')


# ---------------------------------------------------------------- Z-SFR
def test_zsfr_catalogue():
    a = np.loadtxt(_need('zsfr_curti24_nakajima23.txt'))
    assert a.shape[1] == 6, 'z logSFR logOH err+ err- dataset'
    assert len(a) == REG['zsfr_rows'], len(a)
    assert set(np.unique(a[:, 5]).astype(int)) == {1, 2}
    assert np.all((a[:, 2] > 6.5) & (a[:, 2] < 9.0)), '12+log(O/H) out of range'
    assert np.all(a[:, 3] >= 0) and np.all(a[:, 4] >= 0), 'negative error bar'


# ---------------------------------------------------------------- line ratios
def _nak():
    return pd.read_csv(_need('ratios_nakajima23.csv'))


def test_ratio_table_shape_and_flags():
    d = _nak()
    assert len(d) == REG['nakajima_rows'], len(d)
    assert (int((d.flag == 1).sum()), int((d.flag == 0).sum())) \
        == REG['nakajima_flag_split']
    assert int(d.agn.sum()) == 9, 'broad-line AGN count'
    assert int((d.method == 'direct').sum()) == 10, 'direct-Te object count'


def test_limit_encoding():
    """ENCODING: lim = +1 lower limit, -1 upper limit, 0 measured OR ABSENT.
    'No limit' and 'no value' share the code 0 and are distinguished only by the
    value being NaN -- so the meaningful invariant is that a NON-zero flag
    always carries a number."""
    d = _nak()
    for val, lim in (('r3', 'r3_lim'), ('o32', 'o32_lim'), ('r23', 'r23_lim')):
        bad = int((d[lim].ne(0) & d[val].isna()).sum())
        assert bad == 0, f'{bad} rows flagged as limits with no value in {val}'
        assert set(np.unique(d[lim].dropna())) <= {-1, 0, 1}


def test_r23_closure_identity():
    """R23 = (1 + 1/2.98) R3 + R2 with R2 = R3/O32. Ties three independently
    parsed columns together: a shifted column cannot survive this at the per
    cent level. This is the check that caught the transcription disaster."""
    d = _nak()
    ok = ((d.r3_lim == 0) & (d.r23_lim == 0) & (d.o32_lim == 0)
          & d.o32.notna() & d.r3.notna() & d.r23.notna())
    assert ok.sum() >= 50, f'only {ok.sum()} fully measured rows to check'
    D_ = 1. + 1. / 2.98
    frac = (D_ * d.r3[ok] + d.r3[ok] / d.o32[ok] - d.r23[ok]) / d.r23[ok]
    ref, tol = REG['nakajima_r23_closure_median']
    assert abs(float(frac.median()) - ref) < tol, (
        f'closure median {float(frac.median()):+.4f} vs reference {ref:+.4f} -- '
        'a column is misaligned')
    assert float(frac.abs().quantile(0.9)) < 0.15, 'closure scatter too large'


def test_muv_and_logM_limits_agree():
    """A galaxy undetected in HST has BOTH a lower limit on M_UV (fainter than)
    and an upper limit on M*. They must be the same objects; if not, a sign is
    wrong in the parser."""
    d = _nak()
    if 'muv_lim' not in d or 'logM_lim' not in d:
        return                          # older CSV without the limit columns
    a, b = (d.muv_lim == 1), (d.logM_lim == -1)
    assert int((a ^ b).sum()) == 0, (
        f'{int((a ^ b).sum())} rows where the MUV and M* limit flags disagree')


def test_ew_rule_is_consistent():
    """Nakajima+23 Sec. 2.3: no NIRCam photometry -> no slit-loss correction ->
    no EW(Hbeta). So EW present implies flag == 1. This one-directional rule is
    how the photometry flag was reconstructed for rows where it was missing."""
    d = _nak()
    viol = int((d.ew_hb.notna() & (d.flag != 1)).sum())
    assert viol == 0, f'{viol} rows have EW(Hbeta) but flag != 1'


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in fns:
        fn()
        print('PASS', fn.__name__)
    print(f'\n{len(fns)} data tests passed')