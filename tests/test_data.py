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
    assert a.shape[1] == 9, 'expected z_eff z_min z_max MUV dMUV Phi sigma_plus dataset sigma_minus'   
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
    assert a.shape[1] == 9
    assert len(a) == REG['half_points'], len(a)
    assert set(np.unique(a[:, 7]).astype(int)) == {1, 2}
    assert a[:, 3].max() <= C.LOGL_MAX + 1e-9, (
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


# ------------------------------------------------- decrement, Tsujita variant
def test_decrement_tsujita_combined():
    """The dec_tsujita input: Sandles verbatim, then the usable Tsujita rows,
    each carrying its PUBLISHED error in column 6.

    Column 6 is what BalmerDec_JWST_Z21 reads when use_row_sigma is on. Zero
    means "use the flat rule", so the Sandles block must be zero throughout and
    the Tsujita block must not be -- otherwise the published errors, which span
    a factor 14, are silently replaced by a single flat fraction.
    """
    p = f'{D}/decrement_sandles_tsujita.txt'
    if not os.path.exists(p):
        return                       # optional input; built by notebook 01
    a = np.loadtxt(p)
    assert a.shape[1] == 7, 'expected z logSFR D_lo D_hi D flag sig_logD'
    assert len(a) == REG['decrement_points_tsujita'], len(a)
    sand = np.loadtxt(_need('sandles_decrement_data.txt'))
    n_s = len(sand)
    assert np.allclose(a[:n_s, :6], sand), 'the Sandles block is not verbatim'
    assert np.all(a[:n_s, 6] == 0.), 'a Sandles row carries a per-row sigma'
    tsu = a[n_s:]
    assert np.all(tsu[:, 5] == 5), 'an excluded Tsujita row reached the input'
    assert np.all(tsu[:, 6] > 0.), 'a Tsujita row carries no published sigma'
    assert np.all(tsu[:, 4] >= C.CASE_B_DECREMENT), (
        'a row below Case B survived: the model has A_Ha >= 0, so D >= R_0, and '
        'such a row is unreachable at any parameter value')
    # beta1 freezes at z_dec_max, which the Tsujita block must not move
    assert tsu[:, 0].max() < sand[:, 0].max(), 'Tsujita extends z_dec_max'


def test_decrement_tsujita_provenance():
    """The provenance file keeps every row the paper publishes, with the reason
    each excluded one was dropped recorded in the flag."""
    p = f'{D}/decrement_tsujita25.txt'
    if not os.path.exists(p):
        return
    a = np.loadtxt(p)
    assert a.shape[1] == 10, (
        'expected z logSFR D_lo D_hi D flag pair sig_logD logSFR_nonpara dlogsfr_sfh')
    assert len(a) == 23, 'Tsujita+25 Table 2 has 23 rows'
    flags = a[:, 5].astype(int)
    assert set(np.unique(flags)) <= {5, 6, 7}
    assert int((flags == 6).sum()) == 5, 'the authors exclude five rows'
    assert int((flags == 7).sum()) == 1, 'one row is excluded here (A_V < 0)'
    # the SFH systematic is carried in RAW dex, never propagated through the dust
    # law: that needs q and n_att, and a data file must not depend on a posterior
    assert np.allclose(a[:, 9], a[:, 8] - a[:, 1], atol=1e-3), (
        'dlogsfr_sfh must be the raw difference of the two SFR columns')


def test_ratio_calibration_range_matches_the_sample():
    """config.R3R2_SFRRANGE and R3R2_ZRANGE must bound the FITTED sample.

    Both are hard clips applied every time the forecast evaluates the oxygen
    lines, and R3 carries a quadratic term, so a clip set wider than the data
    lets the polynomial accelerate before it holds. That failure is invisible:
    it produces a plausible plateau, not an error. R3R2_SFRRANGE was (-1.5, 2.5)
    while the sample started at -0.94.
    """
    import pandas as pd
    from scipy.interpolate import PchipInterpolator
    d = _nak()
    bp = f'{D}/Beta_parameters.txt'
    if not os.path.exists(bp):
        return
    b = np.loadtxt(bp, unpack=True)
    bi, dbi, zmax = PchipInterpolator(b[0], b[1]), PchipInterpolator(b[0], b[2]), float(b[0][-1])

    def auv(z, M):                       # same expression as the UVLF modules
        if z < 2.5 or not np.isfinite(M):
            return 0.
        zz = min(z, zmax) if C.BASELINE_UVLF.dustz else z
        if z > zmax and not C.BASELINE_UVLF.dustz:
            return 0.
        beta = (dbi(zz) * (M + 19.5) + bi(zz) if M < -19.5 else
                (bi(zz) + 2.33) * np.exp((dbi(zz) * (M + 19.5)) / (bi(zz) + 2.33)) - 2.33)
        return max(0., 4.54 + 0.2 * np.log(10) * (2.07**2) * (0.34**2) + 2.07 * beta)

    lsfr = np.array([(C.MAG_ZP - (m - auv(z, m))) / 2.5 + np.log10(C.KAPPA_UV)
                     if np.isfinite(m) else np.nan for z, m in zip(d.z, d.muv)])
    sel = ((d.agn == 0) & (d.muv_lim == 0) & np.isfinite(lsfr) & d.r3.notna()).to_numpy()
    lo, hi = C.R3R2_SFRRANGE
    smin, smax = lsfr[sel].min(), lsfr[sel].max()
    assert lo <= smin and hi >= smax, (
        f'R3R2_SFRRANGE {C.R3R2_SFRRANGE} does not contain the sample '
        f'[{smin:.3f}, {smax:.3f}]')
    assert smin - lo < 0.15 and hi - smax < 0.15, (
        f'R3R2_SFRRANGE {C.R3R2_SFRRANGE} is wider than the sample '
        f'[{smin:.3f}, {smax:.3f}]: the ratio polynomials would be evaluated '
        'where nothing was fitted')
    zlo, zhi = C.R3R2_ZRANGE
    zs = d.z.to_numpy()[sel]
    assert abs(zs.min() - zlo) < 0.15 and abs(zs.max() - zhi) < 0.15, (
        f'R3R2_ZRANGE {C.R3R2_ZRANGE} vs sample [{zs.min():.3f}, {zs.max():.3f}]')

def test_lf_asymmetric_errors():
    """P2.9: every luminosity-function input carries sigma_plus (col 6) and
    sigma_minus (last col), and the per-paper files sum exactly to the
    likelihood inputs in BOTH errors."""
    for comb, parts, lf_cols in (
            ('UVLF_JWST.txt', ('uvlf_donnan24.txt', 'uvlf_bouwens22.txt', 'uvlf_atek26.txt'), 9),
            ('HaLF.txt', ('half_covelopaz25.txt', 'half_fu25.txt'), 9)):
        a = np.loadtxt(_need(comb))
        assert a.shape[1] == lf_cols, f'{comb}: expected ... sigma_plus dataset sigma_minus'
        assert np.all(a[:, 6] > 0) and np.all(a[:, 8] > 0), f'{comb}: non-positive sigma'
        for i, f in enumerate(parts, start=1):
            p = np.loadtxt(_need(f))
            assert p.shape[1] == 8, f'{f}: expected ... Phi sigma_plus sigma_minus'
            s = a[:, 7] == i
            assert np.allclose(p[:, 6], a[s, 6]) and np.allclose(p[:, 7], a[s, 8]), \
                f'{f}: errors differ from {comb}'
            
    
def test_decrement_tsujita_nonpara():
    """The SFH-variant input equals the baseline combined input except for the
    Tsujita logSFR, which must be their non-parametric column (provenance file,
    flag-5 rows, column 8)."""
    a = np.loadtxt(_need('decrement_sandles_tsujita.txt'))
    b = np.loadtxt(_need('decrement_sandles_tsujita_nonpara.txt'))
    prov = np.loadtxt(_need('decrement_tsujita25.txt'))
    n_s = len(np.loadtxt(_need('sandles_decrement_data.txt')))
    assert a.shape == b.shape
    assert np.array_equal(a[:n_s], b[:n_s]), 'the Sandles block differs'
    cols = [c for c in range(a.shape[1]) if c != 1]
    assert np.array_equal(a[n_s:, cols], b[n_s:, cols]), 'a Tsujita column other than logSFR differs'
    # the provenance file stores 3 decimals, the likelihood input 5: compare at
    # the provenance precision. The two SFH columns differ by >= 0.007 dex for
    # every row, so this still tells them apart.
    assert np.allclose(b[n_s:, 1], prov[prov[:, 5] == 5, 8], atol=1e-3), \
        'the Tsujita logSFR is not the non-parametric column'
            
if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in fns:
        fn()
        print('PASS', fn.__name__)
    print(f'\n{len(fns)} data tests passed')