"""
src/population.py -- every galaxy of one posterior draw at one redshift, and the
integrals over them.

The model galaxy population is a grid of halo mass x SFR fluctuation delta,
delta ~ N(0, sigma_s), sigma_s = sigma_MUV(z) / 2.5. Each grid point carries its
intrinsic and observed UV, its intrinsic and observed Halpha, and the halo-mass
weight; `dens` integrates any per-galaxy quantity over the population.

ONE COPY, shared by notebook 07 (efficiency, SFRD) and xion_EoR (the ionizing
budget). It used to live in cells of the EoR notebook, which 07 executed by
string matching. Moved here verbatim except for one change: the conversion
between intrinsic and observed M_UV now uses the undusting of the RUN
(figures._dustz_of: 'cullen' for the baselines), where the notebook held the
Bouwens+14 beta at its z = 8 value at every z > 8.
"""
from __future__ import annotations

from functools import cache

import numpy as np
from scipy.special import erfc

import config as C
from . import model as mz
from . import figures as F
from . import forecast as FC

LN10 = np.log(10.)


def median_row(run):
    """A chain-shaped row holding the weighted median of every sampled parameter:
    the values astro_at_z / th_of use for row=None, as an explicit row that a
    caller can modify (e.g. change dkappa)."""
    row = run.chain[0].copy()
    for n, j in run.cols.items():
        if n not in ('mult', 'mloglkl'):
            row[j] = run.med(n)
    return row


# ---- data limits ------------------------------------------------------------
@cache
def uv_edges():
    """{z: (brightest, faintest) bin edge} of the FITTED UV LF, intrinsic M_UV,
    prepared as the baseline likelihood prepares it: HST rows below HST_ZLE8_CUT,
    and Donnan+24 (JWST dataset 1)."""
    mode = F.auv_mode(C.BASELINE_UVLF)
    UVH, UVJ = F.uvlf_data('hst', mode), F.uvlf_data('jwst', mode)
    out = {}
    for z in np.unique(UVH[:, 0]):
        if z < C.HST_ZLE8_CUT:
            m = UVH[:, 0] == z
            out[float(z)] = (float((UVH[m, 1] - UVH[m, 2] / 2.).min()),
                             float((UVH[m, 1] + UVH[m, 2] / 2.).max()))
    for z in np.unique(UVJ[UVJ[:, 7] == 1, 0]):
        m = (UVJ[:, 0] == z) & (UVJ[:, 7] == 1)
        out[float(z)] = (float((UVJ[m, 3] - UVJ[m, 4] / 2.).min()),
                         float((UVJ[m, 3] + UVJ[m, 4] / 2.).max()))
    return out


def uv_limit(z):
    """Faintest intrinsic M_UV of the fitted UV LF, at the nearest data z."""
    e = uv_edges()
    return e[min(e, key=lambda q: abs(q - z))][1]


@cache
def ha_limit_cp():
    """log10 L_obs of the blank-field Halpha depth: the lower edge of the faintest
    bin of Covelo-Paz+25, the same at its three redshifts. The lensed MAGNIF bins
    reach fainter but are not a completeness limit (0.5-1 dex wide, small
    effective volume)."""
    HA = F.half_data()
    assert len(HA) == C.REGRESSION['half_points'], len(HA)
    edge = HA[:, 3] - HA[:, 4] / 2.
    cp = np.array([F.DSET_HA[int(d)].startswith('Covelo-Paz') for d in HA[:, 7]])
    win = {float(ze): float(edge[cp & (HA[:, 0] == ze)].min()) for ze in np.unique(HA[cp, 0])}
    assert np.ptp(list(win.values())) < 0.01, win          # one depth at all three z
    return min(win.values())


def ha_limit(z):
    """log10 L_obs of the Halpha limit at redshift z: the blank-field depth."""
    return ha_limit_cp()


# ---- observed <-> intrinsic M_UV: M_int = M_obs - A_UV(z, M_obs), monotonic ----
_MOBS = np.arange(-30., 10.0001, 0.01)
_INV = {}


def mobs_of_mint(z, Mint, mode):
    k = (round(float(z), 8), mode)
    if k not in _INV:
        mi = _MOBS - F.AUV_vec(z, _MOBS, mode)
        assert np.all(np.diff(mi) > 0), 'M_int(M_obs) is not monotonic'
        _INV[k] = mi
    return np.interp(Mint, _INV[k], _MOBS)


# ---- every galaxy at one redshift -------------------------------------------
N_DELTA, D_MAX = 161, 8.          # delta grid: +-8 sigma, step 0.1 sigma


def galaxies(run, z, row, freeze_z='data', n_delta=N_DELTA, sig_extra=0., excess='frozen',
             d_max=D_MAX):
    """Grid of (halo mass) x (delta), delta ~ N(0, sigma_s) the SFR fluctuation.

    freeze_z : 'data' holds the dust redshift trend above the last Halpha LF
               redshift, as the forecast does. None leaves it free, as the fit
               and figures.phi_half do.
    sig_extra: extra Halpha scatter [dex], independent of the UV. It enters the
               MEAN luminosity only and is never combined with a detection
               probability.
    excess   : 'frozen' holds the Halpha-only scatter excess above the last
               Halpha LF redshift (the forecast), 'grows' lets f_Ha multiply
               sigma_s(z) at every z (sensitivity only).
    """
    a = F.astro_at_z(run, z, row)
    th = F.th_of(run, z, row)
    t = F.tab(z)
    s = mz.logSFR_from_tables_z21(t, a)
    ok = np.isfinite(s) & (t['H'] > 0)
    Mh, s = t['Mh'][ok], s[ok]
    sig_s = a['sigma_MUV'] / 2.5
    # Halpha response to delta, d log L_Ha / (p delta), as in
    # forecast._sfr_scatter_dex: f_Ha at and below the last Halpha-LF redshift,
    # sqrt(1 + (f_Ha^2 - 1) (sigma_s(z_f) / sigma_s(z))^2) above it -- the part
    # shared with the UV follows sigma_s(z), the excess only Halpha measures is held.
    fz = FC._resolve_freeze(freeze_z)
    s_f = (sig_s if fz is None or z <= fz
           else F.astro_at_z(run, fz, row)['sigma_MUV'] / 2.5)
    assert excess in ('frozen', 'grows'), excess
    k_ha = (th['f_Ha'] if excess == 'grows'
            else np.sqrt(1. + (th['f_Ha']**2 - 1.) * (s_f / sig_s)**2))
    x = FC._x_dust(th, s, z, freeze_z)
    p_eff = FC._p_eff(th, 'Ha', None, s, x, z)
    A = FC.A_Ha(th, s, z, freeze_z)
    sdA = mz.sd_A_trunc(x, th['sigma_A'])
    l_int = (C.KAPPA_HA_LOG + th['dkappa'] + C.LOGSFR_PIV_HA
             + th['p_Ha'] * (s - C.LOGSFR_PIV_HA))
    slope_int = k_ha * th['p_Ha']                       # d log L_Ha^int / d delta
    # the luminosity-weighted integrand of a log-normal peaks at ln10 * sigma_L
    # (in units of sigma); keep it at least 4 sigma inside the grid
    assert LN10 * max(slope_int, 1.) * sig_s <= d_max - 4., (
        f'z={z}: delta grid too narrow for sigma_L = {slope_int * sig_s:.2f} dex')
    D = np.linspace(-d_max, d_max, n_delta)
    phi = np.exp(-0.5 * D**2)
    phi /= phi.sum()
    d = D * sig_s
    lUV = s[:, None] + d[None, :] - np.log10(C.KAPPA_UV)
    Mint = C.MAG_ZP - 2.5 * lUV
    mu_obs = ((l_int - 0.4 * A)[:, None]
              + k_ha * p_eff[:, None] * d[None, :])
    s_eps = np.maximum(0.4 * sdA, 1e-6)[:, None]       # 1e-6 dex == a step
    L_LIM = ha_limit(z)
    return dict(z=float(z), th=th, logMh=np.log10(Mh), w=t['H'][ok] * Mh * LN10,
                s=s, A=A, p_eff=p_eff, sdA=sdA, sig_s=sig_s, k_ha=k_ha, phi=phi,
                d=d, lUV=lUV, Mint=Mint, Mobs=mobs_of_mint(z, Mint, F._dustz_of(run)),
                l_int=l_int, lHa=l_int[:, None] + slope_int * d[None, :],
                mu_obs=mu_obs, s_eps=s_eps, L_LIM=L_LIM,
                P_det=0.5 * erfc((L_LIM - mu_obs) / (np.sqrt(2.) * s_eps)),
                boost=np.exp((LN10 * sig_extra)**2 / 2.))


def L_ha_int(g):
    """Intrinsic Halpha [erg/s] of every galaxy of the grid g (the fitted model;
    the boost is 1 unless galaxies() was given sig_extra)."""
    return 10**g['lHa'] * g['boost']


# ---- integrals over the grid -------------------------------------------------
def per_halo(g, X):
    """Density of X per dex of halo mass: w(Mh) <X | Mh>."""
    return g['w'] * (X * g['phi'][None, :]).sum(1)


def dens(g, X):
    """Comoving density of X over all galaxies, Mpc^-3 x [X]."""
    return np.trapz(per_halo(g, X), g['logMh'])


MBIN = np.arange(-24.25, -11.74, 0.5)     # centres -24.0 ... -12.0
MCEN = 0.5 * (MBIN[1:] + MBIN[:-1])


def in_mag(g, X, key='Mobs'):
    """Density of X per magnitude, in bins of M_UV (observed by default)."""
    W = (g['w'] * np.gradient(g['logMh']))[:, None] * g['phi'][None, :]
    num, _ = np.histogram(g[key], MBIN, weights=W * X)
    return num / np.diff(MBIN)


def cond_mean(g, X, key='Mobs'):
    """Number-weighted mean of X at fixed M_UV. NaN in empty bins."""
    n = in_mag(g, np.ones_like(g[key]), key)
    return np.where(n > 0, in_mag(g, X, key) / np.where(n > 0, n, 1.), np.nan)


def logMh_at(g, y, yarr):
    """Halo mass at which a MEDIAN relation reaches y, on its rising branch."""
    i = int(np.argmax(yarr))
    return float(np.interp(y, yarr[:i + 1], g['logMh'][:i + 1]))


def s_of_MUV(M):
    """log10 SFR of an intrinsic M_UV."""
    return (C.MAG_ZP - M) / 2.5 + np.log10(C.KAPPA_UV)