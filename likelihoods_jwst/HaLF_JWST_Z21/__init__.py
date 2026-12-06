"""
HaLF_JWST_Z21 -- Halpha luminosity function likelihood (Covelo-Paz+25 + MAGNIF),
Zeus21-v2-native backbone. SELF-CONTAINED (no modeling_tools import inside the
MontePython process): the Z21 backbone is the z21_step0B-certified duplication;
the Halpha layer (A_Ha, logLHa_logSFR, KAPPA_FID_LOG; pivots from the .data) is copied
verbatim from modeling_tools; volume_quantities/gl_nodes copied verbatim.
vs the retired v5 file: Q GONE, dsigma_MUV_dlogMh GONE (constant sigma_MUV),
f_Ha kept (multiplies ONLY the SFR-stochasticity term). The dkappa Gaussian
prior is SWITCHABLE (use_dkappa_prior) and OFF by default as of 2026-08-24; it
was unconditional before. Data file, 9 columns (asymmetric errors, P2.9):
  z_eff  z_min  z_max  logL  dlogL  Phi  sigma_plus  dset(1=CP25, 2=MAGNIF)  sigma_minus
"""
import os
import numpy as np
from scipy.special import erf
from scipy.integrate import simpson
from scipy.interpolate import PchipInterpolator
from montepython.likelihood_class import Likelihood

def A_Ha(z, logsfr, A1, q, r, logsfr_piv=1.0, z_piv=5.0):
    """Halpha attenuation (mag): max(0, A1 + q (logSFR - piv) + r (z - z_piv)).
    A1 is the attenuation at logSFR = logsfr_piv, the quantity Covelo-Paz+25
    publish. See src/model.py for why the pivot sits there and why A1 > 0."""
    return np.maximum(0., A1 + q * (logsfr - logsfr_piv) + r * (z - z_piv))


def sd_A_trunc(x, sigma_A):
    """Standard deviation of A = max(0, X) with X ~ N(x, sigma_A).

    The attenuation cannot be negative, so the realised A is a Gaussian
    TRUNCATED at zero and its scatter is NOT sigma_A. With a = x/sigma_A,

        sd(A)/sigma_A = sqrt[(a^2+1) Phi(a) + a phi(a) - (a Phi(a) + phi(a))^2]

    which tends to 1 well above the threshold, is 0.584 at it, and falls to
    zero well below -- where the model says every galaxy is dust-free and there
    is nothing left to scatter.

    Using sigma_A flat instead OVER-states the intrinsic scatter wherever the
    mean attenuation is zero. Most of the Balmer-decrement sample sits there,
    so the fit compensated by pushing sigma_A down: the pile-up of sigma_A
    against its positivity boundary was partly this, not only the data.

    NOTE the MEAN is still max(0, x) rather than the truncated mean
    x Phi(a) + sigma_A phi(a). Using the truncated mean as well would be fully
    self-consistent but changes the definition of A1 and every fitted value; it
    is recorded here as a known approximation rather than made silently.
    """
    s = np.maximum(sigma_A, 1e-8)
    a = x / s
    P = 0.5 * (1. + erf(a / np.sqrt(2.)))
    p = np.exp(-0.5 * a * a) / np.sqrt(2. * np.pi)
    v = (a * a + 1.) * P + a * p - (a * P + p)**2
    return s * np.sqrt(np.maximum(v, 0.))


def tied_A_Ha_table(z, betainterp, dbetainterp, mag_zp, kappaUV, k_ha, k_1600, es_eg):
    """A_Ha TIED to the UV dust correction (Flags.aha_tie, paper App. C), on a
    grid of log10 SFR at redshift z:

        A_Ha = k(Ha) / k(1600) * A_UV(z, MUV_obs) / (E_s/E_g),

    with A_UV the Overzier relation at the Bouwens+14 beta(z, MUV_obs) -- the
    expression the UVLF modules undust the data with -- and MUV_obs the observed
    magnitude of a galaxy of that SFR, from MUV_int = MUV_obs - A_UV(MUV_obs) and
    MUV_int = mag_zp - 2.5 log10(SFR / kappaUV). Returns (logSFR, A_Ha,
    dA_Ha/dlogSFR), increasing in logSFR, for np.interp. A_Ha >= 0 everywhere,
    so there is no pre-floor argument: the tied law is its own mean.
    """
    MUV = np.linspace(-26., -12., 561)                 # OBSERVED magnitudes
    bi, dbi = float(betainterp(z)), float(dbetainterp(z))
    beta = np.where(MUV < -19.5, dbi * (MUV + 19.5) + bi,
                    (bi + 2.33) * np.exp((dbi * (MUV + 19.5)) / (bi + 2.33)) - 2.33)
    sigmabeta = 0.34
    A_UV = np.maximum(0.0, 4.54 + 0.2 * np.log(10) * (2.07**2) * (sigmabeta**2)
                      + 2.07 * beta)
    logsfr = np.log10(kappaUV) + (mag_zp - (MUV - A_UV)) / 2.5
    A_tie = k_ha / (k_1600 * es_eg) * A_UV
    return logsfr[::-1], A_tie[::-1], np.gradient(A_tie[::-1], logsfr[::-1])


def logLHa_logSFR(z, logsfr, A1, q, r, dkappa, pHa, kappa_log=41.10,
                  logsfr_piv_ha=1.0, logsfr_piv_dust=1.0, z_piv=5.0):
    """OBSERVED log10 L_Ha in erg/s: a power-law conversion about
    logsfr_piv_ha, minus dust. pHa = 1, dkappa = 0 recovers Kennicutt."""
    return (kappa_log + dkappa + logsfr_piv_ha + pHa * (logsfr - logsfr_piv_ha)
            - 0.4 * A_Ha(z, logsfr, A1, q, r, logsfr_piv_dust, z_piv))


def volume_quantities(z, h, Om):
    p25, w25 = np.polynomial.legendre.leggauss(25)
    x = z / 2. * p25 + z / 2.
    rcom = 299792.458 * (z / 2.) * np.dot(1. / np.sqrt(Om * (1 + x)**3 + 1. - Om), w25) / (100. * h)
    dVdz = rcom**2 / np.sqrt(Om * (1 + z)**3 + 1. - Om)
    return rcom, dVdz


def gl_nodes(z1, z2, h, Om):
    n = 2 if (z2 - z1) <= 1.01 else 3
    x, glw = np.polynomial.legendre.leggauss(n)
    zk = (z2 - z1) / 2. * x + (z2 + z1) / 2.
    wv = glw * np.array([volume_quantities(z, h, Om)[1] for z in zk])
    return zk, wv / wv.sum()

def barlow_chi2(model, data, sp, sm):
    """chi^2 of one point with asymmetric errors: the dimidiated Gaussian of
    Barlow (2004, arXiv:physics/0406120), sigma = s+ where the model lies above
    the point and s- where it lies below. Chosen over Barlow's variable-width
    form, whose sigma(m) = s + s'(m - d) reaches zero and changes sign at
    m = d + s/|s'| when s- > s+ (two Covelo-Paz bins at z ~ 6.15, at ~2.3 and ~3.1
    times the data), after which chi^2 tends to a finite plateau 1/s'^2. Here
    sigma > 0 everywhere, chi^2 = 1 at d + s+ and d - s-, and chi^2 and its first
    derivative are continuous at m = d. Works element-wise on arrays."""
    sig = np.where(model > data, sp, sm)
    return ((model - data) / sig) ** 2

class HaLF_JWST_Z21(Likelihood):

    def __init__(self, path, data, command_line):

        Likelihood.__init__(self, path, data, command_line)

        self.need_cosmo_arguments(data, {'output': 'mPk', 'P_k_max_1/Mpc': 500.,
                                         'z_max_pk': self.z_max_pk})

        folder = os.path.dirname(os.path.abspath(__file__))
        self.raw0 = np.loadtxt(os.path.join(folder, self.data_file))

        # dataset selection (lensed flag): col 7 -> 1 = Covelo-Paz+25 blank
        # field, 2 = MAGNIF (LENSED, supplies the faintest Halpha bins).
        # Filtering BEFORE zbins so no GL nodes are built for emptied bins.
        _keep = np.isin(self.raw0[:, 7].astype(int), self.dataset_ids)
        assert _keep.sum() > 0, "dataset_ids selects no HaLF rows"
        self.raw0 = self.raw0[_keep]

        # Bright-end cut, from Flags.half_logl_max (written by launch.install).
        # It equals LOGL_MAX, the cut notebook 01 already applied to the file, in
        # every run but the AGN-robustness variant (P4.9), where it drops the
        # brightest bins. Inclusive, on the published bin centre, as notebook 01.
        _keep = self.raw0[:, 3] <= self.logL_max + 1e-9
        assert _keep.sum() > 0, 'logL_max removes every HaLF row'
        self.raw0 = self.raw0[_keep]

        # Minimum fractional error on Phi, per dataset, applied ONCE here rather
        # than in _build (which runs every likelihood call). The HaLF carried NO
        # floor until 2026-08; without one, MAGNIF's faintest bins -- the only
        # ones 1.4 dex below the blank-field limit -- entered with
        # statistical-only uncertainties and dominated the low-SFR constraint,
        # setting p_Ha and through it the entire dust sector. MAGNIF (id 2) is
        # LENSED and Fu+25 do not propagate the magnification systematic into
        # their published errors, hence the larger minError_lensed.
        _floor = np.where(np.isin(self.raw0[:, 7].astype(int), self.lensed_ids),
                          self.minError_lensed, self.minError)
        # cols 6, 8 = sigma_plus, sigma_minus (P2.9): each side floored
        for k in (6, 8):
            self.raw0[:, k] = np.maximum(_floor * self.raw0[:, 5], self.raw0[:, k])

        self.zbins = sorted({(r[1], r[2]) for r in self.raw0})
        self.Mhalos = np.geomspace(1e7, 1e14, 1000)

        # A_Ha tied to A_UV (Flags.aha_tie): the Bouwens+14 beta table, as the
        # UVLF modules load it. Inside the table only: every Halpha bin sits
        # below its z = 8 end, so no extrapolation choice enters the tie.
        assert not (self.use_aha_tie and self.use_aha_prior), (
            'the A1_dust anchor has no A1_dust to act on when A_Ha is tied')
        if self.use_aha_tie:
            betadata = np.loadtxt(
                data.path["data"] + "/UVLF/Beta_parameters.txt", unpack=True)
            self.betainterp = PchipInterpolator(betadata[0], betadata[1])
            self.dbetadMUVinterp = PchipInterpolator(betadata[0], betadata[2])
            self.zmax_beta = float(betadata[0][-1])
            assert self.raw0[:, 2].max() <= self.zmax_beta, 'Halpha data above the beta table'

        self._cosmo_key, self.C = None, None

    # ===== Zeus21-v2 backbone: verbatim duplication, certified by z21_step0B =====
    # Conventions (Z21, NOT GALLUMI): alphastar/betastar SIGN-FLIPPED
    # (fstar ~ 1/[(M/Mc)^-alpha + (M/Mc)^-beta], vanilla alpha=+0.5, beta=-0.5);
    # eps(z) and Mc(z) pivot at self.sfe_z_piv, which config sets to zeus21's
    # own AstroParams._zpivot. SFR = Mhdot_exp * fstar * fduty. NO Q, NO growth factors,
    # NO per-step sigma pass -- the astro evaluation is pure numpy.

    def Matom(self, z):
        # sfrd.py v2 verbatim
        return 3.3e7 * pow((1. + z) / 21., -3. / 2)

    def Hub_invyr(self, cosmo, z):
        # cosmology.py v2: analytic H(z) incl. radiation, then KmToMpc*yrTos
        Hkms = cosmo.h() * 100. * np.sqrt(cosmo.Omega_m() * pow(1. + z, 3)
               + cosmo.Omega_r() * pow(1. + z, 4) + cosmo.Omega_Lambda())
        return Hkms / self.MpcToKm * self.yrTos

    def MUV_of_Mh_vec(self, cosmo, data, z, Mh):
        """<MUV>(Mh), VECTORIZED over the whole mass grid -- replaces GALLUMI's
        per-mass MUV_from_Mh loop; with Q gone nothing here touches CLASS."""
        q = lambda n: (data.mcmc_parameters[n]['current']
                       * data.mcmc_parameters[n]['scale'])
        eps = pow(10., q('log10_epsstar')) * pow(10., q('dlog10epsstardz') * (z - self.sfe_z_piv))
        # Mc(z) = Mc * 10^(dlog10Mc_dz (z - sfe_z_piv)), switchable. use_mcz = False
        # reproduces the constant-Mc (zeus21) model EXACTLY. Freed because a
        # fixed knee cannot follow the observed UV LF: Donnan+24's own DPL fits
        # need M* to brighten by 1.12 mag from z = 9 to 12.5 while phi* falls
        # 24x, so a constant-Mc model must under-predict at z >= 11.
        Mc = pow(10., q('log10_Mc') + (q('dlog10Mc_dz') * (z - self.sfe_z_piv)
                                       if self.use_mcz else 0.0))
        fstar = (cosmo.Omega_b() / cosmo.Omega_m()) * np.clip(
            2.0 * eps / (pow(Mh / Mc, -q('alphastar')) + pow(Mh / Mc, -q('betastar'))),
            0, 1.0)                                    # fstarmax = 1.0, fixed in zeus21 v2
        fduty = np.exp(-self.Matom(z) / Mh)
        Mhdot = (self.alpha_accretion * Mh * (1. + z) * self.Hub_invyr(cosmo, z))
        SFR = Mhdot * fstar * fduty
        return -2.5 * np.log10(SFR / self.kappaUV) + self.mag_zp

    # Sheth-Tormen HMF: GALLUMI structure, zeus21-v2 conventions (sigma -- massless
    # nu so sigma == sigma_cb; RELATIVE dsigma step _depsM = 0.01; rho_crit from
    # the .data file carries the zeus21-v2 value)
    def HMF(self, cosmo, data, z, M):
        rhoM = pow(cosmo.h(), 2) * cosmo.Omega_m() * self.rho_crit
        deps = 0.01
        sigma = cosmo.sigma(pow(3.0 * M / (4.0 * np.pi * rhoM), 1.0 / 3), z)
        dsigmadM = (
            cosmo.sigma(pow(3.0 * M * (1 + deps) / (4.0 * np.pi * rhoM), 1.0 / 3), z)
            - cosmo.sigma(pow(3.0 * M * (1 - deps) / (4.0 * np.pi * rhoM), 1.0 / 3), z)
        ) / (M * 2.0 * deps)
        # v2 ST_HMF nutilde ordering VERBATIM (cosmology.py) -- algebraically equal
        # to GALLUMI's writing, but bit-identical to zeus21 v2 / modeling_tools_z21
        nutilde = np.sqrt(self.aST) * self.deltaST / sigma
        return (-self.AST * np.sqrt(2. / np.pi) * nutilde
                * (1. + pow(nutilde, -2.0 * self.pST)) * np.exp(-pow(nutilde, 2) / 2.0)
                * (rhoM / (M * sigma)) * dsigmadM)

    def logSFR_of_Mh_vec(self, cosmo, data, z, Mh, Mhdot):
        """log10 SFR(Mh) with the cosmology-only Mhdot passed from the cache --
        same formulas as MUV_of_Mh_vec in the UVLF_*_Z21 modules."""
        q = lambda n: (data.mcmc_parameters[n]['current']
                       * data.mcmc_parameters[n]['scale'])
        eps = pow(10., q('log10_epsstar')) * pow(10., q('dlog10epsstardz') * (z - self.sfe_z_piv))
        # Mc(z) = Mc * 10^(dlog10Mc_dz (z - sfe_z_piv)), switchable. use_mcz = False
        # reproduces the constant-Mc (zeus21) model EXACTLY. Freed because a
        # fixed knee cannot follow the observed UV LF: Donnan+24's own DPL fits
        # need M* to brighten by 1.12 mag from z = 9 to 12.5 while phi* falls
        # 24x, so a constant-Mc model must under-predict at z >= 11.
        Mc = pow(10., q('log10_Mc') + (q('dlog10Mc_dz') * (z - self.sfe_z_piv)
                                       if self.use_mcz else 0.0))
        fstar = (cosmo.Omega_b() / cosmo.Omega_m()) * np.clip(
            2.0 * eps / (pow(Mh / Mc, -q('alphastar')) + pow(Mh / Mc, -q('betastar'))),
            0, 1.0)
        fduty = np.exp(-self.Matom(z) / Mh)
        return np.log10(Mhdot * fstar * fduty)

    # ---- sigma_MUV(z): inert unless use_dsigma_MUV_dz = True ----
    def sigma_MUV_of_z(self, data, z):
        """sigma_MUV(z), floored, frozen above z_sigma_freeze.

        'acc'    sigma^2 = sigma_MUV^2 + sigma_acc^2 [g(z)/g(z_piv)]^(2 eta),
                 g = (1+z)H(z). No break; the fiducial since 2026-08-26.
        'broken' the legacy sigma + ds max(0, z - sigma_break) form, kept so
                 chains written before then remain reproducible.

        use_dsigma_MUV_dz is now generic: it means "the growth parameter is
        sampled", whichever of the two it is.
        """
        s = (data.mcmc_parameters['sigma_MUV']['current']
             * data.mcmc_parameters['sigma_MUV']['scale'])
        if not self.use_dsigma_MUV_dz:
            return max(self.sigma_MUV_floor, s)
        zf = min(z, self.z_sigma_freeze)
        if self.sigma_z_model == 'acc':
            sa = (data.mcmc_parameters['sigma_acc']['current']
                  * data.mcmc_parameters['sigma_acc']['scale'])
            Om, Or, OL = self.acc_omegas
            E = lambda x: np.sqrt(Om * (1. + x)**3 + Or * (1. + x)**4 + OL)
            g = ((1. + zf) * E(zf)
                 / ((1. + self.z_piv_sigma) * E(self.z_piv_sigma)))
            return max(self.sigma_MUV_floor,
                       float(np.sqrt(s**2 + sa**2
                                     * g**(2. * self.sigma_acc_index))))
        assert self.sigma_z_model == 'broken', self.sigma_z_model
        ds = (data.mcmc_parameters['dsigma_MUV_dz']['current']
              * data.mcmc_parameters['dsigma_MUV_dz']['scale'])
        dz = (max(0., zf - self.sigma_break) if self.sigma_break > 0
              else zf - self.z_piv_sigma)
        return max(self.sigma_MUV_floor, s + ds * dz)

    
    def _build(self, cosmo, data, h, Om):
        """Cosmology-only tables + AP-rescaled data for the current cosmology."""
        nodes, node_tab = {}, {}
        for z1, z2 in self.zbins:
            zk, wv = gl_nodes(z1, z2, h, Om)
            nodes[(z1, z2)] = (zk, wv)
            for z in zk:
                z = round(float(z), 10)
                if z not in node_tab:
                    node_tab[z] = dict(
                        H=np.array([self.HMF(cosmo, data, z, m) for m in self.Mhalos]),
                        Mhdot=(self.alpha_accretion * self.Mhalos * (1. + z)
                               * self.Hub_invyr(cosmo, z)))
        # the tied A_Ha depends on z only, so it is tabulated once per node
        tie = ({z: tied_A_Ha_table(z, self.betainterp, self.dbetadMUVinterp,
                                   self.mag_zp, self.kappaUV, self.aha_tie_kha,
                                   self.aha_tie_k1600, self.aha_tie_es)
                for z in node_tab} if self.use_aha_tie else None)
        raw = self.raw0.copy()
        for i in range(len(raw)):
            z, z1, z2 = raw[i, 0], raw[i, 1], raw[i, 2]
            rc = lambda zz, h_, Om_: volume_quantities(zz, h_, Om_)[0]
            h0, Om0 = self.h_ref, self.Omega_m_ref
            Vr = ((rc(z2, h0, Om0)**3 - rc(z1, h0, Om0)**3)
                  / (rc(z2, h, Om)**3 - rc(z1, h, Om)**3))
            raw[i, [5, 6, 8]] *= Vr
            raw[i, 3] += 2. * np.log10(rc(z, h, Om) / rc(z, h0, Om0))
        return dict(nodes=nodes, node_tab=node_tab, raw=raw, tie=tie)

    def loglkl(self, cosmo, data):
        h, Om = cosmo.h(), cosmo.Omega_m()
        _key = tuple(sorted((k, str(v)) for k, v in data.cosmo_arguments.items()))
        if _key != self._cosmo_key:
            self.C = self._build(cosmo, data, h, Om)
            self._cosmo_key = _key
        C = self.C

        q = lambda n: (data.mcmc_parameters[n]['current']
                       * data.mcmc_parameters[n]['scale'])
        dk, pHa, f_Ha = q('dkappa'), q('p_Ha'), q('f_Ha')

        sigA = q('sigma_A')
        if self.use_aha_tie:
            A1 = rd = None             # the tied law has no A1, r (not declared);
            # qd becomes its LOCAL slope dA/dlogSFR, per node, below
        else:
            A1, qd = q('A1_dust'), q('q_dust')
            rd = q('r_dust') if self.use_rdust else 0.0   # A_Ha z-trend, switchable

        # SFR-stochasticity scatter amplified by f_Ha. CONVENTION (FROZEN, and the
        # one every existing chain was sampled with): f_Ha multiplies the STANDARD
        # DEVIATION, so the variance carries f_Ha**2.
        #   This comment used to say the paper disagreed and instructed the reader
        # to "fix the paper, not this line". The paper draft's scatter equation
        # now writes (f_Ha p_eff sigma_MUV / 2.5)^2, i.e. f_Ha on the standard
        # deviation, which AGREES with this line. The instruction is removed
        # because following it would break a document that is already correct.
        # sHa is per-node because sigma_MUV depends on z.
        mu_of, sHa_of = {}, {}
        for z, tab in C['node_tab'].items():
            logsfr = self.logSFR_of_Mh_vec(cosmo, data, z, self.Mhalos, tab['Mhdot'])
            if self.use_aha_tie:
                # A_Ha tied to A_UV: the mean law and its LOCAL slope dA/dlogSFR,
                # which takes the place of q wherever the fitted law uses it below
                s_t, A_t, dA_t = C['tie'][z]
                A_tied = np.interp(logsfr, s_t, A_t)
                qd = np.interp(logsfr, s_t, dA_t)
                mu_of[z] = (tab['H'],
                            self.kappa_ha_log + dk + self.logsfr_piv_ha
                            + pHa * (logsfr - self.logsfr_piv_ha) - 0.4 * A_tied)
            else:
                mu_of[z] = (tab['H'],
                            logLHa_logSFR(z, logsfr, A1, qd, rd, dk, pHa,
                                          self.kappa_ha_log, self.logsfr_piv_ha,
                                          self.logsfr_piv_dust, self.z_piv))
            sMUV = self.sigma_MUV_of_z(data, z)

            # SFR stochasticity propagates through the FULL derivative of the
            # mean relation, which BENDS where the dust switches on:
            #     d logL/d logSFR = p_Ha - 0.4 dA/dlogSFR = p_Ha - 0.4 q  (A > 0)
            #                                             = p_Ha          (A = 0)
            # Using p_Ha alone over-states the scatter above the threshold by a
            # factor p_Ha / (p_Ha - 0.4 q), which is about two at the fitted
            # slope -- the numeric value quoted here was tied to a superseded
            # q and is left as the formula instead. It smears the bright end and
            # making those bins easier to populate by upscattering than the
            # model's own mean relation allows. Invisible until v7, because
            # every earlier run fitted A_Ha ~ 0 and the bend vanished.
            # (tied law: A_Ha >= 0 is its own pre-floor argument)
            x_dust = (A_tied if self.use_aha_tie else
                      A1 + qd * (logsfr - self.logsfr_piv_dust) + rd * (z - self.z_piv))

            # SMOOTH switch (P2.9, decision P1.3), identical to forecast._p_eff:
            # the bend 0.4 q is weighted by P(X > 0), the fraction of galaxies at
            # this halo mass above the dust switch-on. X scatters by the SFR
            # scatter through q, in quadrature with sigma_A. Reduces to the hard
            # step as the scatter goes to zero, and removes the discontinuity in
            # sigma (hence in the mean luminosity) at the switch-on.
            s_X = np.hypot(qd * sMUV / 2.5, sigA)
            p_eff = pHa - 0.4 * qd * 0.5 * (1. + erf(x_dust / (s_X * np.sqrt(2.))))
            sHa_of[z] = np.sqrt((f_Ha * p_eff * sMUV / 2.5)**2
                                + (0.4 * sd_A_trunc(x_dust, sigA))**2)


        chi2 = 0.
        for r in C['raw']:
            zk, wv = C['nodes'][(r[1], r[2])]
            Lc, w = r[3], r[4]
            m = 0.
            for z, wz in zip(zk, wv):
                H, mu = mu_of[round(float(z), 10)]
                sHa = sHa_of[round(float(z), 10)]

                g = 0.5 * (erf((mu - (Lc - w / 2)) / (sHa * np.sqrt(2)))
                           - erf((mu - (Lc + w / 2)) / (sHa * np.sqrt(2))))
                m += wz * simpson(H * g / w, x=self.Mhalos)
            chi2 += barlow_chi2(m, r[5], r[6], r[8])

        # Optional external anchor on the mean Halpha attenuation. The HaLF
        # constrains only the PRODUCT (L_Ha/SFR)_int x 10^(-0.4 A_Ha), so
        # without this the threshold runs above the data, A_Ha -> 0 and dkappa
        # absorbs the suppression. Covelo-Paz+25 report a median A_Ha = 0.47 mag
        # (SED fitting, validated against JADES DR3 decrements for 86 sources).
        # Evaluated at the sample medians, NOT integrated over the LF: the
        # published number is a median, so comparing a median to a median is the
        # like-for-like statement.
        lnprior = 0.
        if self.use_aha_prior:
            A_mod = A_Ha(self.aha_prior_z, self.aha_prior_logsfr, A1, qd, rd,
                         self.logsfr_piv_dust, self.z_piv)
            lnprior += -0.5 * ((A_mod - self.aha_prior_mean)
                               / self.aha_prior_sigma)**2

        # Optional Gaussian on the Halpha calibration offset dkappa.
        #
        # SWITCHED as of 2026-08-24, and OFF by default. It used to be added to
        # the return value unconditionally, outside any flag, with the width
        # living only in this module's committed .data: config.py
        # could not change it, launch.install() did not write it, no test pinned
        # it, and no tag recorded it. Against a dkappa posterior of width ~0.15
        # an N(0, 0.3) is BINDING -- it pulls the median toward zero and shrinks
        # the error -- so every statement about xi_ion (1 - f_esc) was
        # conditioned on a prior that the paper described as absent.
        #
        # The external A1_dust anchor (use_aha_prior) is what actually breaks
        # the dkappa-A1 degeneracy, so the fiducial should not also lean on
        # this. Setting use_dkappa_prior = True with mean 0 and sigma 0.3
        # reproduces the old behaviour exactly.
        if self.use_dkappa_prior:
            lnprior += -0.5 * ((dk - self.dkappa_prior_mean)
                               / self.dkappa_prior_sigma)**2
        return -0.5 * chi2 + lnprior