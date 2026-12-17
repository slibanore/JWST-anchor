########################################################################
# UVLF_JWST_ST_Z21 -- zeus21-v2-native JWST-era UVLF likelihood
# (Donnan+24 z=9-12.5, Bouwens+22 HFF lensed z~3.8/4.9, GLIMPSE z~7).
#
# HOW EACH DATASET IS COMPARED TO THE MODEL. The right quantity is the model
# weighted by dV/dz x completeness(z). That reduces to a flat dV/dz average when
# the selection is near-uniform across the window, and to a single node at the
# authors' effective redshift when it is peaked:
#   dset 1 Donnan+24  photometric bins of dz = 1 (2 for the top bin) with
#                     completeness already in V_max -> volume-averaged, 2-node
#                     Gauss-Legendre for dz <= 1.01, else 3.
#   dset 2 Bouwens+22 dropout selection over 2.5 < z < 5.0 and 4.0 < z < 6.0,
#                     strongly peaked; the authors quote <z> = 3.8 and 4.9
#                     -> single node at z_eff.
#   dset 3 GLIMPSE    F090W dropout over 6 < z < 9 peaked near 7; a flat volume
#                     average sits at <z> ~ 7.4 and would bias the comparison
#                     ~0.08 dex low -> single node at z_eff = 7.0.
# The window edges are carried for the Alcock-Paczynski shell, which uses the
# full selection volume in every case.
#
# SELF-CONTAINED, and every convention config owns comes from the .data file,
# written at launch from config.py.
########################################################################

from likelihood_class import Likelihood

import numpy as np
from scipy.interpolate import PchipInterpolator
try:
    from scipy.integrate import simps
except ImportError:
    from scipy.integrate import simpson as simps
from scipy.special import erf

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

class UVLF_JWST_ST_Z21(Likelihood):

    def __init__(self, path, data, command_line):

        Likelihood.__init__(self, path, data, command_line)

        self.points, self.weights = np.polynomial.legendre.leggauss(25)

        # 9 columns: z_eff z1 z2 MUV width Phi sigma_plus dset sigma_minus
        self.UVLF_JWST = np.loadtxt(data.path["data"] + "/UVLF/UVLF_JWST.txt")

        # Dataset selection. Filtering HERE -- before the error floor, the
        # undusting and the node build -- keeps every downstream array
        # consistent by construction.
        _keep = np.isin(self.UVLF_JWST[:, 7].astype(int), self.dataset_ids)
        assert _keep.sum() > 0, "dataset_ids selects no UVLF_JWST rows"
        self.UVLF_JWST = self.UVLF_JWST[_keep]

        # Per-dataset error floor. The LENSED sets carry published errors that
        # OMIT the magnification-map systematic: B22 say so for their Table 4,
        # and Atek+26 quote identical errors for three lensing models differing
        # by up to 0.38 dex. minError_lensed is a deliberate round-up of the
        # measured GLIMPSE spread, covering the sets whose magnification
        # systematic is not quantified (see config.MIN_ERROR_LENSED).
        _floor = np.where(np.isin(self.UVLF_JWST[:, 7].astype(int), self.lensed_ids),
                          self.minError_lensed, self.minError)
        for k in (6, 8):                 # sigma_plus, sigma_minus: each side floored
            self.UVLF_JWST[:, k] = np.maximum(_floor * self.UVLF_JWST[:, 5],
                                              self.UVLF_JWST[:, k])

        betadata = np.loadtxt(
            data.path["data"] + "/UVLF/Beta_parameters.txt", unpack=True
        )
        self.betainterp = PchipInterpolator(betadata[0], betadata[1])
        self.dbetadMUVinterp = PchipInterpolator(betadata[0], betadata[2])
        self.zmax_beta = float(betadata[0][-1])

        # Undusting at z_eff, the same block as the HST modules.
        dust_corr, bin_corr, LF_corr = [], [], []
        for item in self.UVLF_JWST:
            z, MUV, bin_width = item[0], item[3], item[4]
            new_bin_width = (bin_width - self.AUV(z, MUV + bin_width / 2)
                             + self.AUV(z, MUV - bin_width / 2))
            dust_corr.append(self.AUV(z, MUV))
            bin_corr.append(new_bin_width)
            LF_corr.append(bin_width / new_bin_width)
        self.UVLF_JWST[:, 3] -= np.array(dust_corr)
        self.UVLF_JWST[:, 4] = np.array(bin_corr)
        self.UVLF_JWST[:, 5] *= np.array(LF_corr)
        self.UVLF_JWST[:, 6] *= np.array(LF_corr)
        self.UVLF_JWST[:, 8] *= np.array(LF_corr)

        # Gauss-Legendre nodes per row: see the header for which datasets are
        # volume-averaged and why.
        self.row_nodes, self.row_glw = [], []
        for r in self.UVLF_JWST:
            z_eff, z1, z2, dset = r[0], r[1], r[2], int(r[7])
            if dset != 1:
                self.row_nodes.append(np.array([z_eff]))
                self.row_glw.append(np.array([1.0]))
            else:
                n = 2 if (z2 - z1) <= 1.01 else 3
                x, glw = np.polynomial.legendre.leggauss(n)
                self.row_nodes.append((z2 - z1) / 2.0 * x + (z2 + z1) / 2.0)
                self.row_glw.append(glw)
        self.z_nodes = sorted({np.round(z, 10) for nodes in self.row_nodes for z in nodes})

        self.Mhalos = np.geomspace(1e7, 1e14, 1000)
        self._cosmo_key, self._hmf_cache = None, {}

        return

    def betaAverage(self, z, MUV):
        if MUV < -19.5:
            return self.dbetadMUVinterp(z) * (MUV + 19.5) + self.betainterp(z)
        return (self.betainterp(z) + 2.33) * np.exp(
            (self.dbetadMUVinterp(z) * (MUV + 19.5)) / (self.betainterp(z) + 2.33)
        ) - 2.33

    def AUV(self, z, MUV):
        """Overzier+11 IRX-beta attenuation, applied to UNDUST the data.

        The middle term is the log-normal moment correction for the scatter in
        beta at fixed MUV: it is worth 0.228 mag and moves the slope at which the
        correction vanishes from beta = -2.193 to -2.303.

        The beta tabulation (Bouwens+14 Table 3) ends at z = 8.
        use_dustz = False leaves the data uncorrected above it, which makes the
        treatment discontinuous where the JWST-era bins are; use_dustz = True
        sets beta(z > 8) = beta(z = 8).

        use_dust_cullen = True (needs use_dustz) uses the JWST slopes instead:
        at z >= 9, beta = beta_19(z) - 0.15 (MUV + 19), Cullen+24 Table 5:
        beta(MUV = -19) = -2.19, -2.45, -2.64 for 7.5-10, 10-11, 11-12, placed
        at z = 9.0, 10.4, 11.6 (the last two the bin medians of their Table 3),
        linear in z between and held outside; linear in z between beta(z = 8)
        and that at z = 9.
        """
        if z < 2.5:
            return 0.0
        if z > self.zmax_beta:
            if not self.use_dustz:
                return 0.0
            beta = self.betaAverage(self.zmax_beta, MUV)
            if self.use_dust_cullen:
                beta_c = (np.interp(z, (9.0, 10.4, 11.6), (-2.19, -2.45, -2.64))
                          - 0.15 * (MUV + 19.0))
                w = min(1.0, (z - self.zmax_beta) / (9.0 - self.zmax_beta))
                beta = (1.0 - w) * beta + w * beta_c
        else:
            beta = self.betaAverage(z, MUV)
        sigmabeta = 0.34
        return max(0.0, 4.54 + 0.2 * np.log(10) * (2.07**2) * (sigmabeta**2)
                   + 2.07 * beta)

    def rcomoving(self, z, Omega_m, h):
        return (self.c * self.integrator(
            lambda x: 1 / np.sqrt(Omega_m * np.power(1 + x, 3) + 1.0 - Omega_m),
            0.0, z) / (100.0 * h))

    def integrator(self, f, a, b):
        sub, add = (b - a) / 2.0, (b + a) / 2.0
        if sub == 0:
            return 0.0
        return sub * np.dot(f(sub * self.points + add), self.weights)

    def dVdz(self, z, Omega_m, h):
        """Comoving volume element; constant prefactors cancel in the
        normalized weighted averages below."""
        return (self.rcomoving(z, Omega_m, h) ** 2
                / np.sqrt(Omega_m * np.power(1 + z, 3) + 1.0 - Omega_m))

    # ===== zeus21-v2 backbone: verbatim duplication of sfrd.py / cosmology.py =
    # Conventions are Z21, NOT GALLUMI: alphastar/betastar are SIGN-FLIPPED,
    # with fstar ~ 1/[(M/Mc)^-alpha + (M/Mc)^-beta]. eps(z) and Mc(z) pivot at
    # self.sfe_z_piv, which config sets to zeus21's own AstroParams._zpivot.
    # SFR = Mhdot_exp * fstar * fduty; no Q, no growth factors, no per-step
    # sigma pass -- the astro evaluation is pure numpy.

    def Matom(self, z):
        return 3.3e7 * pow((1. + z) / 21., -3. / 2)

    def Hub_invyr(self, cosmo, z):
        Hkms = cosmo.h() * 100. * np.sqrt(cosmo.Omega_m() * pow(1. + z, 3)
               + cosmo.Omega_r() * pow(1. + z, 4) + cosmo.Omega_Lambda())
        return Hkms / self.MpcToKm * self.yrTos

    def MUV_of_Mh_vec(self, cosmo, data, z, Mh):
        """<MUV>(Mh), vectorized over the whole mass grid, unlike GALLUMI's
        per-mass loop. Nothing here touches CLASS."""
        q = lambda n: (data.mcmc_parameters[n]['current']
                       * data.mcmc_parameters[n]['scale'])
        eps = pow(10., q('log10_epsstar')) * pow(10., q('dlog10epsstardz')
                                                 * (z - self.sfe_z_piv))
        # Mc(z), switchable. use_mcz = False reproduces the constant-Mc (zeus21)
        # model EXACTLY. Freed because a fixed knee cannot follow the observed UV
        # LF: Donnan+24's own DPL fits need M* to brighten by 1.12 mag from
        # z = 9 to 12.5 while phi* falls 24x.
        Mc = pow(10., q('log10_Mc') + (q('dlog10Mc_dz') * (z - self.sfe_z_piv)
                                       if self.use_mcz else 0.0))
        fstar = (cosmo.Omega_b() / cosmo.Omega_m()) * np.clip(
            2.0 * eps / (pow(Mh / Mc, -q('alphastar')) + pow(Mh / Mc, -q('betastar'))),
            0, 1.0)                                    # fstarmax = 1.0, fixed
        fduty = np.exp(-self.Matom(z) / Mh)
        Mhdot = (self.alpha_accretion * Mh * (1. + z) * self.Hub_invyr(cosmo, z))
        SFR = Mhdot * fstar * fduty
        return -2.5 * np.log10(SFR / self.kappaUV) + self.mag_zp

    def HMF(self, cosmo, data, z, M):
        """Sheth-Tormen from the CLASS sigma. Massless neutrinos, so
        sigma == sigma_cb; the dsigma/dM step is RELATIVE, as in zeus21 v2."""
        rhoM = pow(cosmo.h(), 2) * cosmo.Omega_m() * self.rho_crit
        deps = 0.01
        sigma = cosmo.sigma(pow(3.0 * M / (4.0 * np.pi * rhoM), 1.0 / 3), z)
        dsigmadM = (
            cosmo.sigma(pow(3.0 * M * (1 + deps) / (4.0 * np.pi * rhoM), 1.0 / 3), z)
            - cosmo.sigma(pow(3.0 * M * (1 - deps) / (4.0 * np.pi * rhoM), 1.0 / 3), z)
        ) / (M * 2.0 * deps)
        nutilde = np.sqrt(self.aST) * self.deltaST / sigma
        return (-self.AST * np.sqrt(2. / np.pi) * nutilde
                * (1. + pow(nutilde, -2.0 * self.pST)) * np.exp(-pow(nutilde, 2) / 2.0)
                * (rhoM / (M * sigma)) * dsigmadM)

    def sigma_MUV_of_z(self, data, z):
        """sigma_MUV(z), floored and frozen above z_sigma_freeze.

        'acc'    sigma^2 = sigma_MUV^2 + sigma_acc^2 [g(z)/g(z_piv)]^(2 eta),
                 g = (1+z)H(z). No break; the fiducial.
        'broken' the alternative sigma + ds max(0, z - sigma_break) form, not
                 used in the paper.

        use_dsigma_MUV_dz means "the growth parameter is sampled or pinned",
        whichever of the two it is. The floor applies in every branch, including
        that one, so a constant-scatter run and a growth run agree in the limit.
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

    def first_integrand(self, MUV, width, MUV_av, sigma_MUV):
        return 0.5 * (
            erf((MUV_av - MUV + width / 2.0) / (sigma_MUV * np.sqrt(2)))
            - erf((MUV_av - MUV - width / 2.0) / (sigma_MUV * np.sqrt(2))))

    def loglkl(self, cosmo, data):
        Omega_m = cosmo.Omega_m()
        hubble = cosmo.h()

        # The HMF is cosmology-only, so it is cached until the cosmology moves.
        _key = tuple(sorted((k, str(v)) for k, v in data.cosmo_arguments.items()))
        if getattr(self, "_cosmo_key", None) != _key:
            self._cosmo_key = _key
            self._hmf_cache = {}

        # Alcock-Paczynski: the volume ratio uses each row's full selection
        # shell [z_min, z_max], the magnitude shift its z_eff.
        dat = self.UVLF_JWST.copy()
        for i in range(len(dat)):
            z_eff, z1, z2 = dat[i, 0], dat[i, 1], dat[i, 2]
            Vratio = (
                self.rcomoving(z2, self.Omega_m_fid, self.h_fid) ** 3
                - self.rcomoving(z1, self.Omega_m_fid, self.h_fid) ** 3
            ) / (
                self.rcomoving(z2, Omega_m, hubble) ** 3
                - self.rcomoving(z1, Omega_m, hubble) ** 3
            )
            dat[i, [5, 6, 8]] *= Vratio
            dat[i, 3] -= 5.0 * np.log10(
                self.rcomoving(z_eff, Omega_m, hubble)
                / self.rcomoving(z_eff, self.Omega_m_fid, self.h_fid))

        HMFs, MUV_avs = {}, {}
        for z in self.z_nodes:
            if z not in self._hmf_cache:
                self._hmf_cache[z] = np.array(
                    [self.HMF(cosmo, data, z, m) for m in self.Mhalos])
            HMFs[z] = self._hmf_cache[z]
            MUV_avs[z] = self.MUV_of_Mh_vec(cosmo, data, z, self.Mhalos)

        sig_of = {z: self.sigma_MUV_of_z(data, z) for z in self.z_nodes}
        chisq = 0.0
        for i in range(len(dat)):
            MUV, width, Phi_data = dat[i, 3], dat[i, 4], dat[i, 5]
            sp, sm = dat[i, 6], dat[i, 8]
            nodes, glw = self.row_nodes[i], self.row_glw[i]
            if len(nodes) == 1:
                z = np.round(nodes[0], 10)
                model = simps(
                    HMFs[z] * self.first_integrand(MUV, width, MUV_avs[z],
                    sig_of[z]) / width, self.Mhalos)
            else:
                phis = np.array([
                    simps(HMFs[np.round(z, 10)]
                          * self.first_integrand(MUV, width, MUV_avs[np.round(z, 10)],
                        sig_of[np.round(z, 10)]) / width,
                          self.Mhalos)
                    for z in nodes])
                w_vol = glw * np.array([self.dVdz(z, Omega_m, hubble) for z in nodes])
                model = np.dot(w_vol, phis) / np.sum(w_vol)
            chisq += barlow_chi2(model, Phi_data, sp, sm)

        return -0.5 * chisq