########################################################################
# UVLF_HST_zle8_ST_Z21 -- Zeus21-v2-native UVLF likelihood (HST, z<8.5)
# Derived from the certified UVLF_HST_zle8_ST_model1 (Sabti+ GALLUMI), with the SFR backbone
# replaced by the zeus21-v2 parametrization (z21_step0B-certified formulas).
# Observational layer (dust/AUV, AP, 20%% floor, sigma_MUV kernel) UNCHANGED.
# Both AP_effect and HMF read cosmology from the CLASS object directly, never
# from data.mcmc_parameters. That is required here: EVERY cosmological parameter
# is held FIXED (proposal sigma = 0 in the .param file), so the mcmc_parameters
# entries carry start values rather than a sampled state. Reading from the CLASS
# object keeps the module correct either way.
########################################################################

from likelihood_class import Likelihood

import numpy as np
from scipy.interpolate import PchipInterpolator
try:
    from scipy.integrate import simps
except ImportError:
    from scipy.integrate import simpson as simps
from scipy.special import erf


class UVLF_HST_zle8_ST_Z21(Likelihood):

    def __init__(self, path, data, command_line):

        Likelihood.__init__(self, path, data, command_line)

        self.points, self.weights = np.polynomial.legendre.leggauss(25)

        minError = self.minError      # blank field: no lensing systematic
        self.UVLF_HST = np.loadtxt(data.path["data"] + "/UVLF/UVLF_HST.txt")
        self.UVLF_HST[:, 4] = np.array(
            list(map(max, zip(minError * self.UVLF_HST[:, 3], self.UVLF_HST[:, 4])))
        )
        # z <= 8 only: at z >= 9 the same sky is covered far deeper by JWST;
        # the JWST-era data enter through UVLF_JWST_ST_Z21.
        self.UVLF_HST = self.UVLF_HST[self.UVLF_HST[:, 0] < 8.5]
        self.zs = np.unique(self.UVLF_HST[:, 0])

        betadata = np.loadtxt(
            data.path["data"] + "/UVLF/Beta_parameters.txt", unpack=True
        )
        self.betainterp = PchipInterpolator(betadata[0], betadata[1])
        self.dbetadMUVinterp = PchipInterpolator(betadata[0], betadata[2])
        # beta tabulation range and its blueing rate, both READ FROM THE FILE
        # so the extrapolation cannot drift from the data it continues.
        self.zmax_beta = float(betadata[0][-1])
        self.dbeta_dz = float((betadata[1][-1] - betadata[1][-2])
                              / (betadata[0][-1] - betadata[0][-2]))

        dust_corr, bin_corr, LF_corr = [], [], []
        for item in self.UVLF_HST:
            z, MUV, bin_width = item[0], item[1], item[2]
            new_bin_width = (bin_width - self.AUV(z, MUV + bin_width / 2)
                             + self.AUV(z, MUV - bin_width / 2))
            dust_corr.append(self.AUV(z, MUV))
            bin_corr.append(new_bin_width)
            LF_corr.append(bin_width / new_bin_width)

        self.UVLF_HST[:, 1] -= np.array(dust_corr)
        self.UVLF_HST[:, 2] = np.array(bin_corr)
        self.UVLF_HST[:, 3] *= np.array(LF_corr)
        self.UVLF_HST[:, 4] *= np.array(LF_corr)

        # extended to 1e7 (was 1e8): the new fduty cutoff Matom(z~7) ~ 1.2e8 Msun
        # sits right at the old grid edge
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

        The beta tabulation (Bouwens+14 Table 3) ends at z = 8. Two treatments:

        use_dustz = False  no correction above z = 8. This was the default while
            the fit stopped at z ~ 8; with JWST-era data to z = 12.5 it makes the
            treatment DISCONTINUOUS -- the model predicts intrinsic M_UV and is
            compared against undusted data below the cut and attenuated data
            above it.

        use_dustz = True   extrapolate the SAME relation. beta(-19.5) continues
            with the slope measured in the last tabulated interval, and
            dbeta/dMUV is held at its z = 8 value (the tabulated values show no
            trend: -0.20, -0.11, -0.14, -0.20, -0.20, -0.15). Both are read from
            the data file, not hardcoded.

        The extrapolation is not tuned to the residuals: the blueing rate comes
        from z <= 8 data alone. Because bright galaxies are reddest, they blue
        fastest and cross the A_UV = 0 threshold (beta = -2.303) first, so the
        correction is ~0.7 mag at the z = 9 bright end and fades with redshift.
        At M_UV = -19.5 it gives beta = -2.21 to -2.49 over z = 9-12.5, which
        brackets the median beta = -2.2 measured for JADES z ~ 9-12 dropouts --
        an independent check, not an input.
        """
        if z < 2.5:
            return 0.0
        if z > self.zmax_beta:
            if not self.use_dustz:
                return 0.0
            beta = self.betaAverage(self.zmax_beta, MUV) \
                + self.dbeta_dz * (z - self.zmax_beta)
        else:
            beta = self.betaAverage(z, MUV)
        sigmabeta = 0.34
        return max(0.0, 4.54 + 0.2 * np.log(10) * (2.07**2) * (sigmabeta**2)
                   + 2.07 * beta)  # Overzier 2011


    def rcomoving(self, z, Omega_m, h):
        return (self.c * self.integrator(
            lambda x: 1 / np.sqrt(Omega_m * np.power(1 + x, 3) + 1.0 - Omega_m),
            0.0, z) / (100.0 * h))

    def integrator(self, f, a, b):
        sub, add = (b - a) / 2.0, (b + a) / 2.0
        if sub == 0:
            return 0.0
        return sub * np.dot(f(sub * self.points + add), self.weights)

    def AP_effect(self, cosmo, data):
        deltaz = 0.5
        Omega_m, hubble = cosmo.Omega_m(), cosmo.h()
        self.UVLF_data = self.UVLF_HST.copy()
        for z in self.zs:
            Vratio = (
                np.power(self.rcomoving(z + deltaz, self.Omega_m_HST, self.h_HST), 3)
                - np.power(self.rcomoving(z - deltaz, self.Omega_m_HST, self.h_HST), 3)
            ) / (
                np.power(self.rcomoving(z + deltaz, Omega_m, hubble), 3)
                - np.power(self.rcomoving(z - deltaz, Omega_m, hubble), 3)
            )
            self.UVLF_data[self.UVLF_data[:, 0] == z, 3:] *= Vratio
            self.UVLF_data[self.UVLF_data[:, 0] == z, 1] = self.UVLF_data[
                self.UVLF_data[:, 0] == z, 1] - 5.0 * np.log10(
                self.rcomoving(z, Omega_m, hubble)
                / self.rcomoving(z, self.Omega_m_HST, self.h_HST))

    # ===== Zeus21-v2 backbone: verbatim duplication, certified by z21_step0B =====
    # Conventions (Z21, NOT GALLUMI): alphastar/betastar SIGN-FLIPPED
    # (fstar ~ 1/[(M/Mc)^-alpha + (M/Mc)^-beta], vanilla alpha=+0.5, beta=-0.5);
    # eps(z) = 10^log10_epsstar * 10^(dlog10epsstardz*(z-8)), pivot z=8 FIXED;
    # Mc(z) OPTIONAL (use_mcz); SFR = Mhdot_exp * fstar * fduty. NO Q, NO growth factors,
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
        eps = pow(10., q('log10_epsstar')) * pow(10., q('dlog10epsstardz') * (z - 8.0))
        # Mc(z) = Mc * 10^(dlog10Mc_dz (z - 8)), switchable. use_mcz = False
        # reproduces the constant-Mc (zeus21) model EXACTLY. Freed because a
        # fixed knee cannot follow the observed UV LF: Donnan+24's own DPL fits
        # need M* to brighten by 1.12 mag from z = 9 to 12.5 while phi* falls
        # 24x, so a constant-Mc model must under-predict at z >= 11.
        Mc = pow(10., q('log10_Mc') + (q('dlog10Mc_dz') * (z - 8.0)
                                       if self.use_mcz else 0.0))
        fstar = (cosmo.Omega_b() / cosmo.Omega_m()) * np.clip(
            2.0 * eps / (pow(Mh / Mc, -q('alphastar')) + pow(Mh / Mc, -q('betastar'))),
            0, 1.0)                                    # fstarmax = 1.0, fixed in zeus21 v2
        fduty = np.exp(-self.Matom(z) / Mh)
        Mhdot = (self.alpha_accretion * Mh * (1. + z) * self.Hub_invyr(cosmo, z))
        SFR = Mhdot * fstar * fduty
        return -2.5 * np.log10(SFR / self.kappaUV) + 51.63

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
            return s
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

        self.AP_effect(cosmo, data)

        _key = tuple(sorted((k, str(v)) for k, v in data.cosmo_arguments.items()))
        if getattr(self, "_cosmo_key", None) != _key:
            self._cosmo_key = _key
            self._hmf_cache = {}

        chisq = 0
        for z in self.zs:
            if z not in self._hmf_cache:
                self._hmf_cache[z] = np.array(
                    [self.HMF(cosmo, data, z, mass) for mass in self.Mhalos])
            HMFs = self._hmf_cache[z]

            MUV_avs = self.MUV_of_Mh_vec(cosmo, data, z, self.Mhalos)
            sig_z = self.sigma_MUV_of_z(data, z)

            for item in self.UVLF_data[self.UVLF_data[:, 0] == z, 1:]:
                MUV, width, UVLF_data, UVLF_error = item
                second_integrand = (HMFs * self.first_integrand(
                    MUV, width, MUV_avs, sig_z) / width)
                
                chisq += ((simps(second_integrand, self.Mhalos) - UVLF_data)
                          / UVLF_error) ** 2


        return -0.5 * chisq