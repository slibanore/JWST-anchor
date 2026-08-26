########################################################################
# UVLF_JWST_ST_Z21 -- Zeus21-v2-native JWST-era UVLF likelihood
# (Donnan+24 z=9-12.5, Bouwens+22 HFF lensed z~3.8/4.9, GLIMPSE z~7).
# loglkl is VERBATIM the certified UVLF_JWST_ST_model1 loop (per-row AP shells,
# round(z,10) node keys, dV/dz-weighted GL averaging -- reproduced the chain
# -lnL to the last digit in the xcheck) with only the backbone call swapped.
# __init__ is REBUILT (the installed original was not available verbatim):
# undusting follows the HST modules' certified block, applied at z_eff; GL
# nodes use the 2/3-node rule (dz<=1.01 -> 2). ONE-TIME VERIFICATION REQUIRED:
# diff the processed self.UVLF_JWST + row_nodes against the old installed
# module before first launch (step2 harness does this if the old tree is
# reachable; otherwise paste the old __init__ data-prep block).
########################################################################

from likelihood_class import Likelihood

import numpy as np
from scipy.interpolate import PchipInterpolator
try:
    from scipy.integrate import simps
except ImportError:
    from scipy.integrate import simpson as simps
from scipy.special import erf


class UVLF_JWST_ST_Z21(Likelihood):

    def __init__(self, path, data, command_line):

        Likelihood.__init__(self, path, data, command_line)

        self.points, self.weights = np.polynomial.legendre.leggauss(25)

        # 8 columns: z_eff z1 z2 MUV width Phi err dset(1=Donnan,2=B22,3=GLIMPSE)
        # NOTE a local `minError = 0.2` sat here until 2026-08-24. It was DEAD --
        # the floor below reads self.minError from the .data -- but it looked
        # authoritative, and the convention test greps for `self.minError\w*`
        # so it could not see it. The floors come from config via install().
        self.UVLF_JWST = np.loadtxt(data.path["data"] + "/UVLF/UVLF_JWST.txt")

        # dataset selection (lensed flag): 1 = Donnan blank-field, 2 = Bouwens+22
        # HFF LENSED, 3 = GLIMPSE LENSED. dataset_ids comes from the .data file.
        # Filtering HERE -- before the error floor, the undusting and the GL node
        # build -- keeps every downstream array consistent by construction.
        _keep = np.isin(self.UVLF_JWST[:, 7].astype(int), self.dataset_ids)
        assert _keep.sum() > 0, "dataset_ids selects no UVLF_JWST rows"
        self.UVLF_JWST = self.UVLF_JWST[_keep]

        # Per-dataset error floor. The LENSED sets (2 = Bouwens+22 HFF,
        # 3 = GLIMPSE) carry published errors that OMIT the magnification-map
        # systematic -- B22 say so for their Table 4, and Atek+26 quote
        # identical errors for three lensing models differing by up to 0.38 dex.
        # minError_lensed is the 1-sigma equivalent of that measured spread.
        _floor = np.where(np.isin(self.UVLF_JWST[:, 7].astype(int), self.lensed_ids),
                          self.minError_lensed, self.minError)
        self.UVLF_JWST[:, 6] = np.maximum(_floor * self.UVLF_JWST[:, 5],
                                          self.UVLF_JWST[:, 6])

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

        # undusting at z_eff -- same certified block as the HST modules, JWST columns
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

        # GL nodes per row: Donnan (dset==1) is volume-averaged over its [z1,z2]
        # window (2-node GL for dz<=1.01, else 3-node); EVERY other dataset is
        # evaluated at a single node z_eff (B22 dset=2; GLIMPSE dset=3 in the
        # step1-produced file -- its own evaluation flag forbids flat-volume
        # averaging over the wide 6<z<9 window).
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

    def dVdz(self, z, Omega_m, h):
        # comoving volume element (constant prefactors omitted -- cancel in the
        # normalized weighted averages below)
        return (self.rcomoving(z, Omega_m, h) ** 2
                / np.sqrt(Omega_m * np.power(1 + z, 3) + 1.0 - Omega_m))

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
        Omega_m = cosmo.Omega_m()
        hubble = cosmo.h()

        _key = tuple(sorted((k, str(v)) for k, v in data.cosmo_arguments.items()))
        if getattr(self, "_cosmo_key", None) != _key:
            self._cosmo_key = _key
            self._hmf_cache = {}

        # AP correction (per-row shell [z_min, z_max]; magnitude shift at z_eff)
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
            dat[i, 5:7] *= Vratio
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
            MUV, width, Phi_data, Phi_err = dat[i, 3], dat[i, 4], dat[i, 5], dat[i, 6]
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
            chisq += ((model - Phi_data) / Phi_err) ** 2

        return -0.5 * chisq