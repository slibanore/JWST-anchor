"""Write the two HST UVLF likelihood modules.

They are byte-identical apart from the class name and the redshift cut, so they
are generated from one template rather than maintained as two hand-edited
near-copies. That duplication is forced on us -- MontePython discovers a
likelihood by directory name and each module must be self-contained -- but it
should not also be a place where the two can silently drift.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C                                            # noqa: E402

TEMPLATE = '''########################################################################
# {cls} -- zeus21-v2-native UVLF likelihood (HST-era compilation{zdesc})
# Derived from the certified UVLF_HST_ST_model1 (Sabti+ GALLUMI), with the SFR
# backbone replaced by the zeus21-v2 parametrization. The observational layer
# (Overzier undusting, Alcock-Paczynski, the error floor, the sigma_MUV kernel)
# is unchanged.
#
# Both AP_effect and HMF read cosmology from the CLASS object directly, never
# from data.mcmc_parameters. That is required: every cosmological parameter is
# held FIXED (proposal sigma = 0), so the mcmc_parameters entries carry start
# values rather than a sampled state.
#
# SELF-CONTAINED, and every convention comes from the .data file, written at
# launch from config.py. Nothing here is a literal.
########################################################################

from likelihood_class import Likelihood

import numpy as np
from scipy.interpolate import PchipInterpolator
try:
    from scipy.integrate import simps
except ImportError:
    from scipy.integrate import simpson as simps
from scipy.special import erf


class {cls}(Likelihood):

    def __init__(self, path, data, command_line):

        Likelihood.__init__(self, path, data, command_line)

        self.points, self.weights = np.polynomial.legendre.leggauss(25)

        minError = self.minError      # blank field: no lensing systematic
        self.UVLF_HST = np.loadtxt(data.path["data"] + "/UVLF/UVLF_HST.txt")
        self.UVLF_HST[:, 4] = np.array(
            list(map(max, zip(minError * self.UVLF_HST[:, 3], self.UVLF_HST[:, 4])))
        )
{zcut}        self.zs = np.unique(self.UVLF_HST[:, 0])

        betadata = np.loadtxt(
            data.path["data"] + "/UVLF/Beta_parameters.txt", unpack=True
        )
        self.betainterp = PchipInterpolator(betadata[0], betadata[1])
        self.dbetadMUVinterp = PchipInterpolator(betadata[0], betadata[2])
        self.zmax_beta = float(betadata[0][-1])

        # Undusting shifts each bin centre and changes its width, so the number
        # density and its error rescale by the width ratio.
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

        # Mass grid starts at 1e7, not 1e8: the fduty cutoff Matom(z~7) ~ 1.2e8
        # Msun sits at the old grid edge and would truncate the faint end.
        self.Mhalos = np.geomspace(1e7, 1e14, 1000)

        self._cosmo_key, self._hmf_cache = None, {{}}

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

    def AP_effect(self, cosmo, data):
        """Rescale the published number densities and magnitudes from the frame
        the data are quoted in (h_HST, Omega_m_HST) to the sampled cosmology."""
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
        """<MUV>(Mh), vectorized over the whole mass grid. Nothing here touches
        CLASS, which is what retires GALLUMI's per-mass loop."""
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
        'broken' the legacy sigma + ds max(0, z - sigma_break) form, kept so
                 earlier chains remain reproducible.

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

        self.AP_effect(cosmo, data)

        # The HMF is cosmology-only, so it is cached until the cosmology moves.
        _key = tuple(sorted((k, str(v)) for k, v in data.cosmo_arguments.items()))
        if getattr(self, "_cosmo_key", None) != _key:
            self._cosmo_key = _key
            self._hmf_cache = {{}}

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
'''

ZCUT = ('        # z below the cut only: above it the same sky is covered far\n'
        '        # deeper by JWST, and those data enter through UVLF_JWST_ST_Z21.\n'
        '        self.UVLF_HST = self.UVLF_HST[self.UVLF_HST[:, 0] '
        '< self.hst_zle8_cut]\n')

MODULES = {'UVLF_HST_ST_Z21': (', all z', ''),
           'UVLF_HST_zle8_ST_Z21': (', z < hst_zle8_cut', ZCUT)}


def render(cls):
    """The source of one module, without writing it (tests compare it with the
    file on disk)."""
    zdesc, zcut = MODULES[cls]
    return TEMPLATE.format(cls=cls, zdesc=zdesc, zcut=zcut)


if __name__ == '__main__':
    # config.LIK_SRC, so this script works wherever it is placed in the tree.
    # Writes only when RUN, never on import.
    for cls in MODULES:
        path = os.path.join(C.LIK_SRC, cls, '__init__.py')
        open(path, 'w').write(render(cls))
        print('wrote', path)