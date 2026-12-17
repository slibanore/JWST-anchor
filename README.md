# A unified galaxy model for UV and H$\alpha$ emission at z>4 from JWST to Roman and SPHEREx

Code, data and posterior chains for **Libanore et al. (2026)**, arXiv:[2612.XXXXX](https://arxiv.org/abs/XXXX.XXXXX) <!-- TODO: arXiv link -->.

The model connects star formation in dark-matter halos to three JWST-era observables at $4 \lesssim z \lesssim 12.5$: the rest-UV luminosity function, the H&alpha; luminosity function and the Balmer decrement of individual galaxies. It is calibrated with MontePython at fixed Planck 2018 cosmology. Its star-formation backbone is written in the conventions of [zeus21](https://github.com/JulianBMunoz/Zeus21), so a posterior draw can be passed unmodified to zeus21 and [oLIMpus](https://github.com/slibanore/oLIMpus). The repository also contains the two forecasts of the paper: the UV luminosity function from Roman imaging, and the H&alpha; intensity-mapping power spectrum from SPHEREx.

summary.png

---

## The model in one paragraph

**Backbone** (UV luminosity function). The star-formation rate is the exponential halo accretion rate times a double-power-law efficiency in $M_h/M_c$ (with a redshift-dependent normalisation) and a duty cycle. Halo abundances come from a Sheth–Tormen mass function computed with CLASS. $M_{\rm UV}$ scatters log-normally about its mean, and the scatter grows with the specific accretion rate $(1+z)H(z)$. The UV data are dust-corrected with the Overzier+11 relation (Bouwens+14 $\beta$ up to $z=8$, Cullen+24 $\beta$ above).

**H&alpha; sector.** $L_{\rm H\alpha}$ is a power law in SFR with a free normalisation offset and slope. The attenuation $A_{\rm H\alpha}=\max[0,\,A_1+q(\log{\rm SFR}-1)+r(z-5)]$ has an intrinsic scatter, and the SFR scatter of the lines differs from that of the UV by a free factor.

**Balmer decrement.** Case B plus a redshift trend, reddened by the same $A_{\rm H\alpha}$. It breaks the degeneracy between the H&alpha; normalisation and the dust.

The joint baseline samples 15 parameters: 7 for the backbone and 8 for the H&alpha; sector. The [O III]/H&beta; and [O II]/H&beta; ratios are calibrated separately against SFR, for the forecasts.

## Data

| observable | data set | redshift | in the baseline | file in `data_jwst/` |
|---|---|---|---|---|
| UV LF | HST compilation, Bouwens+21 ([2102.07775](https://arxiv.org/abs/2102.07775)) | 4–10 | yes, $z<8.5$ | `UVLF_HST.txt` |
| UV LF | Donnan+24, blank field ([2403.03171](https://arxiv.org/abs/2403.03171)) | 9–12.5 | yes | `uvlf_donnan24.txt` |
| UV LF | Bouwens+22, HFF lensed ([2205.11526](https://arxiv.org/abs/2205.11526)) | ~3.8, 4.9 | no (variant) | `uvlf_bouwens22.txt` |
| UV LF | Atek+26, GLIMPSE lensed ([2604.23823](https://arxiv.org/abs/2604.23823)) | ~7 | no (variant) | `uvlf_atek26.txt` |
| H&alpha; LF | Covelo-Paz+25, blank field ([2409.17241](https://arxiv.org/abs/2409.17241)) | 4.45, 5.3, 6.15 | yes | `half_covelopaz25.txt` |
| H&alpha; LF | Fu+25, MAGNIF lensed ([2503.03829](https://arxiv.org/abs/2503.03829)) | ~4.5, 6.3 | yes | `half_fu25.txt` |
| Balmer decrement | Sandles+24, JADES ([2306.03931](https://arxiv.org/abs/2306.03931)) | 4.0–6.9 | yes | `sandles_decrement_data.txt` |
| Balmer decrement | Tsujita+25, ALPINE-CRISTAL-JWST ([2510.18248](https://arxiv.org/abs/2510.18248)) | 4.4–5.6 | yes | `decrement_tsujita25.txt` |
| [O III]/H&beta;, [O II]/H&beta; | Nakajima+23 ([2301.12825](https://arxiv.org/abs/2301.12825)) | 3.8–8.9 | calibration | `ratios_nakajima23.csv` |

Each per-paper file has a provenance header: source table, units, and which corrections are applied in the file and which are left to the likelihood. `UVLF_JWST.txt` and `HaLF.txt` are the concatenated likelihood inputs.

## Repository structure

```
config.py                 single source of truth: paths, cosmology, constants and pivots,
                          run flags and tag grammar, priors, the runs of the paper
src/
  model.py                zeus21-v2 backbone, UV LF, Hα layer (dust, Balmer decrement), line ratios
  ratios.py               censored joint fit of [OIII]/Hβ and [OII]/Hβ against SFR
  chains.py               MontePython .param writer, smoke test, launch/monitor, chain loading, diagnostics
  launch.py               the launcher of notebooks 03/04/06: installs likelihoods, writes inputs, loads or launches
  figures.py              every figure and table of the paper, one function each
  population.py           the galaxy population of one posterior draw (halo mass x SFR scatter) and its integrals
  forecast.py             parameters -> line luminosities and scatter, for the oLIMpus/zeus21 forecasts
  dump_run.py             bundles a finished run into a portable folder
  _gen_hst_modules.py     writes the two HST likelihood modules from one template
likelihoods_jwst/         MontePython likelihoods (installed by notebook 02)
  UVLF_HST_ST_Z21/        HST UV LF, all redshifts
  UVLF_HST_zle8_ST_Z21/   HST UV LF below z = 8.5 (used together with the JWST data)
  UVLF_JWST_ST_Z21/       JWST-era UV LF: Donnan+24, Bouwens+22 HFF, GLIMPSE
  HaLF_JWST_Z21/          Hα LF: Covelo-Paz+25, MAGNIF
  BalmerDec_JWST_Z21/     per-galaxy Balmer decrements: Sandles+24, Tsujita+25
data_jwst/                the observables (written by notebook 01)
notebooks/                the pipeline, in order (table below)
analysis_JWSTanchor/      outputs: chains, .param files, Roman Fisher matrices, figures
tests/                    convention, data and likelihood tests (see tests/README.md)
```

Every run is described by one `config.Flags` object. Its tag (e.g. `joint_nolensUV_dsigacc_dustz_dustC_tsu_nattfix`) names the chain folder, and a `manifest.json` written at launch records the flags, the priors and the frozen conventions. Before loading a chain, `config.run_guard` checks all three against the current code.

## Requirements

Two Python environments are needed, because MontePython and zeus21 require different library versions.

**MCMC environment** (notebooks 00–07, R1):

```bash
conda create -n lim_jwst python=3.11
conda activate lim_jwst
pip3 install numpy==1.26.4 scipy==1.17 cython==0.29.37 "pandas<3" matplotlib jupyter emcee corner getdist pytest
```

with three external codes cloned **inside the repository folder**:

| code | folder | version used |
|---|---|---|
| [CLASS](https://github.com/lesgourg/class_public) | `class_public/` | v3.2.3, with its Python wrapper `classy` |
| [MontePython](https://github.com/brinckmann/montepython_public) | `montepython_public/` | commit 5b365b0 |
| [GALLUMI](https://github.com/NNSSA/GALLUMI_public) | `GALLUMI_public/` | commit e6f0775 |

**Forecast environment** (notebook S1): [zeus21](https://github.com/JulianBMunoz/Zeus21) (v2), [oLIMpus](https://github.com/slibanore/oLIMpus), CLASS and astropy.

## Installation

```bash
git clone https://github.com/slibanore/JWST-anchor.git
cd LIMhighz_JWST

git clone https://github.com/lesgourg/class_public.git
git -C class_public checkout v3.2.3
(cd class_public && make -j && cd python && python3 setup.py install)

git clone https://github.com/brinckmann/montepython_public.git
git clone https://github.com/NNSSA/GALLUMI_public.git
```

Then follow the GALLUMI README to move its files into MontePython. Our likelihoods are installed by notebook 02.

All paths are set in `config.py` relative to the repository root. To work from another folder, set `export JWSTANCHOR_BASE=/path/to/folder`.

## Running

The notebooks are meant to be run in order, from `notebooks/`.

| notebook | what it does | needs |
|---|---|---|
| `00_environment` | checks the environment, writes MontePython's `default.conf`, patches MontePython to force the initial CLASS computation (all cosmological parameters are fixed), checks CLASS against the fixed cosmology | external codes |
| `01_build_datasets` | transcribes the published measurements into `data_jwst/` and plots each against its source | committed inputs |
| `02_validate_setup` | the gate: runs the tests, installs the likelihoods, checks the forward model against an independent derivation, runs a live MontePython smoke test | 00, 01 |
| `03_mcmc_uvlf` | UV LF fit of the backbone (4 runs) | 02 |
| `04_mcmc_halpha` | H&alpha; sector with the backbone pinned at the 03 posterior (6 runs) | 03 |
| `06_mcmc_joint` | the joint fit, which gives the posterior tables of the paper (3 runs) | 03, 04 (seeds) |
| `07_paper_figures` | the figures and tables of the paper that show the fit | every run of `config.PAPER_RUNS` |
| `R1_roman_forecast` | Roman UV LF errors and the Fisher matrix added to the JWST posterior | joint baseline |
| `S1_spherex_forecast` | SPHEREx H&alpha; power spectrum with oLIMpus: Fisher forecast and ionizing-photon budget | joint baseline, R1 |

**Existing chains are loaded, not overwritten.** In 03, 04 and 06, set `WHICH` to a key of `config.PAPER_RUNS`. If the chains of that run exist under `analysis_JWSTanchor/chains/<tag>/` they are loaded; only if the folder is empty is MontePython launched, in the background, and the monitoring cell reports the Gelman–Rubin $R-1$. `FORCE = True` relaunches a run, archiving its existing chains.

**Tests.** `pytest tests/ -v` checks the conventions, the data files and the censored ratio likelihood in a few seconds, without CLASS or MontePython.

## What is included

- `data_jwst/`: every observable used in the paper.
- `analysis_JWSTanchor/chains/joint_nolensUV_dsigacc_dustz_dustC_tsu_nattfix/`: the joint baseline (4 chains of 400,000 steps), with its `.param` file and manifest.
- `analysis_JWSTanchor/chains/R3R2/`: posterior draws of the line-ratio calibration.
- `analysis_JWSTanchor/fisher_roman_*.txt`: the Roman Fisher matrices.

With these, `R1_roman_forecast` and `S1_spherex_forecast` run directly. The other runs of `config.PAPER_RUNS` (the sector fits and the variants) are not included, for size: notebooks 03, 04 and 06 regenerate them, and `07_paper_figures` needs all of them.

## Citation

If you use this code, please cite:

```bibtex
@article{Libanore2026,
  author        = {Libanore, Sarah and Lidz, Adam and Kovetz, Ely D.},
  title         = {A unified galaxy model for UV and Hα emission at z > 4 from JWST to Roman and SPHEREx},
  journal       = {arXiv e-prints},
  year          = {2026},
  eprint        = {2612.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.GA}
}
```

together with the codes it builds on: GALLUMI (Sabti, Muñoz & Blas 2022, [arXiv:2110.13168](https://arxiv.org/abs/2110.13168)), MontePython (Audren et al. 2013, [arXiv:1210.7183](https://arxiv.org/abs/1210.7183); Brinckmann & Lesgourgues 2019, [arXiv:1804.07261](https://arxiv.org/abs/1804.07261)), CLASS (Blas, Lesgourgues & Tram 2011, [arXiv:1104.2933](https://arxiv.org/abs/1104.2933)), zeus21 (Muñoz 2023, [arXiv:2302.08506](https://arxiv.org/abs/2302.08506)) and oLIMpus (Libanore, Muñoz & Kovetz 2025, [arXiv:2507.15922](https://arxiv.org/abs/2507.15922)), and the papers of the data sets above.
