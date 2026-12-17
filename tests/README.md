# tests/

Three suites, in increasing order of what they need.

| suite | needs | runtime |
|---|---|---|
| `test_conventions.py` | `config.py` and `src/`; the checks on the likelihood modules run when `likelihoods_jwst/` is present, those on the UV beta table once notebook 02 has installed it | ~1 s |
| `test_data.py` | the files in `data_jwst/` (versioned in the repo) | ~1 s |
| `test_likelihood.py` | `src/ratios.py`, `src/forecast.py`, numpy/scipy | ~2 s |

```bash
pytest tests/ -v          # all three
python tests/test_conventions.py    # or run any one standalone
```

## What they are for

The failure modes these tests guard against are **silent**: a constant defined
twice with two values, a column shifted partway down a table, `.all` written
without parentheses (so the assertion tests a bound method and always passes),
`f_Halpha` moved between the variance and the standard deviation, a prior edge
that binds and therefore shapes the marginal it was meant to bound. None of
these raise; they produce plausible, wrong numbers.

So the tests pin **invariants**, not outputs:

- `test_conventions.py` -- constants have exactly one definition; every z-trend
  shares the z = 5 pivot; retired parameters are gone; the [OIII] doublet factor
  applies to R3 and NOT to R2; tags are unique per configuration; `use_nuisance`
  is a subset of what the `.param` file declares; switchable parameters leave
  the sampled vector rather than being fixed at zero; the prior edges that
  would bind stay wide; every copy of the likelihood algebra in
  `likelihoods_jwst/` agrees with `src/model.py`.
- `test_data.py` -- row counts and dataset-id sets; the per-paper files sum
  exactly to the likelihood input; the limit encoding (`lim != 0` must carry a
  value); and above all the **R23 closure identity**,
  `R23 = (1 + 1/2.98) R3 + R3/O32`, which ties three independently parsed
  columns together, so that a shifted column cannot survive it.
- `test_likelihood.py` -- the censored R3/R2 likelihood recovers known
  parameters from simulated data, and ignoring the limit flags demonstrably
  biases the fit (b0 high by 0.07 dex, sigma_int_R2 inflated by 37 per cent).
  That comparison is the quantitative argument for the censored treatment.

Reference values live in `config.REGRESSION`, so the tests and the notebooks
cannot disagree about what "correct" means.
