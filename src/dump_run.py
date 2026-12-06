"""dump_run.py -- bundle one finished run into a folder small enough to send.

Run from a notebook after the chain has converged:

    from src.dump_run import dump
    dump(TAG, FLAGS)

Writes analysis_JWSTanchor/dumps/<tag>/ containing everything needed to redo
the inference elsewhere: the configuration that ran, the convergence report,
the posterior summary, and a THINNED chain. The chain is the point -- marginals,
degeneracy directions and the comparison between two runs cannot be recovered
from a printed table.
"""
import glob
import io
import json
import os
import contextlib

import numpy as np

import config as C
import src.chains as mt
import src.launch as L


def dump(tag, flags, out_root=None, n_keep=8000, seed=0):
    out = f'{out_root or f"{C.ANALYSIS_DIR}/dumps"}/{C.resolve_tag(tag)}'
    os.makedirs(out, exist_ok=True)
    resolved = C.resolve_tag(tag)
    pattern = f'{C.CHAIN_DIR}/{resolved}/*__*.txt'
    param = f'{C.ANALYSIS_DIR}/{resolved}.param'
    assert glob.glob(pattern), f'no chains match {pattern}'

    # ---- 1. what actually ran ------------------------------------------------
    # The flags, the resulting tag, the datasets, and the sampled/pinned split.
    # This is what makes a chain interpretable months later, and it is the check
    # that catches a pinned set of 6 where it should be 7.
    cfg = dict(tag=resolved,
               flags={k: (v if isinstance(v, (int, float, str, bool, type(None)))
                          else str(v))
                      for k, v in flags.__dict__.items()},
               experiments=list(C.experiments(flags)),
               dataset_ids={k: list(v) for k, v in C.dataset_ids(flags).items()},
               varying={k: list(v) for k, v in C.varying(flags).items()},
               fixed={k: list(v) for k, v in C.fixed(flags).items()},
               pinned_literals=C.pinned_literals(flags),
               # the same set the launch manifest records (config.write_manifest)
               frozen_conventions=C.conventions_for('joint'))
    json.dump(cfg, open(f'{out}/config.json', 'w'), indent=1)

    # ---- 2. convergence, captured as text ------------------------------------
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rep = mt.mp_report(pattern, param)
    open(f'{out}/mp_report.txt', 'w').write(buf.getvalue())
    print(buf.getvalue())

    # ---- 3. the posterior summary --------------------------------------------
    d, cols = L.load(tag)
    PN = [n for n in cols if n not in ('mult', 'mloglkl', 'sigma8', 'Omega_m')]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mt.summarize(d, cols, PN, flags, out=f'{out}/summary.json')
    open(f'{out}/summarize.txt', 'w').write(buf.getvalue())

    # ---- 4. the chain, thinned ------------------------------------------------
    # Thinned by RANDOM SUBSAMPLE without replacement, weights carried in column
    # 0, so every weighted estimator is unbiased on the subsample. Do NOT thin by
    # taking every k-th row: MontePython rows are already multiplicity-weighted
    # and a stride correlates with the acceptance pattern.
    keep = (np.arange(len(d)) if len(d) <= n_keep else
            np.random.default_rng(seed).choice(len(d), n_keep, replace=False))
    np.savetxt(f'{out}/chain_thinned.txt', d[keep],
               header='mult mloglkl ' + ' '.join(
                   n for n, _ in sorted(cols.items(), key=lambda kv: kv[1])
                   if n not in ('mult', 'mloglkl')),
               fmt='%.8e')
    json.dump({k: int(v) for k, v in cols.items()},
              open(f'{out}/cols.json', 'w'), indent=1)

    # the FULL covariance from the unthinned chain, so a degeneracy direction is
    # not measured on the subsample
    np.savetxt(f'{out}/corr.txt', rep['corr'], fmt='%+.4f',
               header=' '.join(rep['names']))

    print(f'\n-> {out}')
    print(f'   {len(d)} samples ({len(keep)} written), {len(PN)} parameters')
    for f in sorted(os.listdir(out)):
        print(f'   {f:22s} {os.path.getsize(f"{out}/{f}")/1024:8.1f} kB')
    return out