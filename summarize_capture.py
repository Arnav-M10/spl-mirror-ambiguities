"""summarize_capture.py -- per-cell summary of capture_runs.csv (exp1_capture.py), with Clopper-Pearson 95% CIs
for capture = mirror/(truth+mirror) and threshold-sensitivity checks."""
import numpy as np, pandas as pd
from scipy.stats import beta
runs = pd.read_csv('capture_runs.csv')
g = runs.groupby(['dim', 'P', 'snr_db', 'sigma_phi'])['cls'].value_counts().unstack(fill_value=0)
for c in ['truth', 'mirror', 'global_other', 'local']:
    if c not in g: g[c] = 0
g = g[['truth', 'mirror', 'global_other', 'local']].copy(); g['n'] = g.sum(axis=1)
g['n_global'] = g.truth + g.mirror + g.global_other; g['frac_global'] = g.n_global / g.n
g['capture'] = g.mirror / (g.truth + g.mirror).replace(0, np.nan)
g['capture_lo95'] = [beta.ppf(0.025, m, t + 1) if m > 0 else (0.0 if t > 0 else np.nan) for m, t in zip(g.mirror, g.truth)]
g['capture_hi95'] = [beta.ppf(0.975, m + 1, t) if t > 0 else (1.0 if m > 0 else np.nan) for m, t in zip(g.mirror, g.truth)]
nsc = runs[runs.cls.isin(['truth', 'mirror'])].groupby(['dim', 'P', 'snr_db', 'sigma_phi']).scenario.nunique()
g['n_scen_with_global'] = nsc.reindex(g.index).fillna(0).astype(int)
g = g.reset_index(); g.to_csv('capture_summary.csv', index=False)
pd.set_option('display.width', 250); print(g.round(3).to_string(index=False))
runs['ratio'] = runs.cost / runs.ref_cost
loc = runs[runs.cls == 'local']; gl = runs[runs.cls != 'local']
print('min cost ratio among local runs: %.4f; global runs ratio range [%.3e, %.3e]' % (loc.ratio.min(), gl.ratio.min() - 1, gl.ratio.max() - 1))
for thr in [1.0, 3.0, 10.0]:
    print('angular thr %4.1f deg: global truth %d, mirror %d of %d' % (thr, (gl.err_truth_deg < thr).sum(), ((gl.err_mirror_deg < thr) & (gl.P == gl.dim)).sum(), len(gl)))
print('total starts', len(runs), '; median sec/start by dim', runs.groupby('dim').sec.median().round(3).to_dict())
