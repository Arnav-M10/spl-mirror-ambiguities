"""dispersion_curves.py -- fundamental Rayleigh phase velocity c(f), 2-30 Hz, for the layer/half-space model of exp2."""
import os, sys; sys.path.append(os.getcwd())
import numpy as np, pandas as pd
from disba import PhaseDispersion
import exp2_dispersion as E
f = np.linspace(2, 30, 141); rows = []
for H in [2.35, 5.53, 13.0, 41.0, 67.1]:
    vm = np.array([[H / 1000, *E.LAYER], [1.0, *E.HALF]])
    c = PhaseDispersion(*vm.T)(1 / f[::-1], mode=0, wave='rayleigh')
    v = np.full(len(f), np.nan); v[len(f) - len(c.velocity):] = c.velocity[::-1] * 1000 if len(c.velocity) == len(f) else np.nan
    if len(c.velocity) == len(f): v = c.velocity[::-1] * 1000
    for fi, vi in zip(f, v): rows.append(dict(H_m=H, f_Hz=fi, c_mps=vi))
pd.DataFrame(rows).to_csv('dispersion_curves.csv', index=False)
d = pd.DataFrame(rows); print(d.groupby('H_m').c_mps.agg(['min', 'max', 'count']))
