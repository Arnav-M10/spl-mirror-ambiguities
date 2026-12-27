"""exp1_rmse.py -- elevation RMSE vs snapshots for P=4 near-coplanar (near great-circle) sources.

Array: 3D, M=12 sensors uniform in [-1,1]^3 wavelengths (seed 7), k = 2*pi, omni, far field.
Sources: P=4, azimuths [20,110,200,290] deg, elevations a*[1,-0.6,0.8,-1], a in {10, 3, 0} deg;
         unit powers, uncorrelated, SNR 10 dB per source (sigma^2 = 0.1).
         a=0 is exactly on a great circle (plane through the origin): first-order singular.
Gains: |g| log-normal (0.3), phases uniform (gauge g_0 = 1).
Estimators (weighted covariance fitting, ML-equivalent weights, LM, analytic Jacobian):
   blind      : gains, directions, powers, noise all unknown
   calibrated : gains known
   both initialised at the true parameters (tests local/asymptotic efficiency; global
   ambiguity is studied separately in exp1_capture.py).
CRB: Gaussian FIM, J = N * sum tr(C^-1 dC_i C^-1 dC_j); infinite CRB when the elevation
     parameter has a component > 1e-6 in the numerical null space (eig < 1e-10 * max after
     column equilibration).  No pseudo-inverse is used for unidentifiable parameters.
Metric: RMSE_el = sqrt(mean over trials and sources of (el_hat - el)^2), deg; compared with
     sqrt(mean over sources of CRB_el).  Also median absolute error and 'outlier' fraction
     (any source with |el error| > 10 deg).
"""
import os, sys, time
sys.path.append(os.getcwd())
import numpy as np, pandas as pd
from multiprocessing import Pool
from spl_core import *

K = 2 * np.pi; M = 12; P = 4; S2 = 0.1
NS = [100, 300, 1000, 3000, 10000, 30000, 100000]
AS = [10.0, 3.0, 0.0]
NTRIAL = 200
AZ = np.radians([20, 110, 200, 290]); ELPAT = np.array([1, -0.6, 0.8, -1])

def setup(a):
    rng = np.random.default_rng(7)
    r = rng.uniform(-1, 1, (M, 3))
    g = np.exp(0.3 * rng.standard_normal(M) + 1j * rng.uniform(-np.pi, np.pi, M)); g /= g[0]
    el = np.radians(a) * ELPAT
    ang = np.stack([AZ, el], 1)
    mb = Model(r, K, P)
    xb = mb.pack(np.log(np.abs(g)), np.c_[np.angle(g)], ang, np.zeros(P), [np.log(S2)])
    mc = Model(r, K, P, g0=g[:, None], blind=False)
    xc = mc.pack(None, None, ang, np.zeros(P), [np.log(S2)])
    return r, g, el, mb, xb, mc, xc

def el_idx(m):
    return [m.i_ang + 2 * p + 1 for p in range(P)]

def trial(args):
    a, N, t = args
    r, g, el, mb, xb, mc, xc = setup(a)
    rng = np.random.default_rng(int(1e6 * a) + 1000 * N + t)
    R = sample_cov(rng, mb.cov(xb), N)
    Linv = whiteners(R)
    out = {}
    for name, m, x in [('blind', mb, xb), ('calibrated', mc, xc)]:
        xe, ce, res = fit(m, x, R, Linv, max_nfev=2000)
        Ue = m.dirs(xe); U = m.dirs(x)
        err, perm = match_err(Ue, U)
        el_hat = np.arcsin(np.clip(Ue[list(perm), 2], -1, 1))
        out[name] = np.degrees(el_hat - el)
    return a, N, t, out['blind'], out['calibrated']

if __name__ == '__main__':
    t0 = time.time()
    crb_rows = []
    for a in AS:
        r, g, el, mb, xb, mc, xc = setup(a)
        U = mb.dirs(xb)
        cof = np.linalg.svd(np.c_[U, np.ones(P)], compute_uv=False)[-1]
        lmin = np.linalg.eigvalsh(U.T @ U / P)[0]
        for N in NS:
            cb, ib = crb(fisher(mb, xb, N)); cc, ic = crb(fisher(mc, xc, N))
            cbe = cb[el_idx(mb)]; cce = cc[el_idx(mc)]
            crb_rows.append(dict(a_deg=a, N=N, crb_blind_el_rms_deg=float(np.degrees(np.sqrt(cbe.mean()))),
                                 crb_cal_el_rms_deg=float(np.degrees(np.sqrt(cce.mean()))),
                                 blind_n_null=ib['n_null'], blind_min_rel_eig=ib['min_rel_eig'],
                                 lambda_min_EuuT=lmin, sv_min_concyclic=cof))
    tasks = [(a, N, t) for a in AS for N in NS for t in range(NTRIAL)]
    with Pool(14) as pool:
        res = pool.map(trial, tasks, chunksize=8)
    rows = []
    for a, N, t, eb, ec in res:
        for p in range(P):
            rows.append(dict(a_deg=a, N=N, trial=t, source=p, err_blind_deg=eb[p], err_cal_deg=ec[p]))
    df = pd.DataFrame(rows); df.to_csv('rmse_trials.csv', index=False)
    cr = pd.DataFrame(crb_rows)
    summ = []
    for (a, N), gdf in df.groupby(['a_deg', 'N']):
        tb = gdf.groupby('trial').err_blind_deg.apply(lambda v: np.abs(v).max())
        summ.append(dict(a_deg=a, N=N, n_trials=gdf.trial.nunique(),
                         rmse_blind_el_deg=float(np.sqrt((gdf.err_blind_deg ** 2).mean())),
                         rmse_cal_el_deg=float(np.sqrt((gdf.err_cal_deg ** 2).mean())),
                         medabs_blind_el_deg=float(gdf.err_blind_deg.abs().median()),
                         medabs_cal_el_deg=float(gdf.err_cal_deg.abs().median()),
                         outlier_frac_blind=float((tb > 10).mean())))
    summ = pd.DataFrame(summ).merge(cr, on=['a_deg', 'N'])
    summ['rmse_over_crb_blind'] = summ.rmse_blind_el_deg / summ.crb_blind_el_rms_deg
    summ['rmse_over_crb_cal'] = summ.rmse_cal_el_deg / summ.crb_cal_el_rms_deg
    # RMSE/CRB undefined (NaN, not 0) where the CRB is infinite
    summ.loc[~np.isfinite(summ.crb_blind_el_rms_deg), 'rmse_over_crb_blind'] = np.nan
    summ.to_csv('rmse_summary.csv', index=False)
    # log-log slopes of RMSE vs N over the top 3 decades (N >= 1000)
    for a in AS:
        s = summ[(summ.a_deg == a) & (summ.N >= 1000)]
        sb = np.polyfit(np.log10(s.N), np.log10(s.rmse_blind_el_deg), 1)[0]
        sc = np.polyfit(np.log10(s.N), np.log10(s.rmse_cal_el_deg), 1)[0]
        sm = np.polyfit(np.log10(s.N), np.log10(s.medabs_blind_el_deg), 1)[0]
        print(f'a={a}: slope(N>=1e3) RMSE blind {sb:.3f}, median|err| blind {sm:.3f}, RMSE calibrated {sc:.3f}')
    pd.set_option('display.width', 250)
    print(summ[['a_deg', 'N', 'rmse_blind_el_deg', 'crb_blind_el_rms_deg', 'rmse_over_crb_blind', 'rmse_cal_el_deg',
                'crb_cal_el_rms_deg', 'rmse_over_crb_cal', 'outlier_frac_blind', 'blind_n_null']].to_string(index=False))
    print(cr.groupby('a_deg')[['lambda_min_EuuT', 'sv_min_concyclic']].first())
    print('wall sec', round(time.time() - t0, 1))
