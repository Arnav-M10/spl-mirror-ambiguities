"""exp1_capture.py -- blind calibration from random initialisations: mirror-capture rate.

Arrays: 3D M=12 sensors uniform in the cube [-1,1]^3 (wavelengths; aperture ~2 lambda, k=2*pi);
        2D M=8 sensors uniform in [-1,1]^2.  Free-field, far-field, omni, narrowband.
Sources: P directions uniform on the shell (sphere / circle), pairwise separation >= 20 deg and
         truth-vs-mirror set separation >= 20 deg; powers U(0.5,1.5); uncorrelated; N=1000.
Gains:  |g| log-normal (sigma 0.3); phases ~ N(0, sigma_phi^2) (sigma_phi in {30,60,90} deg) or
        uniform on (-pi,pi] ('inf' = fully blind).  Gauge g_0 = 1.
Estimator (per start): initial gain phases drawn INDEPENDENTLY from the same prior (no truth
        information) -> alternating calibration (MUSIC grid on the shell given gains; closed-form
        subspace gain update given directions; <=40 iterations) -> least-squares powers -> joint
        weighted covariance fitting polish (LM, analytic Jacobian; ML-equivalent weighting).
Classification (documented thresholds):
  global : final cost <= ref*(1+COST_RTOL); ref = min(cost of polish started at truth, and at the
           exact mirror when one exists (P = d))
  truth  : global and matched max angular error to truth  < ANG_THR
  mirror : global and matched max angular error to mirror < ANG_THR
  global_other : global but neither (would indicate a further ambiguity)
  local  : not global
capture = mirror / (truth + mirror).  For P = d+1 no exact mirror exists; 'mirror' is not a class.
"""
import os, sys, time
sys.path.append(os.getcwd())
import numpy as np, pandas as pd
from multiprocessing import Pool
from spl_core import *

K = 2 * np.pi; N_SNAP = 1000; ANG_THR = 3.0; COST_RTOL = 1e-3; MIN_SEP = 20.0
GRID = {3: 20000, 2: 1440}

def make_scenario(seed, d, P, snr_db, sig):
    rng = np.random.default_rng(seed)
    M = 12 if d == 3 else 8
    r = rng.uniform(-1, 1, (M, d))
    while True:
        U = rand_sphere(rng, P, d)
        sep = min(ang_deg(U[i], U[j]) for i in range(P) for j in range(i + 1, P))
        n, h, sv = plane_normal(U); Um = reflect(U, n)
        if sep >= MIN_SEP and match_err(Um, U)[0] >= MIN_SEP:
            break
    ph = rng.uniform(-np.pi, np.pi, M) if sig is None else np.radians(sig) * rng.standard_normal(M)
    g = np.exp(0.3 * rng.standard_normal(M) + 1j * ph); g /= g[0]
    m = Model(r, K, P)
    Pw = rng.uniform(0.5, 1.5, P); s2 = Pw.mean() / 10 ** (snr_db / 10)
    ang = np.stack(angles_from_u(U), 1) if d == 3 else angles_from_u(U)[:, None]
    x = m.pack(np.log(np.abs(g)), np.c_[np.angle(g)], ang, np.log(Pw), [np.log(s2)])
    R = sample_cov(rng, m.cov(x), N_SNAP)
    return dict(m=m, x=x, U=U, Um=Um, h=h, plane_sv=sv[-1], R=R, r=r, M=M)

def mirror_x(m, x, U, Um):
    al, c, ang, logP, logs2 = m.unpack(x)
    delta = m.k[0] * (Um[0] - U[0])
    c2 = c.copy(); c2[:, 0] = c[:, 0] - (m.r - m.r[0]) @ delta
    ang2 = np.stack(angles_from_u(Um), 1) if m.d == 3 else angles_from_u(Um)[:, None]
    return m.pack(al, c2, ang2, logP, logs2)

def run_scenario(args):
    d, P, snr, sig, si, nstart = args
    seed = 100000 * d + 10000 * P + 1000 * (snr > 10) + 100 * (0 if sig is None else sig // 30) + si
    S = make_scenario(seed, d, P, snr, sig)
    m, x, R, r = S['m'], S['x'], S['R'], S['r']
    Linv = whiteners(R)
    exact = (P == d)
    _, ct, _ = fit(m, x, R, Linv)
    cm = fit(m, mirror_x(m, x, S['U'], S['Um']), R, Linv)[1] if exact else np.nan
    ref = np.nanmin([ct, cm])
    cr, info = crb(fisher(m, x, N_SNAP))
    grid = shell_grid(d, GRID[d])
    rng = np.random.default_rng(seed + 7)
    rows = []
    for s in range(nstart):
        t0 = time.time()
        ph0 = rng.uniform(-np.pi, np.pi, S['M']) if sig is None else np.radians(sig) * rng.standard_normal(S['M'])
        gh, Uh, it = alt_calibrate(r, K, P, R[0], np.exp(1j * ph0), grid)
        pw, s2 = ls_powers(r, K, gh, Uh, R[0])
        a2 = np.stack(angles_from_u(Uh), 1) if d == 3 else angles_from_u(Uh)[:, None]
        xe, ce, res = fit(m, m.pack(np.log(np.abs(gh)), np.c_[np.angle(gh)], a2, np.log(pw), [np.log(s2)]),
                          R, Linv, max_nfev=600)
        Ue = m.dirs(xe)
        et = match_err(Ue, S['U'])[0]; em = match_err(Ue, S['Um'])[0]
        glob = ce <= ref * (1 + COST_RTOL)
        cls = 'local' if not glob else ('truth' if et < ANG_THR else ('mirror' if (exact and em < ANG_THR) else 'global_other'))
        rows.append(dict(dim=d, P=P, snr_db=snr, sigma_phi=('inf' if sig is None else sig), scenario=si, start=s,
                         cls=cls, cost=ce, ref_cost=ref, err_truth_deg=et, err_mirror_deg=em,
                         alt_iters=it, nfev=res.nfev, sec=time.time() - t0))
    scen = dict(dim=d, P=P, snr_db=snr, sigma_phi=('inf' if sig is None else sig), scenario=si, seed=seed,
                h_over_k=S['h'], plane_sv_min=S['plane_sv'], truth_mirror_sep_deg=match_err(S['Um'], S['U'])[0],
                cost_truthfit=ct, cost_mirrorfit=cm, rel_cost_gap=(abs(ct - cm) / ct if exact else np.nan),
                crb_max_ang_std_deg=float(np.degrees(np.sqrt(cr[m.i_ang:m.i_pow])).max()), crb_n_null=info['n_null'])
    return rows, scen

if __name__ == '__main__':
    tasks = []
    for (d, P) in [(3, 3), (3, 4), (2, 2), (2, 3)]:
        for snr in [20, 0]:
            for sig in [30, 60, 90, None]:
                nscen = 10
                nstart = 20 if sig is not None else (60 if d == 3 else 50)
                tasks += [(d, P, snr, sig, si, nstart) for si in range(nscen)]
    tasks.sort(key=lambda t: -(t[5] * (8 if t[0] == 3 else 1)))   # heavy first
    t0 = time.time()
    with Pool(14) as pool:
        out = pool.map(run_scenario, tasks, chunksize=1)
    runs = pd.DataFrame([r for o in out for r in o[0]]); scen = pd.DataFrame([o[1] for o in out])
    runs.to_csv('capture_runs.csv', index=False); scen.to_csv('capture_scenarios.csv', index=False)
    print('wall sec', round(time.time() - t0, 1), 'starts', len(runs))
