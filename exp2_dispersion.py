"""exp2_dispersion.py -- does broadband dispersion break the 2D two-wave mirror?

Medium: fundamental-mode Rayleigh wave, elastic layer (Vp 800, Vs 400 m/s, rho 1800 kg/m^3,
        thickness H) over a half-space (Vp 2000, Vs 1000 m/s, rho 2200), computed with disba 0.7.0
        (PhaseDispersion, mode 0).  Vertical-component sensors -> omnidirectional response.
        Two smooth branches swept: thin-layer H in [0.05, 13] m, thick-layer H in [25, 110] m (disba velocity precision floor: dv/v = 8.2e-7 for H >= 150 m).
Controls: non-dispersive k = omega / c_R (homogeneous half-space Rayleigh, c_R = 932.5 m/s);
        synthetic AFFINE k = omega / c0 + b (b chosen to give the same dv/v as a Rayleigh point).
Band: 8-12 Hz, F = 11 frequencies.  dv/v := (max c - min c) / mean c over the band.
Array: 2D, M = 8 sensors uniform in a 160 m x 160 m square (seed 11); waves at azimuths 30, 125 deg
        (frequency independent), source spectra P1 = 1, P2 = 0.7 (unknown, free per frequency),
        noise 0.1 (free per frequency).
Sensor error models (frequency-independent amplitude a_i, log-normal 0.2):
   delay       : g_i(w) = a_i exp(-i w tau_i),            tau_i ~ U(-20, 20) ms
   delay+phase : g_i(w) = a_i exp(i (phi_i - w tau_i)),   phi_i ~ U(-pi, pi)
   Phase basis E normalised by w0 = 2*pi*10 Hz.
(A) Exact covariances (N = inf): refit initialised at the exact single-frequency mirror (directions
    theta1' = theta2+pi, theta2' = theta1+pi, ramp projected onto span(E)); all parameters free.
    Reported: rel misfit sqrt(sum_f ||C_fit - C||^2 / sum_f ||C||^2) of the LS refit; KL at the mirror
    init and at the LS refit; kl_min_mirror_basin = min of those and of a direct KL minimisation
    (L-BFGS-B, analytic gradient) started from the better one; N_break := 1/kl_min_mirror_basin;
    unabsorbed_ramp_rms_rad = rms of the mirror ramp phase not representable by span(E) + common phase.
(B) Finite N in {100, 1000} snapshots per frequency, SNR 10 dB, 100 trials per cell, all non-affine cases: per trial fit from truth and from mirror, pick
    the smaller Gaussian NLL.  'tie' if |dNLL| <= TIE_TOL * |NLL|.  Reported P(mirror chosen).
"""
import os, sys, time
sys.path.append(os.getcwd())
import numpy as np, pandas as pd, zlib
from multiprocessing import Pool
from disba import PhaseDispersion
from spl_core import *

FREQ = np.linspace(8, 12, 11); OMG = 2 * np.pi * FREQ; W0 = 2 * np.pi * 10.0
LAYER = (0.8, 0.4, 1.8); HALF = (2.0, 1.0, 2.2); CR = 932.5259
M = 8; P = 2; AZ = np.radians([30.0, 125.0]); PW = np.array([1.0, 0.7]); S2 = 0.1
TIE_TOL = 1e-9
H_THIN = np.geomspace(0.05, 13, 14); H_THICK = np.geomspace(25, 110, 10)

def rayleigh_c(H):
    vm = np.array([[H / 1000, *LAYER], [1.0, *HALF]])
    c = PhaseDispersion(*vm.T)(1 / FREQ[::-1], mode=0, wave='rayleigh')
    assert len(c.velocity) == len(FREQ)
    return c.velocity[::-1] * 1000.0

def dvv(k):
    c = OMG / k; return (c.max() - c.min()) / c.mean()

def affine_k_for(target):
    # k = w/c0 + b ; c0 = CR; choose b < 0 by bisection to match target dv/v
    lo, hi = -0.9 * OMG[0] / CR, 0.0
    for _ in range(200):
        b = 0.5 * (lo + hi)
        if dvv(OMG / CR + b) > target: lo = b
        else: hi = b
    return OMG / CR + 0.5 * (lo + hi)

def setup(kf, model_type):
    rng = np.random.default_rng(11)
    r = rng.uniform(-80, 80, (M, 2))
    amp = np.exp(0.2 * rng.standard_normal(M)); amp /= amp[0]
    tau = rng.uniform(-0.02, 0.02, M); tau -= tau[0]
    phi = rng.uniform(-np.pi, np.pi, M); phi -= phi[0]
    if model_type == 'delay':
        E = (OMG / W0)[None, :]; c = (-W0 * tau)[:, None]
    else:
        E = np.vstack([np.ones_like(OMG), OMG / W0]); c = np.c_[phi, -W0 * tau]
    m = Model(r, kf, P, E=E)
    logP = np.log(np.tile(PW, (len(FREQ), 1)))
    x = m.pack(np.log(amp), c, AZ[:, None], logP, np.full(len(FREQ), np.log(S2)))
    return m, x

def mirror_init(m, x):
    al, c, ang, logP, logs2 = m.unpack(x)
    U = u2(ang[:, 0])
    s = (m.r - m.r[0]) @ (U[0] + U[1])               # extra phase needed: k_f * s_i
    target = np.outer(s, m.k)                          # (M, F)
    coef = np.linalg.lstsq(m.E.T, target.T, rcond=None)[0].T   # (M, nb)
    c2 = c + coef
    ang2 = np.array([[ang[1, 0] + np.pi], [ang[0, 0] + np.pi]])
    return m.pack(al, c2, ang2, logP, logs2)            # source images keep their spectra


from scipy.optimize import minimize

def kl_refine(m, x0, C0):
    """minimise sum_f KL(C0_f || C_f(theta)) (exact Gaussian KL, analytic gradient), L-BFGS-B"""
    def fg(x):
        C, dC = m.cov(x, deriv=True)
        val = 0.0; grad = np.zeros(m.npar)
        for f in range(m.F):
            Ci = np.linalg.inv(C[f]); X = Ci @ C0[f]
            val += np.real(np.trace(X)) - m.M - np.linalg.slogdet(X)[1]
            Wm = Ci - X @ Ci
            grad += np.real(np.einsum('ij,nji->n', Wm, dC[f]))
        return val, grad
    r = minimize(fg, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=5000, ftol=1e-15, gtol=1e-12))
    return r.x, max(r.fun, 0.0)

def unabsorbed_ramp(m, x):
    """rms over sensors/frequencies of the mirror ramp phase k_f*(u1+u2).(r_i-r_0) that cannot be
    represented by the error model span(E) per sensor plus a free common phase per frequency."""
    _, _, ang, _, _ = m.unpack(x)
    U = u2(ang[:, 0]); s = (m.r - m.r[0]) @ (U[0] + U[1])
    T = np.outer(s, m.k)                                   # (M,F)
    Mm, F, nb = m.M, m.F, m.nb
    rows = []
    for i in range(Mm):
        for f in range(F):
            row = np.zeros(Mm * nb + F)
            row[i * nb:(i + 1) * nb] = m.E[:, f]; row[Mm * nb + f] = 1.0
            rows.append(row)
    A = np.array(rows); t = T.ravel()
    res = t - A @ np.linalg.lstsq(A, t, rcond=None)[0]
    return float(np.sqrt(np.mean(res ** 2)))

def exact_case(args):
    label, H, kf, model_type = args
    m, x = setup(kf, model_type)
    C = m.cov(x); Linv = whiteners(C)
    xm0 = mirror_init(m, x)
    init_mis = np.sqrt(np.sum(np.abs(m.cov(xm0) - C) ** 2) / np.sum(np.abs(C) ** 2))
    xm, cost, res = fit(m, xm0, C, Linv, max_nfev=5000)
    Cm = m.cov(xm)
    mis = np.sqrt(np.sum(np.abs(Cm - C) ** 2) / np.sum(np.abs(C) ** 2))
    kl = kl_gauss(C, Cm)
    kl0 = kl_gauss(C, m.cov(xm0))
    xs = xm if kl <= kl0 else xm0
    _, klmin = kl_refine(m, xs, C)
    klmin = min(klmin, kl, kl0)
    psi = unabsorbed_ramp(m, x)
    Um = m.dirs(xm); Umir = u2(np.array([AZ[1] + np.pi, AZ[0] + np.pi]))
    stay = match_err(Um, Umir)[0]
    # curvature measure: relative residual of an affine fit of k(w)
    A = np.vstack([np.ones_like(OMG), OMG]).T
    kres = kf - A @ np.linalg.lstsq(A, kf, rcond=None)[0]
    return dict(branch=label, H_m=H, model=model_type, dv_over_v=dvv(kf),
                k_affine_resid_rel=float(np.linalg.norm(kres) / np.linalg.norm(kf)),
                init_mirror_misfit=init_mis, init_kl=max(kl0, 0.0), refit_wcost=cost, kl_min_mirror_basin=klmin, unabsorbed_ramp_rms_rad=psi, refit_misfit=mis, kl_per_snapshot=max(kl, 0.0),
                N_break=(1 / klmin if klmin > 0 else np.inf), refit_dir_dev_from_mirror_deg=stay, nfev=res.nfev)

def finite_trial(args):
    label, H, kf, model_type, N, t = args
    m, x = setup(kf, model_type)
    rng = np.random.default_rng(zlib.crc32(f"{label}|{H:.4f}|{model_type}|{N}|{t}".encode()))
    R = sample_cov(rng, m.cov(x), N); Linv = whiteners(R)
    xt, _, _ = fit(m, x, R, Linv, max_nfev=3000)
    xm, _, _ = fit(m, mirror_init(m, x), R, Linv, max_nfev=3000)
    nt, nm = gauss_nll(m, xt, R), gauss_nll(m, xm, R)
    d = nm - nt
    cls = 'tie' if abs(d) <= TIE_TOL * abs(nt) else ('mirror' if d < 0 else 'truth')
    return dict(branch=label, H_m=H, model=model_type, N=N, trial=t, dv_over_v=dvv(kf), dNLL=d, choice=cls)

if __name__ == '__main__':
    t0 = time.time()
    cases = [('nondispersive', np.nan, OMG / CR)]
    cases += [('rayleigh_thin', H, 2 * np.pi * FREQ / rayleigh_c(H)) for H in H_THIN]
    cases += [('rayleigh_thick', H, 2 * np.pi * FREQ / rayleigh_c(H)) for H in H_THICK]
    cases += [('affine', np.nan, affine_k_for(dvv(kf))) for (_, _, kf) in cases[1:1 + len(H_THIN)]]
    tasks = [(lab, H, kf, mt) for (lab, H, kf) in cases for mt in ['delay', 'delay+phase']]
    with Pool(14) as pool:
        exact = pd.DataFrame(pool.map(exact_case, tasks, chunksize=1))
    exact.to_csv('dispersion_exact.csv', index=False)
    pd.set_option('display.width', 250)
    print(exact[['branch', 'H_m', 'model', 'dv_over_v', 'k_affine_resid_rel', 'init_mirror_misfit', 'refit_misfit',
                 'kl_per_snapshot', 'kl_min_mirror_basin', 'unabsorbed_ramp_rms_rad']].to_string(index=False))
    if len(sys.argv) > 1 and sys.argv[1] == 'exact_only':
        print('exact part only; finite-N part not rerun'); sys.exit(0)
    # finite-N identifiability on a subset (non-dispersive control + thin branch)
    sub = [c for c in cases if c[0] != 'affine']
    ftasks = [(lab, H, kf, mt, N, t) for (lab, H, kf) in sub for mt in ['delay', 'delay+phase']
              for N in [100, 1000] for t in range(100)]
    with Pool(14) as pool:
        fin = pd.DataFrame(pool.map(finite_trial, ftasks, chunksize=10))
    fin.to_csv('dispersion_finiteN_trials.csv', index=False)
    fs = fin.groupby(['branch', 'H_m', 'model', 'N'], dropna=False).agg(
        dv_over_v=('dv_over_v', 'first'), n=('choice', 'size'),
        p_mirror=('choice', lambda c: (c == 'mirror').mean()), p_tie=('choice', lambda c: (c == 'tie').mean()),
        p_truth=('choice', lambda c: (c == 'truth').mean())).reset_index()
    fs.to_csv('dispersion_finiteN_summary.csv', index=False)
    print(fs.to_string(index=False))
    print('wall sec', round(time.time() - t0, 1))
