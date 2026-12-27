"""
Reproduction of the two-source in-plane mirror in the EXACT setting of
Ramamohan, Chepuri, Fernandez Comesana, Leus, IEEE TSP 71:61-75 (2023), Sec. II-III:
  * Q = M acoustic pressure sensors (APS), positions p_m in R^2 (units of wavelength), p_1 = 0
  * azimuth-only DOAs, u(theta) = [cos theta, sin theta], a_m(theta) = exp(j 2 pi p_m^T u(theta))
  * x(t) = diag(g)[A s(t) + n(t)], uncorrelated sources, unknown diag(sigma_s),
    known diag(sigma_n)  ->  R = diag(g)[A diag(sigma_s) A^H + diag(sigma_n)] diag(g)^H   (their eq. 5)
  * reference sensor g_1 = 1 (element-space) / |g_1| = 1 (co-array)
  * paper convention theta_n in [0, pi] (Sec. II; grid theta_d = pi d / D, Sec. IV) -- tested both
    with that restriction and with full azimuth [0, 2 pi).
Also: AVS version (their eq. 3, Q = 3M) and an element-space check of diag(g)A(theta).
All numbers printed here are written to ramamohan_setting_check_log.txt.
"""
import numpy as np, sys, time
from scipy.optimize import least_squares
from multiprocessing import Pool

TWO_PI = 2 * np.pi

def u(th):
    return np.stack([np.cos(th), np.sin(th)], axis=0)          # 2 x N

def A_aps(P, th):
    return np.exp(1j * TWO_PI * (P @ u(th)))                   # M x N

def A_avs(P, th):
    h = np.vstack([np.ones_like(th), np.cos(th), np.sin(th)])  # 3 x N
    a = A_aps(P, th)
    return np.vstack([h[k][None, :] * a for k in range(3)])     # 3M x N  (h kron a)

def cov(P, g, th, ss, sn, avs=False):
    A = A_avs(P, th) if avs else A_aps(P, th)
    B = A @ np.diag(ss) @ A.conj().T + np.diag(sn)
    return (g[:, None] * B) * g.conj()[None, :]

def mirror_2src(P, g, th, ss):
    """theta' = (theta_2 + pi, theta_1 + pi), gains g' = g * exp(j 2 pi p.(u1+u2)); a(theta_2+pi)*ramp = a(theta_1)."""
    s = u(th).sum(axis=1)                                       # u1 + u2
    gp = g * np.exp(1j * TWO_PI * (P @ s))
    thp = np.mod(np.array([th[1], th[0]]) + np.pi, TWO_PI)   # column n of the mirror reproduces column n of truth
    ssp = ss.copy()
    return gp, thp, ssp

# ---------------- arrays (p_1 = 0 is the phase reference, as in the paper) -------------
def arrays(rng):
    out = {}
    Pr = rng.uniform(-1.0, 1.0, size=(8, 2)); Pr[0] = 0.0     # random planar, 8 el., ~2 lambda aperture
    out['random_planar_M8'] = Pr
    ang = TWO_PI * np.arange(6) / 6                             # 6-el UCA, radius 0.5 lambda (W-F simulate a 6-el UCA)
    U = 0.5 * np.stack([np.cos(ang), np.sin(ang)], 1); out['UCA_M6_r0.5'] = U - U[0]
    L = np.array([[0, 0], [.5, 0], [1, 0], [1.5, 0], [0, .5], [0, 1], [0, 1.5]], float)
    out['Lshape_M7_d0.5'] = L
    return out

def circ_set_dist(a, b):
    """min over matchings of max circular distance between two DOA sets (rad)."""
    import itertools
    best = np.inf
    for perm in itertools.permutations(range(len(b))):
        d = np.abs(np.angle(np.exp(1j * (a - b[list(perm)]))))
        best = min(best, d.max())
    return best

# ---------------- multistart joint ML-type fit of R (noise-free) ------------------------
def unpack(x, M, N, Q):
    th = x[:N]; ss = np.exp(x[N:2 * N])
    la = np.concatenate([[0.0], x[2 * N:2 * N + Q - 1]])
    ph = np.concatenate([[0.0], x[2 * N + Q - 1:]])
    return th, ss, np.exp(la + 1j * ph)

def resid(x, P, R, sn, N, avs):
    Q = R.shape[0]
    th, ss, g = unpack(x, P.shape[0], N, Q)
    D = (cov(P, g, th, ss, sn, avs) - R) / np.linalg.norm(R)
    return np.concatenate([D.real.ravel(), D.imag.ravel()])

def one_start(args):
    P, R, sn, N, avs, lo, hi, seed = args
    rng = np.random.default_rng(seed)
    Q = R.shape[0]
    x0 = np.concatenate([rng.uniform(lo, hi, N), np.zeros(N),
                         np.zeros(Q - 1), rng.uniform(-np.pi, np.pi, Q - 1)])
    lb = np.concatenate([np.full(N, lo), np.full(N, -10), np.full(Q - 1, -5), np.full(Q - 1, -np.inf)])
    ub = np.concatenate([np.full(N, hi), np.full(N, 10), np.full(Q - 1, 5), np.full(Q - 1, np.inf)])
    x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)
    r = least_squares(resid, x0, bounds=(lb, ub), args=(P, R, sn, N, avs),
                      xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=3000)
    th, ss, g = unpack(r.x, P.shape[0], N, Q)
    return np.sqrt(2 * r.cost), np.mod(th, TWO_PI)

def multistart(P, R, sn, N, avs, lo, hi, th_true, nstart, seed0, pool):
    jobs = [(P, R, sn, N, avs, lo, hi, seed0 + k) for k in range(nstart)]
    res = pool.map(one_start, jobs)
    best_alt = np.inf; n_alt = 0; n_true = 0; best_alt_th = None
    for mis, th in res:
        d = circ_set_dist(th, th_true)
        if d < np.deg2rad(0.5):
            if mis < 1e-8: n_true += 1
        else:
            if mis < best_alt: best_alt, best_alt_th = mis, th
            if mis < 1e-8: n_alt += 1
    return best_alt, n_alt, n_true, best_alt_th

def main():
    log = open('ramamohan_setting_check_log.txt', 'w')
    def pr(*a):
        s = ' '.join(str(v) for v in a); print(s); log.write(s + '\n'); log.flush()
    rng = np.random.default_rng(20261130)
    ARR = arrays(rng)
    pr('# Ramamohan et al. (TSP 2023) exact-setting check;', time.strftime('%Y-%m-%d %H:%M'))
    for k, P in ARR.items():
        pr(f'array {k}: M={P.shape[0]}, p_1={P[0].tolist()}, rank(P)={np.linalg.matrix_rank(P)}')

    # ---- Test 1: closed-form mirror, covariance + element-space, N = 2 -----------------
    pr('\n## Test 1: closed-form two-source mirror (APS), 500 trials per array, theta ~ U(0, pi) (paper range)')
    for k, P in ARR.items():
        M = P.shape[0]; errs = []; es_errs = []; g1err = []; inside = 0; mind = []
        for t in range(500):
            th = np.sort(rng.uniform(0, np.pi, 2))
            ss = rng.uniform(0.5, 2.0, 2); sn = rng.uniform(0.05, 0.2, M)
            g = rng.uniform(0.5, 2.0, M) * np.exp(1j * rng.uniform(-np.pi, np.pi, M)); g[0] = 1.0
            gp, thp, ssp = mirror_2src(P, g, th, ss)
            R = cov(P, g, th, ss, sn); Rp = cov(P, gp, thp, ssp, sn)
            errs.append(np.linalg.norm(Rp - R) / np.linalg.norm(R))
            # element-space: diag(g')A(theta') equals diag(g)A(theta) column by column
            Es = gp[:, None] * A_aps(P, thp); E = g[:, None] * A_aps(P, th)
            es_errs.append(np.linalg.norm(Es - E) / np.linalg.norm(E))
            g1err.append(abs(gp[0] - 1.0))
            inside += int(np.all(thp <= np.pi + 1e-12))
            mind.append(np.rad2deg(circ_set_dist(thp, th)))
        pr(f'  {k}: max rel|R\'-R| = {max(errs):.2e}; max rel element-space err = {max(es_errs):.2e}; '
           f'max |g\'_1 - 1| = {max(g1err):.1e}; mirrored DOAs inside [0,pi]: {inside}/500; '
           f'min DOA displacement = {min(mind):.2f} deg')

    # ---- Test 2: their own phase argument extended to planar arrays ------------------
    pr('\n## Test 2: phase-difference argument (paper eqs. 7-9 with p_m in R^2): rho_2 - rho_1 = P (u_2 - u_1)')
    nsol = []; match = []
    for t in range(1000):
        th = rng.uniform(0, TWO_PI, 2)
        d = u(th)[:, 1] - u(th)[:, 0]                           # recovered uniquely when rank(P) = 2
        # all unit u1 with |u1 + d| = 1:  u1 = -d/2 +/- s * d_perp
        nd = np.linalg.norm(d); dp = np.array([-d[1], d[0]]) / nd
        s = np.sqrt(max(1 - nd ** 2 / 4, 0.0))
        sols = [(-d / 2 + sg * s * dp) for sg in (+1, -1)]
        nsol.append(len({tuple(np.round(x, 12)) for x in sols}))
        alt = [x for x in sols if np.linalg.norm(x - u(th)[:, 0]) > 1e-9][0]
        match.append(np.linalg.norm(alt - (-u(th)[:, 1])))
    pr(f'  1000 random pairs: number of (u1,u2) solutions = {sorted(set(nsol))}; '
       f'max |alt u1 - (-u2)| = {max(match):.1e}  (the second solution is the antipodal swap)')

    pool = Pool(12)
    NT, NS = 6, 120
    # ---- Test 3: multistart blind fit with DOAs restricted to [0, pi] vs full azimuth ----
    for (lo, hi, lab) in [(0.0, np.pi, '[0,pi] (paper convention)'), (0.0, TWO_PI, '[0,2pi) (full azimuth)')]:
        pr(f'\n## Test 3: multistart blind fit, APS, N=2, DOA bounds {lab}; {NT} scenarios x {NS} starts per array')
        for k, P in ARR.items():
            M = P.shape[0]; rows = []
            for t in range(NT):
                th = np.sort(rng.uniform(0.1, np.pi - 0.1, 2))
                ss = rng.uniform(0.5, 2.0, 2); sn = np.full(M, 0.1)
                g = rng.uniform(0.5, 2.0, M) * np.exp(1j * rng.uniform(-np.pi, np.pi, M)); g[0] = 1.0
                R = cov(P, g, th, ss, sn)
                ba, na, nt, bth = multistart(P, R, sn, 2, False, lo, hi, th, NS, 1000 * t, pool)
                rows.append((ba, na, nt, bth))
                pr(f'  {k} scen {t}: true DOA = {np.round(np.rad2deg(th),2).tolist()} deg; '
                   f'starts reaching truth (misfit<1e-8): {nt}/{NS}; exact alternatives: {na}/{NS}; '
                   f'best alternative misfit = {ba:.2e} at {np.round(np.rad2deg(bth),2).tolist() if bth is not None else None}')

    # ---- Test 4: N = 3 with full azimuth: no alternative expected -------------------
    pr(f'\n## Test 4: APS, N=3, full azimuth [0,2pi); {NT} scenarios x {NS} starts, random_planar_M8 and UCA_M6')
    for k in ['random_planar_M8', 'UCA_M6_r0.5']:
        P = ARR[k]; M = P.shape[0]
        for t in range(NT):
            th = np.sort(rng.uniform(0, TWO_PI, 3)); ss = rng.uniform(0.5, 2.0, 3); sn = np.full(M, 0.1)
            g = rng.uniform(0.5, 2.0, M) * np.exp(1j * rng.uniform(-np.pi, np.pi, M)); g[0] = 1.0
            R = cov(P, g, th, ss, sn)
            ba, na, nt, bth = multistart(P, R, sn, 3, False, 0.0, TWO_PI, th, NS, 5000 + 1000 * t, pool)
            pr(f'  {k} scen {t}: truth reached {nt}/{NS}; exact alternatives {na}/{NS}; best alt misfit {ba:.2e}')

    # ---- Test 5: AVS non-linear array, N=2, full azimuth: mirror broken? -----------------
    pr(f'\n## Test 5: AVS (Q=3M, h=[1,cos,sin]), N=2, full azimuth; ramp mirror residual + multistart')
    for k in ['random_planar_M8', 'UCA_M6_r0.5']:
        P = ARR[k]; M = P.shape[0]
        for t in range(4):
            th = np.sort(rng.uniform(0, TWO_PI, 2)); ss = rng.uniform(0.5, 2.0, 2); sn = np.full(3 * M, 0.1)
            g = rng.uniform(0.5, 2.0, 3 * M) * np.exp(1j * rng.uniform(-np.pi, np.pi, 3 * M)); g[0] = 1.0
            R = cov(P, g, th, ss, sn, avs=True)
            gp_aps, thp, ssp = mirror_2src(P, g[:M], th, ss)
            ramp = np.tile(gp_aps / g[:M], 3)
            Rp = cov(P, g * ramp, thp, ssp, sn, avs=True)
            ba, na, nt, bth = multistart(P, R, sn, 2, True, 0.0, TWO_PI, th, 60, 9000 + 100 * t, pool)
            pr(f'  {k} scen {t}: naive ramp-mirror rel misfit = {np.linalg.norm(Rp-R)/np.linalg.norm(R):.2e}; '
               f'multistart: truth {nt}/60, exact alternatives {na}/60, best alt misfit {ba:.2e}')

    # ---- Test 6: 3-D generalisation (outside the paper's azimuth-only model) -------
    pr('\n## Test 6 (outside paper model): 3-D array, 3 far-field APS sources, reflection q -> q - 2(n.q)n')
    errs = []
    for t in range(300):
        P3 = rng.uniform(-1, 1, (10, 3)); P3[0] = 0
        U = rng.normal(size=(3, 3)); U /= np.linalg.norm(U, axis=0)
        n = np.cross(U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]); n /= np.linalg.norm(n); h = n @ U[:, 0]
        Up = U - 2 * np.outer(n, n @ U)
        delta = Up[:, 0] - U[:, 0]
        ss = rng.uniform(0.5, 2, 3); sn = np.full(10, 0.1)
        g = rng.uniform(0.5, 2, 10) * np.exp(1j * rng.uniform(-np.pi, np.pi, 10)); g[0] = 1
        A = np.exp(1j * TWO_PI * P3 @ U); Ap = np.exp(1j * TWO_PI * P3 @ Up)
        gp = g * np.exp(-1j * TWO_PI * P3 @ delta)
        R = (g[:, None] * (A @ np.diag(ss) @ A.conj().T + np.diag(sn))) * g.conj()[None, :]
        Rp = (gp[:, None] * (Ap @ np.diag(ss) @ Ap.conj().T + np.diag(sn))) * gp.conj()[None, :]
        errs.append(np.linalg.norm(Rp - R) / np.linalg.norm(R))
    pr(f'  300 trials, M=10 random 3-D array, p_1 = 0, g\'_1 = g_1: max rel|R\'-R| = {max(errs):.2e}')
    pool.close(); log.close()

if __name__ == '__main__':
    t0 = time.time(); main(); print('elapsed', round(time.time() - t0, 1), 's')
