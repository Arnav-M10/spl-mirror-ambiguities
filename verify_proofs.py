#!/usr/bin/env python3
"""verify_proofs.py -- numerical verification of every claim in proofs.tex / proofs.md.
Run:  python verify_proofs.py            (all sections, < 10 min on a laptop)
      python verify_proofs.py A L D      (selected sections)
Prints one PASS/FAIL line per claim and writes verify_tables/*.csv.
Model: C = diag(g) A R A^H diag(g)^H + s2 I,  A_ip = exp(i r_i . q_p),  |q_p| = k (shell)."""
import sys, os, time
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vp_core import *

RESULTS = []
np.seterr(over="ignore", invalid="ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_tables")
os.makedirs(OUT, exist_ok=True)

def check(name, cond, detail):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}", flush=True)

def rand_cfg(rng, M, P, d, k=2.0, ap=2.0):
    r = rng.uniform(-ap, ap, (M, d)); U = rand_unit(rng, P, d)
    g = np.exp(rng.normal(0, 0.3, M) + 1j * rng.uniform(-np.pi, np.pi, M))
    Pw = rng.uniform(0.5, 2, P)
    return r, U, g, Pw

def rand_R(rng, P):
    X = rng.standard_normal((P, P)) + 1j * rng.standard_normal((P, P))
    return X @ X.conj().T / P + 0.1 * np.eye(P)

# ======================================================================= A
def section_A():
    print("\n=== Section A: reflection theorem (exact / global) ===")
    rng = np.random.default_rng(101); k = 2.0

    # A1 ramp-set characterisation: numerical root search vs analytic D(Q)
    def search(Q, kknown, ninit):
        d = Q.shape[1]; sols = []
        for _ in range(ninit):
            if kknown:
                f = lambda x: (np.sum((Q + x) ** 2, 1) - k ** 2) / k ** 2
                x0 = rng.uniform(-2 * k, 2 * k, d)
            else:
                f = lambda x: (np.sum((Q + x[:d]) ** 2, 1) - x[d] ** 2) / k ** 2
                x0 = np.r_[rng.uniform(-2 * k, 2 * k, d), k * rng.uniform(0.5, 2)]
            s = least_squares(f, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
            if np.max(np.abs(s.fun)) < 1e-12:
                sols.append(s.x[:d])
        return np.array(sols).reshape(-1, d)
    worst = 0; tab = []; nz_hi = 0
    for d in (2, 3, 4):
        for P in range(1, d + 3):
            nsol = nnz = 0
            for t in range(6):
                Q = k * rand_unit(rng, P, d)
                Vp, c = ramp_set(Q)
                S = search(Q, True, 30)
                nsol += len(S)
                for s in S:
                    worst = max(worst, np.linalg.norm(s - Vp.T @ (Vp @ s)),
                                abs(np.linalg.norm(s + c) - np.linalg.norm(c)))
                    nnz += np.linalg.norm(s) > 1e-6
                if P >= d + 1: nz_hi += int(np.sum(np.linalg.norm(S, axis=1) > 1e-6))
            tab.append((d, P, nsol, nnz))
    check("A1 ramp set D(Q) = {delta in V^perp : |delta+c|=|c|} (all numerical roots inside)",
          worst < 1e-10, f"max deviation of {sum(t[2] for t in tab)} numerical roots from analytic set = {worst:.2e}")
    check("A1b P >= d+1 generic arrivals: D(Q) = {0}", nz_hi == 0,
          f"nonzero roots found for P>=d+1 (d=2,3,4; 6 configs x 30 starts each): {nz_hi}")
    with open(os.path.join(OUT, "A1_rampset_roots.csv"), "w") as fh:
        fh.write("d,P,n_zero_residual_roots,n_nonzero_roots\n")
        for t in tab: fh.write(",".join(map(str, t)) + "\n")

    # A2 sufficiency: Householder mirror leaves C exactly unchanged, correlated sources, any d
    for d, P, M, ntr in ((2, 2, 8, 200), (3, 3, 12, 200), (4, 4, 14, 50)):
        mx = 0; refl = 0; disp = []
        for t in range(ntr):
            r = rng.uniform(-2, 2, (M, d)); Q = k * rand_unit(rng, P, d)
            g = np.exp(rng.normal(0, .3, M) + 1j * rng.uniform(-np.pi, np.pi, M)); R = rand_R(rng, P)
            n, h, Qr, delta = householder_mirror(Q)
            refl = max(refl, np.max(np.abs(Qr - (Q + delta))))
            g2 = g * np.exp(-1j * r @ delta)
            C1 = cov(g, r, Q, R, 0.3); C2 = cov(g2, r, Qr, R, 0.3)
            mx = max(mx, np.max(np.abs(C1 - C2)) / np.max(np.abs(C1)))
            disp.append(np.linalg.norm(delta) / k)
        check(f"A2 exact mirror d={d}, P={P} (correlated R, M={M}, {ntr} trials)", mx < 1e-12 and refl < 1e-12,
              f"max rel|dC| = {mx:.1e}; |reflection - translation| = {refl:.1e}; median |delta|/k = {np.median(disp):.3f}")

    # A3 counterexample to 'N>=2 sources + 1 reference sensor suffice' (2-D, non-linear array)
    mx = 0; mind = 9; ntr = 200
    for t in range(ntr):
        r = rng.uniform(-2, 2, (8, 2)); r[0] = 0.0          # reference sensor at origin
        Q = k * rand_unit(rng, 2, 2); R = np.diag(rng.uniform(.5, 2, 2))
        g = np.exp(rng.normal(0, .3, 8) + 1j * rng.uniform(-np.pi, np.pi, 8)); g[0] = 1.0
        n, h, Qr, delta = householder_mirror(Q)
        g2 = g * np.exp(-1j * r @ delta)
        assert abs(g2[0] - 1) < 1e-15
        mx = max(mx, np.max(np.abs(cov(g, r, Q, R, .1) - cov(g2, r, Qr, R, .1))))
        mind = min(mind, np.linalg.norm(delta) / k)
    check("A3 2-D, 2 sources, reference gain fixed: exact distinct alternative exists",
          mx < 1e-12 and mind > 0, f"{ntr}/{ntr} trials; max|dC| = {mx:.1e}; min |delta|/k = {mind:.4f}")

    # A4 P <= d-1: continuous family (3-D, P=2 -> circle of mirrors)
    mx = 0; nfam = 0
    for t in range(50):
        r = rng.uniform(-2, 2, (10, 3)); Q = k * rand_unit(rng, 2, 3); R = rand_R(rng, 2)
        g = np.exp(1j * rng.uniform(-np.pi, np.pi, 10))
        Vp, c = ramp_set(Q)                      # V^perp is 2-D; D = circle through 0, centre -c
        e1 = -c / np.linalg.norm(c); e2 = np.cross(Vp[0], Vp[1]); e2 = np.cross(e2, e1)
        e2 /= np.linalg.norm(e2)
        for th in np.linspace(0.3, 2 * np.pi - 0.3, 7):
            delta = -c + np.linalg.norm(c) * (np.cos(th) * (-e1) + np.sin(th) * e2)
            Q2 = Q + delta
            assert np.allclose(np.linalg.norm(Q2, axis=1), k)
            mx = max(mx, np.max(np.abs(cov(g, r, Q, R) - cov(g * np.exp(-1j * r @ delta), r, Q2, R))))
            nfam += 1
    check("A4 3-D, P=2: a whole circle of exact mirrors (dim D = d-m-1 = 1)", mx < 1e-12,
          f"{nfam} family members; max|dC| = {mx:.1e}")

    # A5 k unknown: D_unk = V^perp; P = d continuous family; P = d+1 identifiable (refutes 'd+2')
    mx = 0
    for d in (2, 3):
        for t in range(30):
            r = rng.uniform(-2, 2, (10, d)); Q = k * rand_unit(rng, d, d); R = rand_R(rng, d)
            g = np.exp(1j * rng.uniform(-np.pi, np.pi, 10))
            Vp, c = ramp_set(Q); n = Vp[0]
            for tt in np.linspace(-3, 3, 7):
                Q2 = Q + tt * n; kk = np.linalg.norm(Q2, axis=1)
                mx = max(mx, np.ptp(kk), np.max(np.abs(cov(g, r, Q, R) - cov(g * np.exp(-1j * r @ (tt * n)), r, Q2, R))))
    check("A5a k unknown, P=d: exact one-parameter family delta = t n, k'(t) = |q_p + t n|", mx < 1e-12,
          f"d=2,3; 30 configs x 7 values t in [-3,3]; max(spread of k', |dC|) = {mx:.1e}")
    nz = 0; nroots = 0
    for d in (2, 3):
        for t in range(10):
            Q = k * rand_unit(rng, d + 1, d)
            S = search(Q, False, 30); nroots += len(S)
            nz += int(np.sum(np.linalg.norm(S, axis=1) > 1e-6))
    check("A5b k unknown, P=d+1 generic: no exact ramp (minimal count is d+1, not d+2)", nz == 0,
          f"{nroots} zero-residual roots of |q_p+delta| = k' found, nonzero: {nz}")
    # local check: Fisher with k unknown, P = d+1, rank deficiency = gauge only
    defs = []
    for d in (2, 3):
        for t in range(10):
            M = 10; r, U, g, Pw = rand_cfg(rng, M, d + 1, d)
            dC, lab = model_derivs(r, U, k, g, Pw, 1.0, blocks=("alpha", "phi", "ang", "pow", "k"))
            rk, s = numrank(jac_offdiag(dC)); defs.append(len(dC) - rk)
    check("A5c k unknown, P=d+1 generic: Jacobian nullity = 2 (gauge only)", all(x == 2 for x in defs),
          f"nullities over 20 configs: {sorted(set(defs))}")
    # P = d+1 but co-hyperplanar (4 arrivals on one small circle, 3-D): continuous exact family
    mx = 0
    for t in range(20):
        n = rand_unit(rng, 1, 3)[0]; h = rng.uniform(.2, .8)
        tb = tangent_basis(n); ph = rng.uniform(0, 2 * np.pi, 4)
        Q = k * (h * n + np.sqrt(1 - h * h) * (np.cos(ph)[:, None] * tb[0] + np.sin(ph)[:, None] * tb[1]))
        r = rng.uniform(-2, 2, (10, 3)); R = rand_R(rng, 4); g = np.exp(1j * rng.uniform(-np.pi, np.pi, 10))
        for tt in (-1.5, 0.7, 2.2):
            Q2 = Q + tt * n
            mx = max(mx, np.ptp(np.linalg.norm(Q2, axis=1)),
                     np.max(np.abs(cov(g, r, Q, R) - cov(g * np.exp(-1j * r @ (tt * n)), r, Q2, R))))
    check("A5d k unknown, 4 concyclic arrivals in 3-D: exact continuous family", mx < 1e-12, f"max = {mx:.1e}")

    # A6 counting: off-diagonal Jacobian nullity = 2 + max(0, dP - (M-1)(M-2)); full data: (M-1)^2
    tab = []; okc = True
    for d in (2, 3):
        for M in range(3, 9):
            for P in range(d + 1, d + 6):
                for t in range(2):
                    r, U, g, Pw = rand_cfg(rng, M, P, d)
                    dC, lab = model_derivs(r, U, k, g, Pw, 1.0, blocks=("alpha", "phi", "ang", "pow"))
                    rk, s = numrank(jac_offdiag(dC)); no = len(dC) - rk
                    dC2, _ = model_derivs(r, U, k, g, Pw, 1.0, blocks=("alpha", "phi", "ang", "pow", "s2"))
                    rk2, s2 = numrank(jac_full(dC2)); nf = len(dC2) - rk2
                    po = 2 + max(0, d * P - (M - 1) * (M - 2)); pf = 2 + max(0, d * P - (M - 1) ** 2)
                    okc &= (no == po) and (nf == pf)
                tab.append((d, M, P, (M - 1) * (M - 2), d * P, no, po, nf, pf))
    with open(os.path.join(OUT, "A6_counting.csv"), "w") as fh:
        fh.write("d,M,P,(M-1)(M-2),dP,nullity_offdiag,predicted_offdiag,nullity_full_s2unknown,predicted_full\n")
        for t in tab: fh.write(",".join(map(str, t)) + "\n")
    r4 = [t for t in tab if t[0] == 3 and t[1] == 4 and t[2] == 4][0]
    check("A6 counting law (necessary count (M-1)(M-2) >= dP is also generically sufficient for local rank)",
          okc, f"{len(tab)} (d,M,P) cases x 2 draws all match; e.g. d=3,M=4,P=4: off-diag nullity {r4[5]} (=2 gauge + {r4[5]-2})")

    # A7 lattice aliasing: square lattice, spacing lambda; continuum D={0} but aliased mirror exact
    lam = 2 * np.pi / k; ok7 = 0; mx = 0; mxoff = 9; ntried = 0
    xs = np.arange(6) * lam; r = np.array([[x, y] for x in xs for y in xs])
    while ok7 < 20 and ntried < 2000:
        ntried += 1
        Q12 = k * rand_unit(rng, 2, 2); n, h, _, d12 = householder_mirror(Q12)
        ell = k * np.array(rng.choice([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [1, -1]]))
        # q3 on |q|=k and |q + d12 - ell| = k
        cc = -(d12 - ell); L = np.linalg.norm(cc)
        if L >= 2 * k or L < 1e-6: continue
        mid = cc / 2; perp = np.array([-cc[1], cc[0]]) / L; hh = np.sqrt(k * k - (L / 2) ** 2)
        q3 = mid + hh * perp
        Q = np.vstack([Q12, q3]); Q2 = np.vstack([Q12 + d12, q3 + d12 - ell])
        if np.min(np.linalg.norm(Q[:, None] - Q[None], axis=2) + 10 * np.eye(3)) < 0.2 * k: continue
        Vp, c = ramp_set(Q)
        if Vp.shape[0] != 0 and np.linalg.norm(c) > 1e-9: continue
        R = np.diag(rng.uniform(.5, 2, 3)); g = np.exp(1j * rng.uniform(-np.pi, np.pi, len(r)))
        C1 = cov(g, r, Q, R); C2 = cov(g * np.exp(-1j * r @ d12), r, Q2, R)
        mx = max(mx, np.max(np.abs(C1 - C2)))
        ro = np.vstack([r, [[0.37 * lam, 0.61 * lam]]]); go = np.r_[g, 1.0]
        mxoff = min(mxoff, np.max(np.abs(cov(go, ro, Q, R) - cov(go * np.exp(-1j * ro @ d12), ro, Q2, R))))
        ok7 += 1
    check("A7 lattice aliasing: 6x6 lattice at spacing lambda, 3 waves with continuum D={0}, aliased mirror exact",
          ok7 >= 20 and mx < 1e-11, f"{ok7} examples; max|dC| on lattice = {mx:.1e}; same alternative with one off-lattice sensor: min max|dC| = {mxoff:.2f}")

    # A9 nonparametric density at a fixed finite array: necessity FAILS (dimension count)
    M = 6; nb = 400; rr = rng.uniform(-1, 1, (M, 2)) * 2 * np.pi / k; ang = np.arange(nb) * 2 * np.pi / nb
    Qb = k * np.c_[np.cos(ang), np.sin(ang)]; A = steer(rr, Qb)
    iu = np.triu_indices(M)
    Lmap = np.array([np.r_[np.outer(A[:, b], A[:, b].conj())[iu].real, np.outer(A[:, b], A[:, b].conj())[iu].imag] for b in range(nb)]).T
    rk = np.linalg.matrix_rank(Lmap); kv = np.linalg.svd(Lmap)[2][-1]
    w0 = np.ones(nb) / nb; w1 = w0 + 0.9 * kv * w0.min() / np.max(np.abs(kv))
    C0 = (A * w0) @ A.conj().T; C1 = (A * w1) @ A.conj().T
    check("A9 nonparametric density, fixed finite array (M=6, 400 bins): two different positive densities give identical C",
          np.max(np.abs(C0 - C1)) < 1e-12 and w1.min() > 0 and rk < nb,
          f"rank of density->covariance map = {rk} (< {nb}); ||w1-w0||_2/||w0||_2 = {np.linalg.norm(w1-w0)/np.linalg.norm(w0):.3f}; max|dC| = {np.max(np.abs(C0-C1)):.1e} (calibrated array)")

    # A8 frame theorem ingredients
    # (a) tensor-Prony on the torus: N^d grid, N >= 2Pbar, any 2Pbar distinct torus points -> full column rank
    okp = True; worstc = 0
    for d in (2, 3):
        for Pb in (2, 3, 4):
            N = 2 * Pb; Delta = 0.2 * 2 * np.pi / k
            grid = np.array(np.meshgrid(*[np.arange(N)] * d, indexing="ij")).reshape(d, -1).T * Delta
            for t in range(20):
                kap = rng.uniform(-np.pi / Delta, np.pi / Delta, (2 * Pb, d))
                if t < 5:   # adversarial: share coordinates (same projections) to stress the grouping argument
                    kap[1, 0] = kap[0, 0]; kap[2, 1:] = kap[0, 1:]
                E = np.exp(1j * grid @ kap.T)
                s = np.linalg.svd(E, compute_uv=False); worstc = max(worstc, s[0] / s[-1])
                okp &= s[-1] > 1e-8 * s[0]
    check("A8a tensor-Prony lemma: N=2Pbar grid points per axis separate any 2Pbar torus points", okp,
          f"d=2,3, Pbar=2..4, 60 point sets (15 adversarial); worst condition number {worstc:.1e}")
    # A8c three axis arms (tripod) cannot separate the two alternating tetrahedra inscribed in the sphere
    lam = 2 * np.pi / k; ar = np.arange(1, 9) * 0.2 * lam
    rt = np.vstack([[0, 0, 0]] + [np.outer(ar, e) for e in np.eye(3)])
    cube = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float) / np.sqrt(3)
    Te = k * cube[np.prod(cube, 1) > 0]; To = k * cube[np.prod(cube, 1) < 0]
    gt = np.exp(1j * rng.uniform(-np.pi, np.pi, len(rt)))
    dt = np.max(np.abs(cov(gt, rt, Te, np.eye(4)) - cov(gt, rt, To, np.eye(4))))
    rt2 = np.vstack([rt, [[0.1 * lam, 0.2 * lam, 0.3 * lam]]]); gt2 = np.r_[gt, 1]
    dt2 = np.max(np.abs(cov(gt2, rt2, Te, np.eye(4)) - cov(gt2, rt2, To, np.eye(4))))
    check("A8c tripod of axis arms (25 sensors, calibrated) cannot separate the two cube tetrahedra (why (F) needs a planar grid in 3-D)",
          dt < 1e-12 and dt2 > 1e-3, f"max|dC| tripod = {dt:.1e}; with one off-axis sensor = {dt2:.2f}")
    # (b) global multistart on an L-shaped frame (d=2): only ramp-type equivalences exist
    lam = 2 * np.pi / k
    for P in (2, 3):
        Lr = 2 * P; Dl = 0.2 * lam          # arms n = 0..L with L = 2*Pbar (theorem hypothesis), spacing < lambda/4
        r = np.array([[0, 0]] + [[n * Dl, 0] for n in range(1, Lr + 1)] + [[0, m * Dl] for m in range(1, Lr + 1)], float)
        M = len(r)
        th = np.sort(rng.uniform(0, 2 * np.pi, P)); Pw = rng.uniform(.6, 1.5, P)
        g = np.exp(rng.normal(0, .2, M) + 1j * rng.uniform(-np.pi, np.pi, M))
        Ut = np.c_[np.cos(th), np.sin(th)]
        C0 = cov(g, r, k * Ut, np.diag(Pw)); iu = np.triu_indices(M, 1)
        def res(x):
            a = x[:M]; ph = np.r_[0.0, x[M:2 * M - 1]]; ang = x[2 * M - 1:2 * M - 1 + P]; lp = x[2 * M - 1 + P:]
            gg = np.exp(a + 1j * ph); UU = np.c_[np.cos(ang), np.sin(ang)]
            C = cov(gg, r, k * UU, np.diag(np.exp(lp)))
            dd = (C - C0)[iu]; return np.r_[dd.real, dd.imag]
        sols = []; nstart = 150
        for s in range(nstart):
            x0 = np.r_[rng.normal(0, .3, M), rng.uniform(-np.pi, np.pi, M - 1), rng.uniform(0, 2 * np.pi, P), rng.normal(0, .3, P)]
            o = least_squares(res, x0, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=3000)
            if np.sqrt(np.mean(o.fun ** 2)) < 1e-9:
                sols.append(np.sort(np.mod(o.x[2 * M - 1:2 * M - 1 + P], 2 * np.pi)))
        sols = np.array(sols)
        # classify: truth or Householder mirror
        n_, h_, Qr, _ = householder_mirror(k * Ut) if P == 2 else (None, None, None, None)
        thm = np.sort(np.mod(np.arctan2(Qr[:, 1], Qr[:, 0]), 2 * np.pi)) if P == 2 else None
        def angd(a, b): return np.max(np.abs(np.angle(np.exp(1j * (a - b)))))
        ntru = sum(angd(s, th) < 1e-6 for s in sols)
        nmir = sum(angd(s, thm) < 1e-6 for s in sols) if P == 2 else 0
        nother = len(sols) - ntru - nmir
        check(f"A8b L-shaped frame (M={M}, spacing 0.2 lambda), P={P}: every exact solution is truth{' or mirror' if P==2 else ''}",
              nother == 0 and ntru > 0 and (P == 3 or nmir > 0),
              f"{nstart} random starts: {len(sols)} exact fits = {ntru} truth + {nmir} mirror + {nother} other")


# ======================================================================= L
def whiten_cols(C, dCs):
    """columns = real vectorisation of C^{-1/2} X C^{-1/2}: Euclidean inner product = Slepian-Bangs (T=1)"""
    w, V = np.linalg.eigh(C); Cm = V @ np.diag(w ** -0.5) @ V.conj().T
    return np.array([np.r_[(Cm @ X @ Cm).real.ravel(), (Cm @ X @ Cm).imag.ravel()] for X in dCs]).T

def proj_out(B, N, rtol=1e-10):
    U, s, Vt = np.linalg.svd(N, full_matrices=False); Ur = U[:, s > rtol * s[0]]
    return B - Ur @ (Ur.T @ B)

def dir_of(d, a, e=None):
    return np.array([np.cos(a), np.sin(a)]) if d == 2 else np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

def sph_tb(d, a, e=None):
    if d == 2: return np.array([[-np.sin(a), np.cos(a)]])
    return np.array([[-np.sin(a), np.cos(a), 0.], [-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)]])

def exact_parts(r, U, k, g, Pw, s2, tb):
    """Pi A (tangent derivatives per unit wavevector) and Pi D (radial derivatives), both projected off
    the gain/power/noise span G (all M phases, M log-amplitudes, P powers, s2)."""
    dCg, _ = model_derivs(r, U, k, g, Pw, s2, blocks=("alpha", "phi", "pow", "s2"), tb=tb)
    dCa, _ = model_derivs(r, U, k, g, Pw, s2, blocks=("ang",), tb=tb)
    dCr, _ = model_derivs(r, U, k, g, Pw, s2, blocks=("rad",), tb=tb)
    C = cov(g, r, k * U, np.diag(Pw), s2)
    Ng = whiten_cols(C, dCg)
    return proj_out(whiten_cols(C, dCa) / k, Ng), proj_out(whiten_cols(C, dCr), Ng)

def gamma_n(PA, PD, T, n):
    v = T @ n; vh = v / np.linalg.norm(v); m = len(v)
    Y = np.linalg.svd(np.eye(m) - np.outer(vh, vh))[0][:, :m - 1]
    G = proj_out(PD, PA @ Y); return G.T @ G, vh

def brute_blind_fisher(r, ang, k, g, Pw, s2, d, h=1e-6):
    """INDEPENDENT route: central finite differences of C in the raw parameters
    (log|g_i|, arg g_i, azimuth[, elevation], P_p, s2); blind DOA Fisher = pinv-Schur complement."""
    M = len(g); P = len(Pw); na = (d - 1) * P
    th0 = np.r_[np.log(np.abs(g)), np.angle(g), ang, Pw, s2]
    def Cof(th):
        gg = np.exp(th[:M] + 1j * th[M:2 * M]); a = th[2 * M:2 * M + na]
        Q = k * np.array([dir_of(d, a[p], a[P + p] if d == 3 else None) for p in range(P)])
        return cov(gg, r, Q, np.diag(th[2 * M + na:2 * M + na + P]), th[-1])
    C = Cof(th0); dC = []
    for j in range(len(th0)):
        e = np.zeros(len(th0)); e[j] = h; dC.append((Cof(th0 + e) - Cof(th0 - e)) / (2 * h))
    J = fisher(C, dC)
    io = np.r_[2 * M:2 * M + na]; inu = np.setdiff1d(np.arange(len(th0)), io)
    return J[np.ix_(io, io)] - J[np.ix_(io, inu)] @ np.linalg.pinv(J[np.ix_(inu, inu)], rcond=1e-12) @ J[np.ix_(inu, io)]

def ang_to_tangent(ang, k, d, P, tb):
    """x = B w, x = tangent coordinates in wavevector units"""
    B = np.zeros(((d - 1) * P, (d - 1) * P))
    for p in range(P):
        if d == 2:
            a = ang[p]; B[p, p] = k * tb[p][0] @ np.array([-np.sin(a), np.cos(a)])
        else:
            a, e = ang[p], ang[P + p]
            da = np.array([-np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), 0]); de = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])
            for m in range(2):
                B[2 * p + m, p] = k * tb[p][m] @ da; B[2 * p + m, P + p] = k * tb[p][m] @ de
    return B

def section_L():
    print("\n=== Section L: local theorem, exact profiled Fisher information, scaling constant ===")
    rng = np.random.default_rng(202); k = 2.0

    # L1 first-order null space = gauge (2) + dim span{u_p}^perp ; null vector = ramp + tangent shift
    cases = []; ok = True; vecerr = 0
    for d, P, kind in ((3, 4, "generic"), (3, 5, "generic"), (3, 3, "generic(global mirror only)"), (3, 4, "great circle"),
                       (3, 6, "tilted great circle"), (3, 2, "two sources"), (2, 3, "generic"), (2, 2, "antipodal pair")):
        nulls = []
        for t in range(10):
            M = 12; r = rng.uniform(-2, 2, (M, d))
            if kind == "generic" or kind.startswith("generic(") or kind == "two sources": U = rand_unit(rng, P, d)
            elif kind == "antipodal pair": u = rand_unit(rng, 1, d)[0]; U = np.array([u, -u])
            else:
                n0 = np.array([0, 0, 1.]) if kind == "great circle" else rand_unit(rng, 1, 3)[0]
                tb0 = tangent_basis(n0)
                while True:   # distinct directions (>= 5 deg apart); near-coincident pairs are ill-conditioned, not null
                    ph = rng.uniform(0, 2 * np.pi, P); dph = np.abs(np.angle(np.exp(1j * (ph[:, None] - ph[None]))))
                    if np.min(dph + 9 * np.eye(P)) > np.radians(5): break
                U = np.cos(ph)[:, None] * tb0[0] + np.sin(ph)[:, None] * tb0[1]
            g = np.exp(rng.normal(0, .3, M) + 1j * rng.uniform(-np.pi, np.pi, M)); Pw = rng.uniform(.5, 2, P)
            tb = [tangent_basis(u) for u in U]
            dC, lab = model_derivs(r, U, k, g, Pw, 1.0, blocks=("alpha", "phi", "ang", "pow", "s2"), tb=tb)
            Jm = jac_full(dC); rk, s = numrank(Jm); nul = len(dC) - rk; nulls.append(nul)
            sp = np.linalg.svd(U)[1]; dimperp = d - int((sp > 1e-9).sum())
            ok &= (nul == 2 + dimperp)
            if dimperp >= 1:   # analytic null vector: phases -k? no: phi_i = -delta.r_i, x_p = P_T delta, delta in span{u}^perp
                Vt = np.linalg.svd(U)[2]; delta = Vt[-1]
                x = np.zeros(len(dC))
                for j, l in enumerate(lab):
                    if l[0] == "phi": x[j] = -r[l[1]] @ delta
                    if l[0] == "ang": x[j] = tb[l[1]][l[2]] @ delta / k
                vecerr = max(vecerr, np.linalg.norm(Jm @ x) / (np.linalg.norm(Jm, 2) * np.linalg.norm(x)))
        cases.append(f"{kind} d={d} P={P}: nullity {sorted(set(nulls))}")
    check("L1 first-order null space = gauge(2) + span{u_p}^perp (arrivals on a hyperplane through 0)", ok and vecerr < 1e-12,
          "(great-circle draws use >=5 deg separation) " + "; ".join(cases) + f"; analytic ramp null vector residual {vecerr:.1e}")

    # L2/L3: exact identities vs brute-force finite-difference Fisher, >= 30 random configurations
    e2 = []; e3 = []; lb_ok = True; nconf = 0; tab = []
    for t in range(36):
        d = 3 if t < 28 else 2
        M = int(rng.integers(9, 17)); P = int(rng.integers(d + 1, d + 4)); s2 = float(10 ** rng.uniform(-1, 1))
        r = rng.uniform(-2, 2, (M, d))
        while True:   # distinct directions, pairwise angle >= 5 deg (near-coincident pairs are ill-conditioned)
            az = rng.uniform(0, 2 * np.pi, P)
            el = rng.uniform(-1.2, 1.2, P) if d == 3 else None
            if d == 3 and t % 4 == 0: el = rng.uniform(-0.1, 0.1, P)          # near-degenerate configurations too
            U = np.array([dir_of(d, az[p], el[p] if d == 3 else None) for p in range(P)])
            if np.max(U @ U.T - 2 * np.eye(P)) < np.cos(np.radians(5)): break
        ang = np.r_[az, el] if d == 3 else az
        tb = [sph_tb(d, az[p], el[p] if d == 3 else None) for p in range(P)]
        g = np.exp(rng.normal(0, .3, M) + 1j * rng.uniform(-np.pi, np.pi, M)); Pw = rng.uniform(.5, 2, P)
        Jw = brute_blind_fisher(r, ang, k, g, Pw, s2, d)
        Binv = np.linalg.inv(ang_to_tangent(ang, k, d, P, tb)); Jx = Binv.T @ Jw @ Binv
        T = np.vstack(tb)
        PA, PD = exact_parts(r, U, k, g, Pw, s2, tb)
        GamG = PD.T @ PD
        lhs = T.T @ Jx @ T; rhs = U.T @ GamG @ U
        e2.append(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs))
        E = U.T @ U / P; w, V = np.linalg.eigh(E); n = V[:, 0]; lmin = w[0]
        Gn, vh = gamma_n(PA, PD, T, n); eps = U @ n; eh = eps / np.linalg.norm(eps)
        crb_brute = vh @ np.linalg.inv(Jx) @ vh
        pred = (1 - lmin) / (eh @ Gn @ eh)
        e3.append(abs(lmin * crb_brute - pred) / pred)
        lb1 = (1 - lmin) / (lmin * (eh @ GamG @ eh)); lb2 = (1 - lmin) / (lmin * np.linalg.eigvalsh(GamG)[-1])
        lb_ok &= (crb_brute >= lb1 * (1 - 1e-6)) and (lb1 >= lb2 * (1 - 1e-9))
        tab.append((t, d, M, P, s2, lmin, crb_brute, pred / lmin, e2[-1], e3[-1]))
        nconf += 1
    with open(os.path.join(OUT, "L23_exact_fisher_vs_bruteforce.csv"), "w") as fh:
        fh.write("config,d,M,P,sigma2,lambda_min_E,CRB_v_bruteforce,CRB_v_formula,relerr_identity_TJT,relerr_CRB_identity\n")
        for x in tab: fh.write(",".join(f"{y:.6g}" if isinstance(y, float) else str(y) for y in x) + "\n")
    check("L2 exact identity T^T J_blind T = U^T Gamma_G U (vs finite-difference brute force)", max(e2) < 1e-2,
          f"{nconf} configs (d=2,3; M 9-16; P d+1..d+3; s2 0.1-10): max rel err {max(e2):.1e}, median {np.median(e2):.1e}")
    check("L3 exact CRB identity lambda_min(E) CRB_v = (1-lambda_min)/(eps^T Gamma_n eps) (vs brute force)", max(e3) < 1e-2,
          f"{nconf} configs: max rel err {max(e3):.1e}, median {np.median(e3):.1e}")
    check("L3b rigorous bound CRB_v >= (1-lmin)/(lmin eps^T Gamma_G eps) >= (1-lmin)/(lmin lambda_max(Gamma_G))", lb_ok,
          f"holds in all {nconf} configs")

    # L4 near-degenerate scaling: lambda_min(E) * CRB -> kappa_0 = 1/(c_perp^T Gamma_n^(0) c_perp)
    fam_rows = []; okL4 = True; slopes = []
    for fam in range(3):
        M = 12; P = 5; r = rng.uniform(-2, 2, (M, 3)); az = np.sort(rng.uniform(0, 2 * np.pi, P))
        cpat = rng.uniform(-1, 1, P); g = np.exp(rng.normal(0, .3, M) + 1j * rng.uniform(-np.pi, np.pi, M))
        Pw = rng.uniform(.5, 2, P); s2 = 1.0
        def cfg(a):
            el = a * cpat
            return (np.array([dir_of(3, x, e) for x, e in zip(az, el)]), [sph_tb(3, x, e) for x, e in zip(az, el)])
        U0, tb0 = cfg(0.0); T0 = np.vstack(tb0); PA0, PD0 = exact_parts(r, U0, k, g, Pw, s2, tb0)
        G0, _ = gamma_n(PA0, PD0, T0, np.array([0, 0, 1.]))
        Upl = np.c_[np.cos(az), np.sin(az)]; cperp = cpat - Upl @ np.linalg.lstsq(Upl, cpat, rcond=None)[0]
        ch = cperp / np.linalg.norm(cperp); kappa0 = 1 / (ch @ G0 @ ch)
        aa = np.logspace(-3.5, -0.7, 9); L = []; S = []
        for a in aa:
            U, tb = cfg(a); T = np.vstack(tb); PA, PD = exact_parts(r, U, k, g, Pw, s2, tb)
            Jx = PA.T @ PA; CRB = np.linalg.inv(Jx)
            E = U.T @ U / P; w, V = np.linalg.eigh(E); n = V[:, 0]; lmin = w[0]
            Gn, vh = gamma_n(PA, PD, T, n); crbv = vh @ CRB @ vh
            elstd = np.degrees(np.mean(np.sqrt([CRB[2 * p + 1, 2 * p + 1] for p in range(P)])) / k)
            elpred = np.degrees(np.sqrt(kappa0 / (P * lmin)) / k)
            fam_rows.append((fam, a, lmin, crbv, lmin * crbv / kappa0, np.linalg.eigvalsh(CRB)[-1] / crbv, elstd, elpred, kappa0))
            L.append(lmin); S.append(np.sqrt(crbv))
        sl = np.polyfit(np.log(L[:3]), np.log(S[:3]), 1)[0]; slopes.append(sl)
        last = [x for x in fam_rows if x[0] == fam][0]
        okL4 &= abs(last[4] - 1) < 0.02 and abs(last[5] - 1) < 1e-3 and abs(sl + 0.5) < 0.01 and abs(last[6] / last[7] - 1) < 0.02
    with open(os.path.join(OUT, "L4_scaling.csv"), "w") as fh:
        fh.write("family,tilt_a,lambda_min_E,CRB_v,lambda_min*CRB_v/kappa0,lambda_max(CRB)/CRB_v,mean_elev_std_deg,predicted_elev_std_deg,kappa0\n")
        for x in fam_rows: fh.write(",".join(f"{y:.6g}" for y in x) + "\n")
    first = [x for x in fam_rows if x[1] == fam_rows[0][1]]
    check("L4 scaling: std ~ sqrt(kappa0) lambda_min(E)^(-1/2), kappa0 = 1/(c_perp^T Gamma_n^(0) c_perp)", okL4,
          f"3 families, a = 3.2e-4: lambda*CRB/kappa0 = {', '.join(f'{x[4]:.4f}' for x in first)}; "
          f"lambda_max(CRB)/CRB_v = {', '.join(f'{x[5]:.6f}' for x in first)}; small-a slopes {', '.join(f'{s:.4f}' for s in slopes)}; "
          f"elev std / prediction = {', '.join(f'{x[6]/x[7]:.4f}' for x in first)}")


# ======================================================================= D
from scipy.optimize import brentq
CL, CT, HP = 6320.0, 3130.0, 0.5e-3          # aluminium, plate half-thickness 0.5 mm (1 mm plate)

def _a0F(c, w):
    kk = w / c; pt = np.sqrt(kk ** 2 - (w / CL) ** 2); qt = np.sqrt(kk ** 2 - (w / CT) ** 2)
    return np.tanh(qt * HP) * 4 * kk ** 2 * pt * qt - np.tanh(pt * HP) * (2 * kk ** 2 - (w / CT) ** 2) ** 2

def rayleigh_speed():
    f = lambda c: (2 - c ** 2 / CT ** 2) ** 2 - 4 * np.sqrt(1 - c ** 2 / CL ** 2) * np.sqrt(1 - c ** 2 / CT ** 2)
    return brentq(f, 0.5 * CT, 0.9999 * CT)

def a0_speed(f):
    """Lamb A0 phase speed (Rayleigh-Lamb antisymmetric equation, subsonic branch c < c_R)."""
    w = 2 * np.pi * f; cR = rayleigh_speed()
    cs = np.linspace(1e-3 * CT, cR * 0.999999, 4000); Fv = _a0F(cs, w)
    i = np.where(np.sign(Fv[:-1]) != np.sign(Fv[1:]))[0][0]
    return brentq(_a0F, cs[i], cs[i + 1], args=(w,))

def whit(C):
    w, V = np.linalg.eigh(C); return V @ np.diag(w ** -0.5) @ V.conj().T

class Broadband2D:
    """2-D array, P=2 plane waves with FIXED true directions, per-sensor errors g_i(w)=a_i exp(i phi_i(w)).
    Alternative (Model V): per-bin directions and powers free; phase model in span(E) shared over the band."""
    def __init__(self, rng, fs, vs, M=8, th=(0.3, 1.9), s2=0.5, err="delay"):
        self.fs = np.asarray(fs); self.ws = 2 * np.pi * self.fs; self.F = len(fs); self.M = M
        fc = np.mean(fs); lam = np.mean(vs) / fc
        self.r = rng.uniform(-1, 1, (M, 2)) * lam
        self.U = np.c_[np.cos(th), np.sin(th)]
        self.n = (self.U[0] + self.U[1]) / np.linalg.norm(self.U[0] + self.U[1]); self.h0 = self.U[0] @ self.n
        self.amp = np.exp(rng.normal(0, .2, M)); self.tau = rng.uniform(-2, 2, M) / fc
        self.ph0 = rng.uniform(-np.pi, np.pi, M); self.Ptr = np.array([1.0, 0.7]); self.s2 = s2; self.err = err
        self.wc = 2 * np.pi * fc      # delays are parameterised in units of 1/w_c (O(1) finite-difference steps)
        self.set_speed(vs)
    def phase(self, f, tau, ph0, perbin=None):
        if self.err == "delay": return self.ws[f] * tau
        if self.err == "delay+phase": return self.ws[f] * tau + ph0
        return perbin[f]
    def set_speed(self, vs):
        self.vs = np.asarray(vs, float); self.ks = self.ws / self.vs
        self.perbin_true = [np.random.default_rng(f).uniform(-np.pi, np.pi, self.M) for f in range(self.F)]
        self.Cs = [cov(self.amp * np.exp(1j * self.phase(f, self.tau, self.ph0, self.perbin_true)), self.r,
                       self.ks[f] * self.U, np.diag(self.Ptr), self.s2) for f in range(self.F)]
        self.Ws = [whit(C) for C in self.Cs]
    def nE(self): return {"delay": 1, "delay+phase": 2}[self.err] * self.M
    def res(self, x, ks=None, Cs=None, Ws=None):
        ks = self.ks if ks is None else ks; Cs = self.Cs if Cs is None else Cs; Ws = self.Ws if Ws is None else Ws
        M, F = self.M, self.F; tp = x[:M] / self.wc; ph0 = x[M:2 * M] if self.err == "delay+phase" else 0
        o = self.nE(); la = x[o:o + M]; B = x[o + M:].reshape(F, 4); out = []
        for f in range(F):
            g = np.exp(la + 1j * (self.ws[f] * tp + ph0)); UU = np.c_[np.cos(B[f, :2]), np.sin(B[f, :2])]
            X = Ws[f] @ (cov(g, self.r, ks[f] * UU, np.diag(np.exp(B[f, 2:])), self.s2) - Cs[f]) @ Ws[f]
            out.append(np.r_[X.real.ravel(), X.imag.ravel()])
        return np.concatenate(out)
    def mirror_init(self):
        need = 2 * np.outer(self.ks * self.h0, self.r @ self.n)            # required extra phase 2 k h0 n.r
        Bm = self.ws[:, None] if self.err == "delay" else np.c_[self.ws, np.ones(self.F)]
        cf = np.linalg.lstsq(Bm, need, rcond=None)[0]
        x = (self.tau + cf[0]) * self.wc
        if self.err == "delay+phase": x = np.r_[x, self.ph0 + cf[1]]
        Um = np.array([-self.U[1], -self.U[0]])     # 2-D two-wave mirror: (u1,u2) -> (-u2,-u1), powers carried
        thm = np.arctan2(Um[:, 1], Um[:, 0])
        return np.r_[x, np.log(self.amp), np.tile(np.r_[thm, np.log(self.Ptr)], (self.F, 1)).ravel()]
    def refit(self, x0=None):
        x0 = self.mirror_init() if x0 is None else x0
        o = least_squares(self.res, x0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
        B = o.x[self.nE() + self.M:].reshape(self.F, 4)
        Um = np.array([-self.U[1], -self.U[0]]); thm = np.arctan2(Um[:, 1], Um[:, 0])
        branch = np.max(np.abs(np.angle(np.exp(1j * (B[:, :2] - thm)))))
        thT = np.arctan2(self.U[:, 1], self.U[:, 0])
        dtruth = min(np.max(np.abs(np.angle(np.exp(1j * (B[:, :2] - thT))))), np.max(np.abs(np.angle(np.exp(1j * (B[:, :2] - thT[::-1]))))))
        self.last_dtruth = dtruth
        return 0.5 * o.fun @ o.fun, branch, o.x

def section_D():
    print("\n=== Section D: dispersion theorem (shell supports), interior supports, information law ===")
    rng = np.random.default_rng(303)
    cR = rayleigh_speed(); cp = 2 * CT * np.sqrt(1 - CT ** 2 / CL ** 2)
    lo = a0_speed(1e3) / np.sqrt(2 * np.pi * 1e3 * 2 * HP * cp / np.sqrt(12)); hi = a0_speed(5e6) / cR
    check("D0 Lamb A0 solver: flexural limit (1 kHz) and Rayleigh limit (5 MHz)", abs(lo - 1) < 1e-3 and abs(hi - 1) < 0.01,
          f"c/c_flexural(1 kHz) = {lo:.5f}; c/c_R(5 MHz) = {hi:.4f} (c_R = {cR:.1f} m/s)")
    fc = 100e3; F = 12; fs = np.linspace(0.85 * fc, 1.15 * fc, F); vA = np.array([a0_speed(f) for f in fs]); vc = a0_speed(fc)
    ws = 2 * np.pi * fs
    kl, kh = ws[0] / (vc * (1 - .165)), ws[-1] / (vc * (1 + .165)); a_ = (kh - kl) / (ws[-1] - ws[0]); b_ = kl - a_ * ws[0]
    vaff = ws / (a_ * ws + b_)
    curves = {"non-dispersive": np.full(F, vc), "affine k (33% v-spread)": vaff, "Lamb A0": vA}
    spread = {kk: np.ptp(v) / np.mean(v) for kk, v in curves.items()}
    # D1 Model V survival table
    rows = []; okD1 = True
    for err in ("delay", "delay+phase", "per-bin"):
        for name, vs in curves.items():
            if err == "per-bin":
                bb = Broadband2D(np.random.default_rng(7), fs, vs, err="per-bin")
                Dm = 0.0
                for f in range(F):     # alternative: g' = g exp(-i delta(w).r), delta(w) = -2 k h0 n  (arbitrary per-bin phase)
                    delta = -2 * bb.ks[f] * bb.h0 * bb.n
                    g = bb.amp * np.exp(1j * bb.perbin_true[f]); Um = np.array([-bb.U[1], -bb.U[0]])
                    X = bb.Ws[f] @ (cov(g * np.exp(-1j * bb.r @ delta), bb.r, bb.ks[f] * Um, np.diag(bb.Ptr), bb.s2) - bb.Cs[f]) @ bb.Ws[f]
                    Dm += 0.5 * np.sum(np.abs(X) ** 2)
                br = 0.0
            else:
                bb = Broadband2D(np.random.default_rng(7), fs, vs, err=err)
                Dm, br, _ = bb.refit(); br = br / bb.last_dtruth     # < 1: refit stayed in the mirror branch
            in_span = (name == "non-dispersive") or (err == "delay+phase" and name.startswith("affine")) or err == "per-bin"
            survives = Dm < 1e-18
            okD1 &= (survives == in_span) and br < 1
            rows.append((err, name, spread[name], Dm, survives, in_span))
    with open(os.path.join(OUT, "D1_survival.csv"), "w") as fh:
        fh.write("error_model,dispersion,phase_velocity_spread,min_broadband_misfit_D_W,mirror_survives,k_in_span(E)\n")
        for x in rows: fh.write(f"{x[0]},{x[1]},{x[2]:.4f},{x[3]:.3e},{x[4]},{x[5]}\n")
        fh.write("# D_W = 1/2 sum_w ||C_w^-1/2 (C'_w - C_w) C_w^-1/2||_F^2 minimised over the mirror branch (Model V); per-bin case uses the exact per-bin ramp\n")
    check("D1 shell mirror survives the band iff k(w) in span(E) (Model V, 2-D two-wave mirror, 12 bins, +-15% band)", okD1,
          "; ".join(f"{x[0]}/{x[1]}: D_min={x[3]:.1e}" for x in rows))

    # D2 interior supports (Model V) survive any dispersion: ULA (segment) and planar array in 3-D (disk)
    mx = 0
    xs = rng.uniform(-1, 1, 8) * vc / fc; r1 = np.c_[xs, np.zeros(8)]
    th = np.array([1.0, 2.0, 1.4]); tau = rng.uniform(-2, 2, 8) / fc; P3 = np.diag([1, .7, .5])
    marg = np.min(1 - np.abs(np.cos(th))); dsl = 0.5 * marg / vA.max()     # slowness offset d (s/m)
    for f in range(F):
        k = ws[f] / vA[f]; g = np.exp(1j * ws[f] * tau)
        C1 = cov(g, r1, k * np.c_[np.cos(th), np.sin(th)], P3, .5)
        cth2 = np.cos(th) + vA[f] * dsl; th2 = np.arccos(cth2)               # frequency-dependent apparent directions
        C2 = cov(np.exp(1j * ws[f] * (tau - dsl * xs)), r1, k * np.c_[np.cos(th2), np.sin(th2)], P3, .5)
        mx = max(mx, np.max(np.abs(C1 - C2)))
    r3 = np.c_[rng.uniform(-1, 1, (10, 2)) * vc / fc, np.zeros(10)]; U3 = rand_unit(rng, 4, 3)
    U3[:, 2] = np.sign(U3[:, 2]) * np.maximum(np.abs(U3[:, 2]), 0.3); U3 /= np.linalg.norm(U3, axis=1, keepdims=True)
    marg3 = np.min(1 - np.linalg.norm(U3[:, :2], axis=1)); dvec = 0.5 * marg3 / vA.max() * np.array([0.6, 0.8])
    tau3 = rng.uniform(-2, 2, 10) / fc; R4 = np.diag([1, .8, .6, .5]); mx3 = 0
    for f in range(F):
        k = ws[f] / vA[f]
        up = U3[:, :2] + vA[f] * dvec; U3b = np.c_[up, np.sign(U3[:, 2]) * np.sqrt(1 - np.sum(up ** 2, 1))]
        C1 = cov(np.exp(1j * ws[f] * tau3), r3, k * U3, R4, .5)
        C2 = cov(np.exp(1j * ws[f] * (tau3 - r3[:, :2] @ dvec)), r3, k * U3b, R4, .5)
        mx3 = max(mx3, np.max(np.abs(C1 - C2)))
    check("D2 interior supports NOT broken (Model V): pure-delay family delta(w) = w d survives Lamb-A0 dispersion",
          mx < 1e-12 and mx3 < 1e-12, f"ULA (segment), 3 waves: max|dC| = {mx:.1e}; planar array in 3-D (disk), 4 waves: max|dC| = {mx3:.1e}")

    # D2b Model F (directions shared over the band): the same interior family is broken by dispersion
    def modelF_profile(vs, b):
        ks = ws / vs; th0 = th; Cs = [cov(np.exp(1j * ws[f] * tau), r1, ks[f] * np.c_[np.cos(th0), np.sin(th0)], P3, .5) for f in range(F)]
        Wsx = [whit(C) for C in Cs]; cth2 = np.cos(th0) + b; th2 = np.arccos(cth2)
        def res(x):
            tp = x[:8] / (2 * np.pi * fc); la = x[8:16]; lp = x[16:].reshape(F, 3); out = []
            for f in range(F):
                X = Wsx[f] @ (cov(np.exp(la + 1j * ws[f] * tp), r1, ks[f] * np.c_[np.cos(th2), np.sin(th2)], np.diag(np.exp(lp[f])), .5) - Cs[f]) @ Wsx[f]
                out.append(np.r_[X.real.ravel(), X.imag.ravel()])
            return np.concatenate(out)
        need = -np.outer(ks * b, xs); cf = np.linalg.lstsq(ws[:, None], need, rcond=None)[0][0]
        x0 = np.r_[(tau + cf) * 2 * np.pi * fc, np.zeros(8), np.tile(np.log([1, .7, .5]), F)]
        o = least_squares(res, x0, xtol=1e-14, ftol=1e-14, gtol=1e-14); return 0.5 * o.fun @ o.fun
    bvals = np.array([0.05, 0.1, 0.2]) * marg
    pnd = [modelF_profile(np.full(F, vc), b) for b in bvals]; pA = [modelF_profile(vA, b) for b in bvals]
    slope = np.polyfit(np.log(bvals), np.log(pA), 1)[0]
    check("D2b Model F (shared directions): interior ramp family survives iff k in span(E); broken by A0 with misfit ~ b^2",
          max(pnd) < 1e-18 and min(pA) > 1e-8 and abs(slope - 2) < 0.1,
          f"profile misfit at b = {', '.join(f'{b:.3f}' for b in bvals)}: non-dispersive {', '.join(f'{p:.1e}' for p in pnd)}; "
          f"A0 {', '.join(f'{p:.2e}' for p in pA)} (log-log slope {slope:.3f})")

    # D3 information law: D_min(Delta) = Delta^2 B + o(Delta^2) on the scaled A0 family v = v0 exp(Delta s(w))
    bb = Broadband2D(np.random.default_rng(7), fs, np.full(F, vc), err="delay")
    s = np.log(vA / vc)
    def at(D):
        bb.set_speed(vc * np.exp(D * s)); return bb
    at(0.0); xm = bb.mirror_init(); h = 1e-6
    J = np.array([(bb.res(xm + h * e) - bb.res(xm - h * e)) / (2 * h) for e in np.eye(len(xm))]).T
    def r_at(D):
        at(D); return bb.res(xm)
    hd = 1e-5; dr = (r_at(hd) - r_at(-hd)) / (2 * hd); at(0.0)
    Uj, sj, _ = np.linalg.svd(J, full_matrices=False); Ur = Uj[:, sj > 1e-9 * sj[0]]
    Bex = 0.5 * np.sum((dr - Ur @ (Ur.T @ dr)) ** 2)
    # decoupled closed form: per-bin projected ramp information w_f
    tp = xm[:bb.M] / bb.wc; la = xm[bb.M:2 * bb.M]; Bq = xm[2 * bb.M:].reshape(F, 4); wf = []
    for f in range(F):
        def Cp(eps=0.0, bvec=None):
            bv = Bq[f] if bvec is None else bvec
            g = np.exp(la + 1j * (ws[f] * tp + eps * (bb.r @ bb.n))); UU = np.c_[np.cos(bv[:2]), np.sin(bv[:2])]
            X = bb.Ws[f] @ cov(g, bb.r, bb.ks[f] * UU, np.diag(np.exp(bv[2:])), bb.s2) @ bb.Ws[f]
            return np.r_[X.real.ravel(), X.imag.ravel()]
        R = (Cp(h) - Cp(-h)) / (2 * h); N = np.array([(Cp(bvec=Bq[f] + h * e) - Cp(bvec=Bq[f] - h * e)) / (2 * h) for e in np.eye(4)]).T
        wf.append(np.sum(proj_out(R[:, None], N) ** 2))
    wf = np.array(wf); k0 = ws / vc; aw = wf * k0 ** 2; beta = np.sum(aw * s) / np.sum(aw)
    Bband = 0.5 * (2 * bb.h0) ** 2 * np.sum(aw * (s - beta) ** 2)
    Ds = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]; law = []
    for D in Ds:
        at(D); Dm, br, _ = bb.refit(); law.append((D, np.sqrt(np.mean((np.exp(D * s) - np.mean(np.exp(D * s))) ** 2)) / np.mean(np.exp(D * s)),
                                                  Dm, Dm / (D ** 2 * Bex), br))
    sl = np.polyfit(np.log(Ds[:3]), np.log([x[2] for x in law[:3]]), 1)[0]
    check("D3 information law D_min = (Delta)^2 B + o(Delta^2), B = 1/2 ||P_perp d_Delta r||^2 (scaled Lamb-A0 family)",
          abs(law[0][3] - 1) < 0.01 and abs(sl - 2) < 0.01 and Bex <= Bband * (1 + 1e-9),
          f"ratios D_min/(Delta^2 B) = {', '.join(f'{x[3]:.4f}' for x in law)} at Delta = {Ds}; small-Delta slope {sl:.4f}; "
          f"B = {Bex:.4f} <= closed-form band bound B_band = {Bband:.4f} (ratio {Bex/Bband:.3f})")
    # D3b real A0 curve on several bands: quadratic prediction vs exact refit
    tabb = []
    for fcen in (50e3, 100e3, 200e3):
        for fb in (0.05, 0.15, 0.30):
            fsb = np.linspace(fcen * (1 - fb), fcen * (1 + fb), F); vAb = np.array([a0_speed(f) for f in fsb]); v0 = a0_speed(fcen)
            bq = Broadband2D(np.random.default_rng(7), fsb, np.full(F, v0), err="delay"); sb = np.log(vAb / v0)
            xm = bq.mirror_init()
            J = np.array([(bq.res(xm + h * e) - bq.res(xm - h * e)) / (2 * h) for e in np.eye(len(xm))]).T
            def rr(D):
                bq.set_speed(v0 * np.exp(D * sb)); return bq.res(xm)
            drb = (rr(hd) - rr(-hd)) / (2 * hd)
            Uj, sj, _ = np.linalg.svd(J, full_matrices=False); Ur = Uj[:, sj > 1e-9 * sj[0]]
            Bb = 0.5 * np.sum((drb - Ur @ (Ur.T @ drb)) ** 2)
            bq.set_speed(vAb); Dm, br, _ = bq.refit()
            nu = vAb / np.mean(vAb) - 1
            tabb.append((fcen, fb, np.ptp(vAb) / np.mean(vAb), np.sqrt(np.mean(nu ** 2)), Bb, Dm, Dm / Bb, br))
    with open(os.path.join(OUT, "D3_information_law.csv"), "w") as fh:
        fh.write("scaled_family_Delta,rms_dv_over_v,D_min_refit,D_min/(Delta^2 B),max_branch_offset_rad\n")
        for x in law: fh.write(",".join(f"{y:.6g}" for y in x) + "\n")
        fh.write(f"# B (Gauss-Newton exact constant) = {Bex:.6g}; decoupled band-factor bound B_band = {Bband:.6g}\n")
        fh.write("\nreal_A0_fc_Hz,fractional_halfband,v_spread_ptp,rms_dv_over_v,B_quadratic_prediction,D_min_refit,ratio,branch_offset_rad\n")
        for x in tabb: fh.write(",".join(f"{y:.6g}" for y in x) + "\n")
    good = [x for x in tabb if x[3] < 0.02]
    check("D3b real A0 curve: quadratic law accurate when rms(dv/v) < 2% (all bands reported in D3_information_law.csv)",
          all(abs(x[6] - 1) < 0.1 for x in good) and len(good) > 0,
          "; ".join(f"fc={x[0]/1e3:.0f}kHz,+-{x[1]*100:.0f}%: rms dv/v={x[3]:.3f}, D/B={x[6]:.3f}" for x in tabb))

# ======================================================================= main
SECTIONS = {"A": "section_A", "L": "section_L", "D": "section_D"}
if __name__ == "__main__":
    t0 = time.time()
    sel = sys.argv[1:] or list(SECTIONS)
    for s in sel:
        globals()[SECTIONS[s]]()
    npass = sum(r[1] for r in RESULTS)
    print(f"\nSUMMARY: {npass}/{len(RESULTS)} claims PASS; runtime {time.time()-t0:.1f} s")
    for r in RESULTS:
        if not r[1]: print("  FAILED:", r[0])
