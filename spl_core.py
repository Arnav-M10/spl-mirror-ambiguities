"""spl_core.py -- covariance model, analytic derivatives, blind estimator, Fisher/CRB.

Model (per frequency f = 0..F-1):
    C_f = G_f A_f diag(P_f) A_f^H G_f^H + s2_f I,   A_f[i,p] = exp(1j * k_f * r_i . u_p)
    g_i(f) = g0_i(f) * exp(alpha_i + 1j * sum_b c_{ib} E_b(f))
Gauge: sensor 0 has alpha_0 = 0 and c_{0b} = 0 (common gain scale is absorbed by
powers; common phase per frequency is invisible in C).
Phase basis E (n_basis x F):
    narrowband free phase : E = [[1]]            (F = 1)
    pure delay (clock)    : E = [omega_f]
    delay + const. phase  : E = [1, omega_f]
Directions: 3D -> (az, el) per source; 2D -> az per source. Directions are frequency
independent.  Parameter vector layout:
    [alpha_1..alpha_{M-1}, c_{1..M-1, b} (b-major), angles, logP (P*F, f-major), logs2 (F)]
If blind=False, gains are fixed at g0 (calibrated) and alpha/c are absent.
"""
import numpy as np
from itertools import permutations
from scipy.optimize import least_squares

# ---------------------------------------------------------------- directions
def u3(az, el):
    az, el = np.asarray(az), np.asarray(el)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)

def du3(az, el):
    d_az = np.stack([-np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), 0 * az], -1)
    d_el = np.stack([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)], -1)
    return d_az, d_el

def u2(az):
    az = np.asarray(az)
    return np.stack([np.cos(az), np.sin(az)], -1)

def du2(az):
    return np.stack([-np.sin(az), np.cos(az)], -1)

def angles_from_u(U):
    U = np.atleast_2d(U)
    if U.shape[1] == 3:
        return np.arctan2(U[:, 1], U[:, 0]), np.arcsin(np.clip(U[:, 2], -1, 1))
    return np.arctan2(U[:, 1], U[:, 0])

def rand_sphere(rng, n, d):
    v = rng.standard_normal((n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)

# ---------------------------------------------------------------- model
class Model:
    def __init__(self, r, k, P, E=None, g0=None, blind=True):
        self.r = np.asarray(r, float)              # (M, d)
        self.M, self.d = self.r.shape
        self.k = np.atleast_1d(np.asarray(k, float))  # (F,)
        self.F = len(self.k)
        self.P = P
        self.E = np.ones((1, self.F)) if E is None else np.atleast_2d(np.asarray(E, float))
        self.nb = self.E.shape[0]
        self.g0 = np.ones((self.M, self.F), complex) if g0 is None else np.asarray(g0, complex).reshape(self.M, self.F)
        self.blind = blind
        self.na = 2 if self.d == 3 else 1
        M, F, nb = self.M, self.F, self.nb
        self.ng = (M - 1) * (1 + nb) if blind else 0
        self.i_ang = self.ng
        self.i_pow = self.ng + self.na * P
        self.i_noise = self.i_pow + P * F
        self.npar = self.i_noise + F

    # -- pack/unpack
    def pack(self, alpha, c, ang, logP, logs2):
        parts = []
        if self.blind:
            parts += [np.asarray(alpha)[1:], np.asarray(c)[1:, :].T.ravel()]
        parts += [np.asarray(ang).ravel(), np.asarray(logP).reshape(self.F, self.P).ravel(),
                  np.asarray(logs2).ravel()]
        return np.concatenate(parts)

    def unpack(self, x):
        M, P, F, nb = self.M, self.P, self.F, self.nb
        alpha = np.zeros(M); c = np.zeros((M, nb))
        if self.blind:
            alpha[1:] = x[:M - 1]
            c[1:, :] = x[M - 1:self.ng].reshape(nb, M - 1).T
        ang = x[self.i_ang:self.i_pow].reshape(P, self.na) if self.na == 2 else x[self.i_ang:self.i_pow].reshape(P, 1)
        logP = x[self.i_pow:self.i_noise].reshape(F, P)
        logs2 = x[self.i_noise:]
        return alpha, c, ang, logP, logs2

    def dirs(self, x):
        _, _, ang, _, _ = self.unpack(x)
        return u3(ang[:, 0], ang[:, 1]) if self.d == 3 else u2(ang[:, 0])

    def gains(self, x):
        alpha, c, _, _, _ = self.unpack(x)
        ph = c @ self.E                                   # (M, F)
        return self.g0 * np.exp(alpha[:, None] + 1j * ph)

    # -- covariance and derivatives
    def cov(self, x, deriv=False):
        M, P, F = self.M, self.P, self.F
        alpha, c, ang, logP, logs2 = self.unpack(x)
        g = self.gains(x)
        if self.d == 3:
            U = u3(ang[:, 0], ang[:, 1]); dU = du3(ang[:, 0], ang[:, 1])   # tuple of (P,3)
        else:
            U = u2(ang[:, 0]); dU = (du2(ang[:, 0]),)
        Pw = np.exp(logP); s2 = np.exp(logs2)
        C = np.empty((F, M, M), complex)
        dC = np.zeros((F, self.npar, M, M), complex) if deriv else None
        rU = self.r @ U.T                                  # (M, P)
        rdU = [self.r @ du.T for du in dU]                 # each (M,P)
        for f in range(F):
            A = np.exp(1j * self.k[f] * rU)                # (M,P)
            B = g[:, f, None] * A                          # (M,P)
            S = (B * Pw[f]) @ B.conj().T
            C[f] = S + s2[f] * np.eye(M)
            if not deriv:
                continue
            if self.blind:
                for i in range(1, M):
                    # alpha_i: z = 1
                    D = np.zeros((M, M), complex)
                    D[i, :] += S[i, :]; D[:, i] += S[:, i]
                    dC[f, i - 1] = D
                    for b in range(self.nb):
                        z = 1j * self.E[b, f]
                        D = np.zeros((M, M), complex)
                        D[i, :] += z * S[i, :]; D[:, i] += np.conj(z) * S[:, i]
                        dC[f, (M - 1) + b * (M - 1) + (i - 1)] = D
            for p in range(P):
                b = B[:, p]
                for a in range(self.na):
                    db = 1j * self.k[f] * rdU[a][:, p] * b
                    o = np.outer(db, b.conj())
                    dC[f, self.i_ang + p * self.na + a] = Pw[f, p] * (o + o.conj().T)
                dC[f, self.i_pow + f * P + p] = Pw[f, p] * np.outer(b, b.conj())
            dC[f, self.i_noise + f] = s2[f] * np.eye(M)
        return (C, dC) if deriv else C

# ---------------------------------------------------------------- whitening / residual
def whiteners(R):
    """inverse Cholesky factors of each R_f (F,M,M) -> Linv (F,M,M)"""
    return np.array([np.linalg.inv(np.linalg.cholesky(Rf)) for Rf in R])

def _stack(Wc):
    return np.concatenate([Wc.real.ravel(), Wc.imag.ravel()])

def residual(x, model, R, Linv):
    C = model.cov(x)
    W = np.einsum('fij,fjk,flk->fil', Linv, R - C, Linv.conj())
    return np.concatenate([_stack(W[f]) for f in range(model.F)])

def jacobian(x, model, R, Linv):
    C, dC = model.cov(x, deriv=True)
    Wd = np.einsum('fij,fnjk,flk->fnil', Linv, dC, Linv.conj())   # (F,npar,M,M)
    F, n, M, _ = Wd.shape
    Jr = np.concatenate([np.concatenate([Wd[f].real.reshape(n, -1), Wd[f].imag.reshape(n, -1)], 1)
                         for f in range(F)], 1)
    return -Jr.T

def fit(model, x0, R, Linv=None, max_nfev=3000):
    """Weighted covariance fitting, cost = 0.5 * sum_f ||Lf^-1 (R_f - C_f) Lf^-H||_F^2
    (weights from the sample covariance; asymptotically equivalent to Gaussian ML)."""
    if Linv is None:
        Linv = whiteners(R)
    res = least_squares(residual, x0, jac=jacobian, args=(model, R, Linv), method='lm',
                        xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=max_nfev)
    return res.x, res.cost, res

def gauss_nll(model, x, R):
    """per-snapshot Gaussian negative log-likelihood, summed over frequencies (no constants)"""
    C = model.cov(x)
    out = 0.0
    for f in range(model.F):
        s, ld = np.linalg.slogdet(C[f])
        out += ld + np.real(np.trace(np.linalg.solve(C[f], R[f])))
    return out

def kl_gauss(C0, C1):
    """sum_f KL( CN(0,C0_f) || CN(0,C1_f) ), complex circular, per snapshot"""
    out = 0.0
    for a, b in zip(C0, C1):
        X = np.linalg.solve(b, a)
        out += np.real(np.trace(X)) - a.shape[0] - np.linalg.slogdet(X)[1]
    return out

# ---------------------------------------------------------------- Fisher / CRB
def fisher(model, x, N=1):
    """Gaussian FIM: J_ij = N sum_f tr(C^-1 dC_i C^-1 dC_j)"""
    C = model.cov(x)
    Linv = whiteners(C)
    Jr = jacobian(x, model, C, Linv)          # (nres, npar)
    return N * (Jr.T @ Jr)

REL_SING_TOL = 1e-10      # documented threshold: eigenvalue/max_eig below this => null direction
NULL_COMP_TOL = 1e-6      # null vector component on a parameter above this => CRB infinite

def crb(J, idx=None):
    """CRB diagonal with explicit infinite semantics (no pseudo-inverse of singular J).
    Column-equilibrate J, eigendecompose; eigenvalues below REL_SING_TOL*max are nulls.
    A parameter whose (equilibrated) unit vector has a component > NULL_COMP_TOL in the
    null space gets CRB = inf; otherwise its CRB is computed on the range space (exact,
    since the parameter is then identifiable to first order)."""
    n = J.shape[0]
    s = np.sqrt(np.clip(np.diag(J), 1e-300, None))
    Js = J / s[:, None] / s[None, :]
    w, V = np.linalg.eigh(Js)
    null = w < REL_SING_TOL * w.max()
    out = np.empty(n)
    Vr, wr = V[:, ~null], w[~null]
    inv_diag = (Vr ** 2 / wr).sum(1)
    nullcomp = np.sqrt((V[:, null] ** 2).sum(1)) if null.any() else np.zeros(n)
    out = np.where(nullcomp > NULL_COMP_TOL, np.inf, inv_diag / s ** 2)
    info = dict(n_null=int(null.sum()), min_rel_eig=float(w.min() / w.max()))
    return (out if idx is None else out[idx]), info

# ---------------------------------------------------------------- geometry helpers
def plane_normal(U):
    """unit normal n of the affine plane through the points (rows of U); returns (n, h)"""
    c = U.mean(0)
    _, sv, Vt = np.linalg.svd(U - c)
    n = Vt[-1]
    h = float(n @ c)
    if h < 0:
        n, h = -n, -h
    return n, h, sv

def reflect(U, n):
    return U - 2 * np.outer(U @ n, n)

def ang_deg(u, v):
    return np.degrees(np.arccos(np.clip(np.sum(u * v, -1), -1, 1)))

def match_err(Ue, Ur):
    """min over permutations of the max angular error (deg); returns (err, perm)"""
    P = len(Ur); best = (np.inf, None)
    for perm in permutations(range(P)):
        e = ang_deg(Ue[list(perm)], Ur).max()
        if e < best[0]:
            best = (e, perm)
    return best

def sample_cov(rng, C, N):
    F, M, _ = C.shape
    R = np.empty_like(C)
    for f in range(F):
        L = np.linalg.cholesky(C[f])
        Z = (rng.standard_normal((M, N)) + 1j * rng.standard_normal((M, N))) / np.sqrt(2)
        X = L @ Z
        R[f] = X @ X.conj().T / N
    return R

# ---------------------------------------------------------------- alternating blind estimator
def shell_grid(d, n):
    """quasi-uniform direction grid on the unit circle (d=2) or sphere (d=3, Fibonacci)"""
    if d == 2:
        t = np.linspace(-np.pi, np.pi, n, endpoint=False)
        return u2(t)
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    ph = np.pi * (1 + 5 ** 0.5) * i
    s = np.sqrt(1 - z ** 2)
    return np.stack([s * np.cos(ph), s * np.sin(ph), z], 1)

def greedy_peaks(spec, G, P, excl_deg):
    idx = []; s = spec.copy()
    cosx = np.cos(np.radians(excl_deg))
    for _ in range(P):
        j = int(np.argmax(s)); idx.append(j)
        s[G @ G[j] > cosx] = -np.inf
    return np.array(idx)

def alt_calibrate(r, k, P, R, g_init, grid, n_iter=40, excl_deg=10.0):
    """Alternating blind calibration (single frequency).
    DOA step : MUSIC pseudo-spectrum 1/||En^H diag(g) a(u)||^2 on the shell grid, greedy peaks.
    Gain step: g = argmin_g sum_p ||En^H diag(a_p) g||^2  s.t. g_0 = 1  (closed form, Q^-1 e_0).
    Returns gains g (g_0=1), directions U (P,d), iterations used."""
    M = r.shape[0]
    w, V = np.linalg.eigh(R)
    En = V[:, :M - P]
    Agrid = np.exp(1j * k * (r @ grid.T))          # (M, ngrid)
    g = g_init / g_init[0]
    prev = None
    for it in range(n_iter):
        spec = 1.0 / np.sum(np.abs(En.conj().T @ (g[:, None] * Agrid)) ** 2, 0)
        idx = greedy_peaks(spec, grid, P, excl_deg)
        if prev is not None and set(idx) == set(prev):
            break
        prev = idx
        Q = np.zeros((M, M), complex)
        for j in idx:
            Da = Agrid[:, j]
            Q += (Da.conj()[:, None] * (En @ En.conj().T)) * Da[None, :]
        e0 = np.zeros(M); e0[0] = 1
        g = np.linalg.solve(Q + 1e-12 * np.trace(Q).real / M * np.eye(M), e0)
        g = g / g[0]
    return g, grid[idx], it + 1

def ls_powers(r, k, g, U, R):
    M = r.shape[0]
    w = np.linalg.eigvalsh(R)
    s2 = w[:M - U.shape[0]].mean()
    B = g[:, None] * np.exp(1j * k * (r @ U.T))
    H = np.abs(B.conj().T @ B) ** 2
    b = np.real(np.einsum('ip,ij,jp->p', B.conj(), R - s2 * np.eye(M), B))
    pw = np.linalg.lstsq(H, b, rcond=None)[0]
    return np.clip(pw, 1e-3 * max(pw.max(), 1e-6), None), s2
