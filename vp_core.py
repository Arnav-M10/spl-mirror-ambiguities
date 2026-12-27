"""Core model utilities for verify_proofs.py (blind gain/phase calibration, plane waves)."""
import numpy as np

def steer(r, Q):
    """a(q)_i = exp(i r_i.q); r: M x d, Q: P x d -> M x P"""
    return np.exp(1j * r @ Q.T)

def cov(g, r, Q, R, s2=0.0):
    A = steer(r, Q)
    GA = g[:, None] * A
    return GA @ R @ GA.conj().T + s2 * np.eye(len(g))

def rand_unit(rng, n, d):
    x = rng.standard_normal((n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def tangent_basis(u):
    """orthonormal basis (d-1 x d) of the tangent space of the unit sphere at u"""
    d = len(u)
    M = np.eye(d) - np.outer(u, u)
    U, S, Vt = np.linalg.svd(M)
    return U[:, :d - 1].T

def ramp_set(Q):
    """Exact ramp set D(Q) = {delta in V^perp : |delta + c| = |c|} (k known).
    Returns (Vperp basis (rows), c). V = span{q_p - q_1}."""
    Q = np.atleast_2d(Q); d = Q.shape[1]
    Dif = Q[1:] - Q[0] if len(Q) > 1 else np.zeros((0, d))
    if len(Dif):
        U, S, Vt = np.linalg.svd(Dif)
        rnk = int((S > 1e-10 * max(1.0, S.max())).sum())
    else:
        Vt = np.eye(d); rnk = 0
    Vperp = Vt[rnk:]
    c = Vperp.T @ (Vperp @ Q[0])
    return Vperp, c

def householder_mirror(Q):
    """For arrivals in an affine hyperplane n.q = h (h != 0): returns (n, h, Q_reflected, delta)."""
    Vperp, c = ramp_set(Q)
    h = np.linalg.norm(c)
    n = c / h
    Qr = Q - 2 * np.outer(Q @ n, n)
    return n, h, Qr, -2 * c

# ---------------------------------------------------------------- derivatives
def model_derivs(r, U, k, g, Pw, s2, blocks=("alpha", "phi", "ang", "pow", "s2"), tb=None):
    """Analytic derivatives of C = G A diag(Pw) A^H G^H + s2 I (uncorrelated sources),
    q_p = k u_p. Returns (list of dC, list of labels). Angles: dq_p = k * t dw (t in tangent basis).
    Extra blocks: 'rad' (dq_p = u_p drho, wavevector units), 'k' (common radius)."""
    M = len(g); P = len(U)
    A = steer(r, k * U)
    G = g[:, None]
    GA = G * A
    S = (GA * Pw) @ GA.conj().T
    out, lab = [], []
    if tb is None:
        tb = [tangent_basis(u) for u in U]
    for b in blocks:
        if b == "alpha":
            for i in range(M):
                E = np.zeros((M, M)); E[i, i] = 1
                out.append(E @ S + S @ E); lab.append(("alpha", i))
        elif b == "phi":
            for i in range(M):
                E = np.zeros((M, M)); E[i, i] = 1
                out.append(1j * (E @ S - S @ E)); lab.append(("phi", i))
        elif b == "ang":
            for p in range(P):
                for m, t in enumerate(tb[p]):
                    da = 1j * (r @ (k * t)) * GA[:, p]
                    X = Pw[p] * (np.outer(da, GA[:, p].conj()) + np.outer(GA[:, p], da.conj()))
                    out.append(X); lab.append(("ang", p, m))
        elif b == "rad":
            for p in range(P):
                da = 1j * (r @ U[p]) * GA[:, p]
                out.append(Pw[p] * (np.outer(da, GA[:, p].conj()) + np.outer(GA[:, p], da.conj())))
                lab.append(("rad", p))
        elif b == "pow":
            for p in range(P):
                out.append(Pw[p] * np.outer(GA[:, p], GA[:, p].conj())); lab.append(("pow", p))
        elif b == "s2":
            out.append(np.eye(M, dtype=complex)); lab.append(("s2",))
        elif b == "k":
            X = 0
            for p in range(P):
                da = 1j * (r @ U[p]) * GA[:, p]
                X = X + Pw[p] * (np.outer(da, GA[:, p].conj()) + np.outer(GA[:, p], da.conj()))
            out.append(X); lab.append(("k",))
    return out, lab

def fisher(C, dCs, T=1.0):
    Ci = np.linalg.inv(C)
    Z = [Ci @ X for X in dCs]
    n = len(dCs)
    J = np.empty((n, n))
    for a in range(n):
        for b in range(a, n):
            J[a, b] = J[b, a] = T * np.real(np.sum(Z[a] * Z[b].T))
    return J

def jac_offdiag(dCs):
    M = dCs[0].shape[0]
    iu = np.triu_indices(M, 1)
    cols = [np.r_[X[iu].real, X[iu].imag] for X in dCs]
    return np.array(cols).T

def jac_full(dCs):
    M = dCs[0].shape[0]
    iu = np.triu_indices(M, 1)
    cols = [np.r_[X[iu].real, X[iu].imag, np.real(np.diag(X))] for X in dCs]
    return np.array(cols).T

def numrank(A, rtol=1e-9):
    s = np.linalg.svd(A, compute_uv=False)
    return int((s > rtol * s[0]).sum()), s
