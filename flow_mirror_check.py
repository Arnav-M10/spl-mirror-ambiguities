"""Exact mirror in uniform flow (Sec. III). Shell |q| = k - m.q is the quadric (q-q0)^T M (q-q0) = rho^2,
M = I - m m^T, q0 = -k M^{-1} m. The mirror is the reflection about the plane through the arrivals in the M-geometry.
Checks: mirror on the shell, common shift delta, covariance (array response) identity; horizontal arrivals with/without vertical flow."""
import numpy as np
rng=np.random.default_rng(1)
def test(m,k=1.0,P=3,M_=10,trials=200,horiz=False):
    A_=np.eye(3)-np.outer(m,m); q0=-k*np.linalg.solve(A_,m); L=np.linalg.cholesky(A_); worst=0; nz=0
    for _ in range(trials):
        if horiz: az=rng.uniform(0,2*np.pi,P); U=np.stack([np.cos(az),np.sin(az),np.zeros(P)],-1)
        else: U=rng.normal(size=(P,3)); U/=np.linalg.norm(U,axis=1,keepdims=True)
        Q=(k/(1+U@m))[:,None]*U                       # points of the flow shell along directions U
        Y=(Q-q0)@L; ny=np.cross(Y[1]-Y[0],Y[2]-Y[0]); ny/=np.linalg.norm(ny); hy=ny@Y[0]
        Qp=(Y-2*hy*ny)@np.linalg.inv(L)+q0; dl=Qp[0]-Q[0]
        R=rng.normal(size=(M_,3)); A0=np.exp(1j*R@Q.T); A1=np.exp(-1j*R@dl)[:,None]*np.exp(1j*R@Qp.T)
        worst=max(worst,np.abs(np.linalg.norm(Qp,axis=1)-(k-Qp@m)).max(),np.abs(Qp-Q-dl).max(),np.abs(A0-A1).max())
        nz+=np.linalg.norm(dl)>1e-6
    return worst,nz,trials
for lab,m,hz in [('general flow, random triples',np.array([.2,.1,.15]),False),('horizontal arrivals, vertical flow m=(0,0,0.2)',np.array([0,0,.2]),True),
                 ('horizontal arrivals, horizontal flow m=(0.2,0.1,0)',np.array([.2,.1,0]),True),('horizontal arrivals, no flow',np.zeros(3),True)]:
    w,nz,T=test(m,horiz=hz); print(f'{lab}: nonzero mirrors {nz}/{T}, max residual {w:.2e}')
