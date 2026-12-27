"""Checks for proposal: mirror ambiguity on general strictly convex 2-D shells,
ellipsoids/flow in 3-D, and snapshot-level (known-waveform) exactness."""
import numpy as np
from scipy.optimize import brentq, least_squares
rng=np.random.default_rng(20261201)
# ---- 2-D shells as polar curves r(theta) (star-shaped about origin) + implicit f
def make_polar(rfun):
    def f(q):
        th=np.arctan2(q[...,1],q[...,0]); return np.hypot(q[...,0],q[...,1])-rfun(th)
    def gam(t): return np.stack([rfun(t)*np.cos(t), rfun(t)*np.sin(t)],-1)
    return f,gam
m=np.array([0.3,0.1])  # Mach vector, uniform flow: |q| = 1 - m.q  -> r = 1/(1+m.u)
shells={
 'circle':        lambda t: np.ones_like(t),
 'ellipse_rot':   lambda t: 1/np.sqrt((np.cos(t-0.4)/1.0)**2+(np.sin(t-0.4)/0.6)**2),
 'superellipse4': lambda t: (np.abs(np.cos(t))**4+np.abs(np.sin(t))**4)**(-0.25),
 'cubic_aniso':   lambda t: 1+0.05*np.cos(4*t),
 'non_symm_3fold':lambda t: 1+0.06*np.cos(3*t),
 'uniform_flow':  lambda t: 1/(1+m[0]*np.cos(t)+m[1]*np.sin(t)),
}
tt=np.linspace(0,2*np.pi,200001)
def roots_translate(f,gam,q1,q2):
    """all t with gam(t) + (q2-q1) on shell  <=> delta = gam(t)-q1 maps q1,q2 onto shell"""
    d=q2-q1; vals=f(gam(tt)+d); s=np.sign(vals); idx=np.where(s[:-1]*s[1:]<0)[0]
    out=[]
    for i in idx:
        r=brentq(lambda t: f(gam(np.array(t))+d), tt[i], tt[i+1], xtol=1e-14); out.append(r)
    return np.array(out)
def cov(R,Q,g,Pw):
    A=np.exp(1j*R@Q.T); G=np.diag(g); return G@A@np.diag(Pw)@A.conj().T@G.conj().T
res={}
for name,rf in shells.items():
    # check convexity: curvature sign of polar curve
    r=rf(tt); rp=np.gradient(r,tt); rpp=np.gradient(rp,tt); curv=r**2+2*rp**2-r*rpp
    f,gam=make_polar(rf)
    nroots=[]; mism=[]; p3min=[]
    for trial in range(300):
        t1,t2,t3=rng.uniform(0,2*np.pi,3)
        q1,q2,q3=gam(np.array(t1)),gam(np.array(t2)),gam(np.array(t3))
        rts=roots_translate(f,gam,q1,q2)
        nz=[t for t in rts if np.linalg.norm(gam(np.array(t))-q1)>1e-6]
        nroots.append(len(nz))
        for t in nz:
            dl=gam(np.array(t))-q1
            k=2*np.pi  # lambda=1 scaling: shell radius ~ k
            R=rng.uniform(-1,1,(8,2)); g=np.exp(rng.normal(0,.3,8)+1j*rng.uniform(-np.pi,np.pi,8)); Pw=rng.uniform(.5,1.5,2)
            Q=k*np.stack([q1,q2]); Qp=k*np.stack([q1+dl,q2+dl]); gp=g*np.exp(-1j*R@(k*dl))
            C=cov(R,Q,g,Pw); Cp=cov(R,Qp,gp,Pw); mism.append(np.abs(C-Cp).max()/np.abs(C).max())
            p3min.append(abs(f(q3+dl)))
    nroots=np.array(nroots)
    res[name]=dict(min_curv=curv.min(),counts={int(c):int((nroots==c).sum()) for c in np.unique(nroots)},
                   max_mismatch=max(mism) if mism else None, min_third_point_residual=min(p3min) if p3min else None)
    print(name,res[name])
# ---- P=3 in 2-D: any nonzero delta with 3 points on a strictly convex shell? (pseudo-circle property)
print("P=3 2-D: min over pair-mirror of |f(q3+delta)| reported above (should be >0 for all)")
# ---- 3-D: ellipsoid (affine image) and uniform flow ellipsoid |q| = 1 - m.q
def mirror_quadric(Q,Mmat,c0):
    """ramp set for quadric (q-c0)^T M (q-c0)=1, P=d points: delta = -2 h n_M ..."""
    X=Q-c0; # solve in M-geometry: whiten
    L=np.linalg.cholesky(Mmat); Y=X@L          # y^T y = 1
    # plane through Y: normal n, offset h
    Vd=(Y[1:]-Y[0]); n=np.linalg.svd(Vd)[2][-1]; h=n@Y[0]
    if h<0: n,h=-n,-h
    dy=-2*h*n; dl=np.linalg.solve(L.T,dy)   # delta in q coords: y = L^T x? check below
    return dl,h
m3=np.array([0.25,-0.1,0.15])
# flow quadric: |q| = 1 - m.q  ->  q^T(I - m m^T)q + 2(m.q) - 1 = 0 -> center c0 = -(I-mm^T)^{-1} m
A=np.eye(3)-np.outer(m3,m3); c0=-np.linalg.solve(A,m3); s=1+c0@A@c0; Mf=A/s
def fflow(q): return np.linalg.norm(q,axis=-1)-(1-q@m3)
Ae=np.diag([1,1/0.7**2,1/0.5**2]); Rot=np.linalg.qr(rng.normal(size=(3,3)))[0]; Me=Rot@Ae@Rot.T
def fell(q): return np.einsum('...i,ij,...j',q,Me,q)-1
out3={}
for name,(Mmat,c0_,ff) in {'ellipsoid':(Me,np.zeros(3),fell),'flow':(Mf,c0,fflow)}.items():
    L=np.linalg.cholesky(Mmat); worst=0; mism=0
    for trial in range(300):
        # random points on quadric: y on unit sphere, x = L^{-T} y + c0
        Y=rng.normal(size=(3,3)); Y/=np.linalg.norm(Y,axis=1,keepdims=True)
        Q=Y@np.linalg.inv(L)+c0_   # since (x-c0)^T L L^T (x-c0) = |L^T(x-c0)|^2 ; set L^T(x-c0)=y -> x-c0 = L^{-T}y ; row form: Y @ L^{-1}
        assert np.abs(ff(Q)).max()<1e-12
        Yw=(Q-c0_)@L; n=np.linalg.svd(Yw[1:]-Yw[0])[2][-1]; h=n@Yw[0]
        dy=-2*h*n; dl=dy@np.linalg.inv(L)
        worst=max(worst,np.abs(ff(Q+dl)).max())
        k=2*np.pi; R=rng.uniform(-1,1,(10,3)); g=np.exp(rng.normal(0,.3,10)+1j*rng.uniform(-np.pi,np.pi,10)); Pw=rng.uniform(.5,1.5,3)
        C=cov(R,k*Q,g,Pw); Cp=cov(R,k*(Q+dl),g*np.exp(-1j*R@(k*dl)),Pw); mism=max(mism,np.abs(C-Cp).max()/np.abs(C).max())
    out3[name]=(worst,mism); print('3-D',name,'max shell residual of mirror',worst,'max cov mismatch',mism)
# flow: arrivals on a plane through ORIGIN (great circle of no-flow sphere) now mirrored?
cnt=0; dmin=np.inf
for trial in range(300):
    nrm=rng.normal(size=3); nrm/=np.linalg.norm(nrm)
    # three points on flow shell within plane n^T q = 0: parametrize directions u in plane, radius 1/(1+m.u)
    b1=np.linalg.svd(nrm[None])[2][1:]; ang=rng.uniform(0,2*np.pi,3)
    U=np.cos(ang)[:,None]*b1[0]+np.sin(ang)[:,None]*b1[1]; Q=U/(1+U@m3)[:,None]
    L=np.linalg.cholesky(Mf); Yw=(Q-c0)@L; n=np.linalg.svd(Yw[1:]-Yw[0])[2][-1]; h=n@Yw[0]
    dl=(-2*h*n)@np.linalg.inv(L); 
    if np.linalg.norm(dl)>1e-6 and np.abs(fflow(Q+dl)).max()<1e-10: cnt+=1; dmin=min(dmin,np.linalg.norm(dl))
print('flow: origin-plane triples with exact nonzero mirror',cnt,'/300; min |delta|/k',dmin)
# ---- known waveforms: element-space identity  G'A'S == GAS  (S = known snapshots)
k=2*np.pi; R=rng.uniform(-1,1,(12,3)); u=rng.normal(size=(3,3)); u/=np.linalg.norm(u,axis=1,keepdims=True)
Q=k*u; n=np.linalg.svd(Q[1:]-Q[0])[2][-1]; h=n@Q[0]; dl=-2*h*n
g=np.exp(rng.normal(0,.3,12)+1j*rng.uniform(-np.pi,np.pi,12)); S=rng.normal(size=(3,500))+1j*rng.normal(size=(3,500))
X=np.diag(g)@np.exp(1j*R@Q.T)@S; Xp=np.diag(g*np.exp(-1j*R@dl))@np.exp(1j*R@(Q+dl).T)@S
print('known-waveform element-space mismatch',np.abs(X-Xp).max()/np.abs(X).max(), ' mirror |u|-1:',np.abs(np.linalg.norm(Q+dl,axis=1)/k-1).max())
