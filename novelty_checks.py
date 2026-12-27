"""Verification checks for novelty proposals (SPL mirror-ambiguity Letter).
P1: great-circle limit (tilt == wavenumber change; N^{-1/4} law with constant (2 pi N I_tau)^{-1/4}).
P2: sphere criterion for lattice aliases; speed-alias bound k' >= pi/Delta - k.
P3: reference-sensor rule (d+1 references, baselines < lambda/2 spanning R^d).
Usage: python novelty_checks.py [T]   (T = Monte Carlo trials per N; default 200)"""
import sys, numpy as np
from scipy.optimize import least_squares
T=int(sys.argv[1]) if len(sys.argv)>1 else 200
k=2*np.pi
def cov(R,Q,g,S,s2):
    GA=g[:,None]*np.exp(1j*R@Q.T); return GA@S@GA.conj().T+s2*np.eye(len(R))
def dual_vectors(B,rmax):
    Bd=2*np.pi*np.linalg.inv(B).T; n=int(np.ceil(rmax/np.min(np.linalg.norm(Bd,axis=0))))+3
    return np.array([Bd@np.array([i,j]) for i in range(-n,n+1) for j in range(-n,n+1) if np.linalg.norm(Bd@np.array([i,j]))<=rmax+1e-12])
# ---- P2: sphere criterion, half-plane alias probability ----
def alias_prob(B,th,tol=1e-12):
    K=dual_vectors(B,4*k); q1=k*np.stack([np.cos(th[:,0]),np.sin(th[:,0])],1); q2=k*np.stack([np.cos(th[:,1]),np.sin(th[:,1])],1)
    has=np.zeros(len(th),bool)
    for kap in K:
        a=q1;b=q2+kap;m=(a+b)/2;d=b-a;L=np.linalg.norm(d,axis=1);ok=(L<=2*k)&(L>0)
        hh=np.sqrt(np.clip(k*k-L*L/4,0,None)); n=np.stack([-d[:,1],d[:,0]],1)/np.where(L>0,L,1)[:,None]
        for s in (1,-1):
            c=m+s*hh[:,None]*n; triv=np.allclose(kap,0)&(np.linalg.norm(c,axis=1)<1e-9)
            has|=ok&~triv&((a-c)[:,1]>=-tol)&((b-c)[:,1]>=-tol)
    return has.mean()
th=np.random.default_rng(1).uniform(0,np.pi,(200000,2)); hexB=lambda R: R*np.array([[1,.5],[0,np.sqrt(3)/2]])
for name,B in [('L 0.5',np.eye(2)*.5),('L 0.26',np.eye(2)*.26),('L 0.24',np.eye(2)*.24),('hex 0.5',hexB(.5)),('hex 0.3',hexB(.3))]:
    print('P2 alias prob (azimuths in [0,pi])',name,round(alias_prob(B,th),4))
# speed alias bound
rs=np.random.default_rng(3); Delta=0.2; Kd=dual_vectors(np.eye(2)*Delta,30*k); Ks=Kd[np.argsort(np.linalg.norm(Kd,axis=1))][:40]
def circum(P3):
    a,b,c=P3; o=np.linalg.solve(2*np.array([b-a,c-a]),np.array([b@b-a@a,c@c-a@a])); return o,np.linalg.norm(a-o)
mins=[]
for t in range(100):
    a3=rs.uniform(0,2*np.pi,3); Q=k*np.stack([np.cos(a3),np.sin(a3)],1); m=1e9
    for k2 in Ks:
        for k3 in Ks:
            if np.allclose(k2,0) and np.allclose(k3,0): continue
            try: m=min(m,circum(np.array([Q[0],Q[1]+k2,Q[2]+k3]))[1])
            except np.linalg.LinAlgError: pass
    mins.append(m/k)
print("P2 speed alias: min k'/k = %.3f (bound pi/(Delta k)-1 = %.3f)"%(min(mins),np.pi/Delta/k-1))
# ---- P1: great circle, 3-D P=4 ----
r3=np.random.default_rng(7); M=12; R3=r3.uniform(-1,1,(M,3)); az=np.deg2rad([20,110,200,290])
g3=np.exp(r3.normal(0,.3,M)+1j*r3.uniform(-np.pi,np.pi,M)); g3=g3/g3[0]
U=lambda a,e: np.stack([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)],1)
def C3(x):
    g=np.concatenate([[1],x[13:13+M-1]+1j*x[13+M-1:]]); return cov(R3,k*U(x[:4],x[4:8]),g,np.diag(np.exp(x[8:12])),np.exp(x[12]))
x3=np.concatenate([az,np.zeros(8),[np.log(.1)],g3[1:].real,g3[1:].imag]); C=C3(x3); Ci=np.linalg.inv(C); h=1e-6
D=[(cov(R3,k*np.sqrt(1-h)*U(az,0*az),g3,np.eye(4),.1)-cov(R3,k*np.sqrt(1+h)*U(az,0*az),g3,np.eye(4),.1))/(2*h)]+[(C3(x3+e)-C3(x3-e))/(2*h) for e in np.eye(len(x3))*h]
F=np.array([[np.trace(Ci@a@Ci@b).real for b in D] for a in D]); I=F[0,0]-F[0,1:]@np.linalg.pinv(F[1:,1:],rcond=1e-10)@F[0,1:]
print('P1 I_tau per snapshot = %.2f'%I)
Ch=np.linalg.cholesky(C); rr=np.random.default_rng(99)
for N in [10000,100000]:
    eh=[]
    for t in range(T):
        W=(rr.normal(size=(M,N))+1j*rr.normal(size=(M,N)))/np.sqrt(2); X=Ch@W; Rh=X@X.conj().T/N; Li=np.linalg.inv(np.linalg.cholesky(Rh))
        f=lambda x: (lambda E: np.concatenate([E.real.ravel(),E.imag.ravel()]))(Li@(Rh-C3(x))@Li.conj().T)
        eh.append(np.mean(least_squares(f,x3,method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=40000).x[4:8]))
    eh=np.array(eh); Z=np.sqrt(N*I)*np.sin(eh)**2
    print('P1 N=%d RMSE(common elevation)/(2 pi N I)^(-1/4) = %.3f; mean Z\'=%.3f (theory 0.399); P(Z\'<0.05)=%.3f (theory 0.520)'%(N,np.sqrt(np.mean(eh**2))*(2*np.pi*N*I)**.25,Z.mean(),np.mean(Z<.05)))
