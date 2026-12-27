"""Standalone checks for impact-scout proposals P1 (projection lemma) and P2 (clock-offset mirror).
P1: single source, sensor phases phi_i(w) in span(E); exact Slepian-Bangs profiled info on a direction shift
    equals (s^T F s) * min_{e in E} sum_w w(w) (k(w)-e(w))^2 when per-frequency phase info is w(w)F (equal gain moduli).
P2: 2-D two waves, nondispersive: mirror {-u2,-u1} + sensor delays tau_i = 2 h0 n^T r_i / c reproduces C(w) at all w."""
import numpy as np
rng=np.random.default_rng(1)
def blocks(r,k,du,P,s2,rho,Eb_f,M,J):
    a=rho*np.exp(1j*k*(r@np.array([np.cos(.4),np.sin(.4)])))
    R=P*np.outer(a,a.conj())+s2*np.eye(M); Ri=np.linalg.inv(R)
    dR=lambda v: P*(np.outer(v,a.conj())+np.outer(a,v.conj()))
    D=[dR(1j*k*(r@du)*a)]
    D+=[dR(np.eye(M)[i]*1j*Eb_f[j]*a) for i in range(1,M) for j in range(J)]
    D+=[dR(np.eye(M)[i]*a) for i in range(M)]+[P*np.outer(a,a.conj()),s2*np.eye(M)]
    X=[Ri@d for d in D]; return np.array([[np.real(np.trace(x@y)) for y in X] for x in X])
def info(r,ks,P,s2,Eb,rho):
    M=r.shape[0];J=Eb.shape[1];F=len(ks);th=.4;du=np.array([-np.sin(th),np.cos(th)])
    ng=1+(M-1)*J;nl=M+2;FI=np.zeros((ng+F*nl,)*2)
    for f in range(F):
        G=blocks(r,ks[f],du,P[f],s2[f],rho[f],Eb[f],M,J); c=list(range(ng))+list(range(ng+f*nl,ng+(f+1)*nl))
        FI[np.ix_(c,c)]+=G
    Jex=FI[0,0]-FI[0,1:]@np.linalg.pinv(FI[1:,1:],rcond=1e-12)@FI[0,1:]
    # closed form
    wf=[]
    for f in range(F):
        G=blocks(r,ks[f],du,P[f],s2[f],rho[f],np.zeros(0),M,0)   # theta + moduli + P + s2 ; theta col = s-ramp phase info*k^2
        Jf=G[0,0]-G[0,1:]@np.linalg.pinv(G[1:,1:])@G[0,1:]; wf.append(Jf/ks[f]**2)
    wf=np.array(wf); b=np.linalg.lstsq(np.sqrt(wf)[:,None]*Eb,np.sqrt(wf)*ks,rcond=None)[0]
    return Jex,np.sum(wf*(ks-Eb@b)**2)
M=7;r=rng.uniform(-1,1,(M,2));om=np.linspace(.7,1.3,9);P=10**np.linspace(.5,1.5,9);s2=np.ones(9)
for name,Eb in [('span{1}',np.c_[np.ones(9)]),('span{w}',np.c_[om]),('span{1,w}',np.c_[np.ones(9),om])]:
    for eta in [0,.02,.1]:
        ks=2*np.pi*om**(1-eta)
        for lab,rho in [('equal',np.ones((9,M))),('unequal',rng.uniform(.5,1.5,(9,M)))]:
            Je,Jc=info(r,ks,P,s2,Eb,rho)
            print(f'P1 {name:9s} eta={eta:.2f} {lab:7s} Jexact={Je:.6e} Jclosed={Jc:.6e} ratio={(Je/Jc if Jc>1e-20 else float("nan")):.6f}')
c=343.;rr=rng.uniform(-2,2,(8,2));az=np.deg2rad([30,100]);U=np.c_[np.cos(az),np.sin(az)]
n=U.sum(0)/np.linalg.norm(U.sum(0));h0=n@U[0];Um=U-2*h0*n;tau=2*h0*(rr@n)/c
g=rng.uniform(.5,1.5,8)*np.exp(1j*rng.uniform(-np.pi,np.pi,8));mx=0
for fr in np.linspace(100,4000,60):
    w=2*np.pi*fr;k=w/c;S=np.diag(rng.uniform(.5,2,2))
    A=g[:,None]*np.exp(1j*k*rr@U.T);B=(g*np.exp(1j*w*tau))[:,None]*np.exp(1j*k*rr@Um.T)
    C1=A@S@A.conj().T;C2=B@S@B.conj().T;mx=max(mx,np.abs(C1-C2).max()/np.abs(C1).max())
print(f'P2 mirror az={np.rad2deg(np.arctan2(Um[:,1],Um[:,0])).round(2)} h0={h0:.3f} max rel mismatch={mx:.2e} tau span={np.ptp(tau)*1e3:.2f} ms')
