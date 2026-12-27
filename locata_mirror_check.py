"""Real-data mirror check (free-field and rigid-sphere steering) on LOCATA (dev, Task 2, recording 3, Eigenmike, 3 static loudspeakers).
Profiled blind covariance-fitting misfit at the true directions vs. the Theorem-1 mirror,
with (a) point sources + white noise, (b) + a diffuse-field term sd * G Gamma G^H, Gamma_ij = sinc(k d_ij).
Data: doi:10.5281/zenodo.3630471 (dev.zip, extract dev/task2/recording3/eigenmike)."""
import numpy as np, pandas as pd, glob, os, sys, warnings
from scipy.io import wavfile; from scipy.signal import stft; from scipy.optimize import least_squares; from scipy.special import spherical_jn, spherical_yn, eval_legendre
warnings.filterwarnings('ignore'); c0=343.0
D=sys.argv[1] if len(sys.argv)>1 else 'data/LOCATA/dev/task2/recording3/eigenmike'
d=pd.read_csv(f'{D}/position_array_eigenmike.txt',sep='\t'); r0=d[['x','y','z']].values[0]
mics=np.array([[d[f'mic{m}_{c}'].values[0] for c in 'xyz'] for m in range(1,33)]); rel=mics-r0
fs,x=wavfile.read(f'{D}/audio_array_eigenmike.wav'); x=x.astype(float)
names=sorted(os.path.basename(f)[16:-4] for f in glob.glob(f'{D}/position_source_*.txt'))
U=np.array([(lambda p:(p-r0)/np.linalg.norm(p-r0))(pd.read_csv(f'{D}/position_source_{s}.txt',sep='\t')[['x','y','z']].values[0]) for s in names])
V=np.array([np.loadtxt(f'{D}/VAD_eigenmike_{s}.txt',skiprows=1) for s in names])
nfft=1024; f_,t_,X=stft(x.T,fs=fs,nperseg=nfft,noverlap=nfft//2); idx=(t_*fs).astype(int)
FV=np.array([[v[max(0,i-nfft//2):i+nfft//2].mean() if i<len(v) else 0 for i in idx] for v in V]); fr=np.where((FV>0.99).all(0))[0]
nrm=np.cross(U[1]-U[0],U[2]-U[0]); nrm/=np.linalg.norm(nrm); h=nrm@U[0]; Um=U-2*h*nrm
sph=lambda u:np.degrees(np.stack([np.arctan2(u[:,1],u[:,0]),np.arcsin(u[:,2])],-1))
print('sources',names,'az/el',sph(U).round(1).tolist()); D_n=np.ptp(rel@nrm); print(f'aperture along n D={D_n:.4f} m; ramp span 2|h|kD at 2.75 kHz = {2*abs(h)*2*np.pi*2750/c0*D_n:.3f} rad'); print(f'plane n={nrm.round(3)} h={h:.4f}; mirror az/el',sph(Um).round(1).tolist(),'; all-active frames',len(fr))
Dm=np.linalg.norm(rel[:,None]-rel[None],axis=-1); a_s=float(np.mean(np.linalg.norm(rel,axis=1))); rhat=rel/np.linalg.norm(rel,axis=1,keepdims=True)
def steer(model,k,u):
    if model=='free': return np.exp(1j*k*(rel@u.T))
    ka=k*a_s; cos=rhat@u.T; out=np.zeros(cos.shape,complex)   # rigid sphere, surface pressure (Wronskian form)
    for n_ in range(int(np.ceil(ka))+13):
        # outgoing wave = h_n^(2) for the e^{+i omega t} phasor convention of scipy.signal.stft
        hp=spherical_jn(n_,ka,derivative=True)-1j*spherical_yn(n_,ka,derivative=True)
        out+=(2*n_+1)*(1j**n_)*(-1j)/(ka**2*hp)*eval_legendre(n_,cos)
    return out
Nf=2000; i_=np.arange(Nf)+0.5; ph=np.arccos(1-2*i_/Nf); tg=np.pi*(1+5**0.5)*i_
Ufib=np.stack([np.cos(tg)*np.sin(ph),np.sin(tg)*np.sin(ph),np.cos(ph)],-1)
def diffuse_coh(model,k):
    if model=='free': return np.sinc(k*Dm/np.pi)
    Af=steer(model,k,Ufib); Gm=Af@Af.conj().T/Nf; return Gm/np.real(np.mean(np.diag(Gm)))
def cost(Rs,ks,Uq,ramp,diffuse,model='free'):
    M=32;P=3; scl=[np.linalg.norm(R) for R in Rs]; Gam=[diffuse_coh(model,k) for k in ks]; St=[steer(model,k,Uq) for k in ks]
    def res(z):
        out=[];o=0
        for b in range(len(Rs)):
            g=z[o:o+M]+1j*z[o+M:o+2*M]; p=z[o+2*M:o+2*M+P]; s2=z[o+2*M+P]; sd=z[o+2*M+P+1]; o+=2*M+P+2
            A=g[:,None]*St[b]; Rm=(A*p)@A.conj().T+s2*np.eye(M)+(sd*(g[:,None]*Gam[b]*g.conj()[None]) if diffuse else 0)
            E=(Rs[b]-Rm)/scl[b]; out+=[E.real.ravel(),E.imag.ravel()]
        return np.concatenate(out)
    z0=[]
    for b,R in enumerate(Rs):
        tr=np.trace(R).real/M; g=np.exp(1j*ks[b]*(rel@ramp)); z0+=[g.real,g.imag,np.full(P,0.2*tr),[0.05*tr],[0.4*tr]]
    return least_squares(res,np.concatenate([np.ravel(a) for a in z0]),method='trf',max_nfev=200,x_scale='jac',xtol=1e-12,ftol=1e-12).cost
rows=[]
for model,band in (('free',[1500,2000,2500,3000,3500,4000]),('free',[2000,2500,3000,3500,4000,4500,5000]),('rigid',[1500,2000,2500,3000,3500,4000])):
    bins=[np.argmin(abs(f_-f)) for f in band]; ks=[2*np.pi*f_[b]/c0 for b in bins]; blocks=np.array_split(fr,5)
    for si,sub in enumerate([fr]+[np.setdiff1d(fr,b) for b in blocks]):
        Rs=[(X[:,b,sub]@X[:,b,sub].conj().T)/len(sub) for b in bins]
        for diffuse in (False,True):
            ct=cost(Rs,ks,U,np.zeros(3),diffuse,model); cm=cost(Rs,ks,Um,2*h*nrm,diffuse,model)
            rows.append(dict(model=model,band=f'{band[0]}-{band[-1]}Hz',subset='full' if si==0 else f'jack{si}',diffuse=diffuse,J_truth=ct,J_mirror=cm,rel_gap=(cm-ct)/ct))
df=pd.DataFrame(rows); df.to_csv('locata_mirror_check.csv',index=False)
for (model,band,dif),g in df.groupby(['model','band','diffuse']):
    full=g[g.subset=='full'].rel_gap.values[0]; jk=g[g.subset!='full'].rel_gap.values; n=len(jk)
    se=np.sqrt((n-1)/n*np.sum((jk-jk.mean())**2))
    J0=g[g.subset=='full'].J_truth.values[0]; Jd=df[(df.model==model)&(df.band==band)&(df.subset=='full')]
    print(f'{model} {band} diffuse={dif}: J_truth={J0:.4f} rel_gap(mirror-truth)={full:.3e} jackknife SE={se:.1e} min/max over jack={jk.min():.3e}/{jk.max():.3e}')
    if dif: print(f'   misfit drop from diffuse term: {1-J0/Jd[~Jd.diffuse].J_truth.values[0]:.3f}')

# Control: misfit change when all true azimuths/elevations are perturbed (diffuse model, 1.5-4 kHz, all frames)
band=[1500,2000,2500,3000,3500,4000]; bins=[np.argmin(abs(f_-f)) for f in band]; ks=[2*np.pi*f_[b]/c0 for b in bins]
Rs=[(X[:,b,fr]@X[:,b,fr].conj().T)/len(fr) for b in bins]
def perturb(U_,daz,de):
    az=np.arctan2(U_[:,1],U_[:,0])+np.radians(daz); el=np.arcsin(U_[:,2])+np.radians(de)
    return np.stack([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)],-1)
ctrl=[]
for model in ('free','rigid'):
    J0=cost(Rs,ks,U,np.zeros(3),True,model)
    for daz,de in [(-10,0),(10,0),(0,-5),(0,5)]:
        ctrl.append(dict(model=model,daz=daz,del_=de,rel_change=cost(Rs,ks,perturb(U,daz,de),np.zeros(3),True,model)/J0-1))
pd.DataFrame(ctrl).to_csv('locata_mirror_controls.csv',index=False); print(pd.DataFrame(ctrl).to_string())

# Basin test: directions free, rigid-sphere steering + rigid-sphere isotropic coherence, 1.5-4 kHz, all frames.
def basin_fit(Rs_,ks_,U0,ramp,model='rigid',diffuse=True,nfev=150):
    M=32;P=3; scl=[np.linalg.norm(R) for R in Rs_]; Gam=[diffuse_coh(model,k) for k in ks_]
    def s2u(t): t=t.reshape(3,2); return np.stack([np.cos(t[:,1])*np.cos(t[:,0]),np.cos(t[:,1])*np.sin(t[:,0]),np.sin(t[:,1])],-1)
    def res(z):
        u=s2u(z[:6]); out=[];o=6
        for b in range(len(Rs_)):
            g=z[o:o+M]+1j*z[o+M:o+2*M]; p=z[o+2*M:o+2*M+P]; s2=z[o+2*M+P]; sd=z[o+2*M+P+1]; o+=2*M+P+2
            A=g[:,None]*steer(model,ks_[b],u); Rm=(A*p)@A.conj().T+s2*np.eye(M)+(sd*(g[:,None]*Gam[b]*g.conj()[None]) if diffuse else 0)
            E=(Rs_[b]-Rm)/scl[b]; out+=[E.real.ravel(),E.imag.ravel()]
        return np.concatenate(out)
    z0=[np.stack([np.arctan2(U0[:,1],U0[:,0]),np.arcsin(U0[:,2])],-1).ravel()]
    for b,R in enumerate(Rs_):
        tr=np.trace(R).real/M; g=np.exp(1j*ks_[b]*(rel@ramp)); z0+=[g.real,g.imag,np.full(P,0.2*tr),[0.05*tr],[0.4*tr]]
    z0=np.concatenate([np.ravel(a) for a in z0])
    w=least_squares(lambda w_:res(np.concatenate([z0[:6],w_])),z0[6:],method='trf',max_nfev=150,x_scale='jac').x
    sol=least_squares(res,np.concatenate([z0[:6],w]),method='trf',max_nfev=nfev,x_scale='jac')
    return sol.cost, s2u(sol.x[:6])
def h0_of(Uq):
    nn=np.cross(Uq[1]-Uq[0],Uq[2]-Uq[0]); nn/=np.linalg.norm(nn); return abs(nn@Uq[0])
ang=lambda a,b: np.degrees(np.arccos(np.clip(np.sum(a*b,-1),-1,1)))
bres=[]
for lab,U0,ramp in (('truth-start',U,np.zeros(3)),('mirror-start',Um,2*h*nrm)):
    J,Ue=basin_fit(Rs,ks,U0,ramp)
    bres.append(dict(start=lab,J=J,h0_end=h0_of(Ue),az_el_end=sph(Ue).round(1).tolist(),err_vs_truth_deg=ang(Ue,U).round(1).tolist()))
bdf=pd.DataFrame(bres); bdf.to_csv('locata_basin_fits.csv',index=False); print(bdf.to_string())
print('end-point separation (deg):',ang(*[basin_fit(Rs,ks,U0,r)[1] for U0,r in ((U,np.zeros(3)),(Um,2*h*nrm))]).max().round(3) if False else 'see CSV')
