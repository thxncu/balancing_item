"""Proposition 4: the bounds from the dual problem equal those from the programme over V(r2) (results/note_r2.csv), and E(Q_t) follows (10)."""
import numpy as np, pandas as pd
import note_results as nr
from inference import data
from sdp import patterns, upper, smallest
L=pd.read_csv('../results/note_r2.csv'); w0=0.; w1=0.; m=0; miss=0
for key in nr.calls:
    l=':'.join(key); X,r,b,w,p=data(key); n,k=X.shape; Es=patterns(b,w); I=np.eye(k)
    for q in (.5,.1):
        z=L[(L.label==l)&(L.r2==q)].reset_index(drop=True)
        d=[upper(X,r,Es,I[j],q)[0] for j in range(k)]; e=z.bound.isna().all(); f=any(not v>-1e-7 for v in d)
        if e!=f: miss+=1; print('emptiness differs',l,q,z.r2min[0],np.round(d,5))
        if not e and not f: w0=max(w0,np.abs(np.array(d)-z.bound.values).max()); m+=k
        if not e: w1=max(w1,abs(max(0,smallest(X,r,Es,q)[0])-z.minshareR[0]))
print('bounds compared',m,'largest difference',w0,'smallest share',w1,'emptiness differs',miss)
g=np.random.default_rng(3); bad=0
for _ in range(2000):
    k=g.integers(2,6); b=np.r_[1.,g.choice([-1,1],k-1)*g.uniform(.3,2,k-1)]; w=np.r_[2.,b[1:]**2]; v=g.exponential(1,k); A=g.normal(size=(k+1,k+1)); W=A@A.T; q=g.random(); mu=g.random(); H=g.normal(size=(k+1,k+1)); M=H@H.T
    XX=W[:k,:k]+np.diag(v); c=W[:k,k]-b*v; t=W[k,k]+w@v; EQ=np.trace(M[:k,:k]@XX)+2*M[:k,k]@c+(q*M[k,k]+mu)*t; gi=np.diag(M)[:k]-2*b*M[:k,k]+(q*M[k,k]+mu)*w
    Mv=W.copy(); Mv[k,k]*=q; bad+=abs(EQ-np.trace(M@Mv)-mu*W[k,k]-gi@v)>1e-8*(1+abs(EQ))
print('identity (10) violated',bad)

t=.3; vs=.001; vF=.4; VF=(1-t)**2*vF; C=lambda h:.8**h; G=np.array([[C(0)+vs,C(1)],[C(1),C(0)+vs]]); c=(1-t)*np.array([C(1)-C(0),C(0)-C(1)]); print('undercoverage example: true share',t*t*vF/VF,'best combination',1-c@np.linalg.solve(G,c)/VF,'remainder',(t*t*vF+2*vs)/VF)
r=.95; print('two flows recorded in part: true share',t*t/(1-t)**2,'remainder',t*t*2*(1-r)/(1-t)**2)
# unrecorded change offset by an outflow in the same month: no errors, records S,P,M,X,Q
g=np.random.default_rng(1); B=np.array([1.,1,-1,-1]); T=400000; P,M,Xp=(2*g.normal(size=T) for _ in range(3)); U=g.normal(size=T); eta=2*g.normal(size=T)
from scipy.signal import lfilter
S1=lfilter([1.],[1,-.8],-eta); S=np.r_[0,S1[:-1]]; Q=.2*S+P+M-Xp+U+eta; X=np.c_[S,P,M,Xp,Q]; a=np.linalg.lstsq(X,U,rcond=None)[0]; print('flows that respond: coefficients',a.round(2),'R2',round(1-((U-X@a)**2).mean()/U.var(),2),'identity',np.abs(S1-(S+P+M-Xp-Q+U)).max())

# record names follow the columns that are present
from load_data import NAMES as RECORDS
assert all(len(RECORDS[k])==1+nr.calls[k][1].shape[1] for k in nr.calls)
assert (RECORDS['gas','BN'],RECORDS['gas','KR'],RECORDS['gas','TW'],RECORDS['oil','FI'])==(['Stock','Production','Exports','Total demand'],['Stock','Production','Imports','Total demand'],['Stock','Production','Imports','Total demand'],['Stock','Imports','Refinery intake']); print('record names agree with the data')
