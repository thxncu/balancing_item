"""Sampling error of the results in Section 6. Tests use the equal-weighted cosine estimator of the long-run variance and t or F critical values (Lazarus et al., 2018).
1 H0: Cov(X,R)=0 (F test); 2 H0: R2obs<=q (delta method, and split sample: R2obs<=q implies E[2r x'g-(x'g)^2-q r^2]<=0 for every g; g is the regression coefficient in the other half); 3 H0: V(q) not empty; 4 estimates (5) against their bounds; 5 the United Kingdom with the break of January 2013.
Test 3: if v is in V(q), then for every positive semidefinite Z and mu>=0 with Z_jj-2 b_j z_j+(q z0+mu) w_j>=0 for all j the linear moment <Z,E[(x,r)(x,r)']_q>+mu E[r^2] is >=0.
(Z,mu) is chosen on one half of the sample and the moment is tested on the other; the smaller of the two p values is doubled."""
import numpy as np, pandas as pd
from scipy.stats import t as td, f as fd
import note_results as nr
import recid as rc
from sdp import patterns, certificate
def data(key,brk=None):
    S,F,B,ine,tg,mo=nr.calls[key]; T=len(F); t=np.arange(1,T); det=np.column_stack([np.ones(T)]+[(mo==j).astype(float) for j in range(2,13)]+[np.arange(T)/12]); R=S[1:]-S[:-1]-F@B-ine; C=np.c_[det[t],ine[t]] if np.std(ine)>0 else det[t]
    if brk is not None: C=np.c_[C,t>=brk+1,t==brk].astype(float)                     # step in the level of the opening stock after the break, pulse in the month of the break
    P=lambda x: x-C@np.linalg.lstsq(C,x,rcond=None)[0]; X=P(np.c_[S[t],F[t]]); r=P(R[t]); sc=X.std(0); q=r.std(); b=np.r_[1.,B]*sc/q; return X/sc,r/q,b,np.r_[2*b[0]**2,b[1:]**2],C.shape[1]
def lrv(m):
    m=np.asarray(m,float); m=m[:,None] if m.ndim==1 else m; n=len(m); u=rc.ewc_basis(n)@(m-m.mean(0)); return u.T@u/len(u)/n,rc.ewc_nu(n)
def tt(m): V,nu=lrv(m); return m.mean()/np.sqrt(V[0,0]),nu
def Ftest(X,r):
    m=X*r[:,None]; V,nu=lrv(m); k=X.shape[1]; a=m.mean(0); W=a@np.linalg.solve(V,a); return fd.sf((nu-k+1)/nu*W/k,k,nu-k+1)
def R2test(X,r,q,df=1.):
    """delta method; df=(n-p)/(n-p-k): centred at the R2 adjusted for degrees of freedom"""
    h=X@np.linalg.lstsq(X,r,rcond=None)[0]; R2=(h@h)/(r@r); s,nu=tt((2*r*h-h**2-R2*r**2)/(r@r/len(r))+1-(1-R2)*df-q); return td.sf(s,nu)
def R2split(X,r,q):
    h=len(r)//2; ps=[]
    for A,B in ((slice(0,h),slice(h,None)),(slice(h,None),slice(0,h))):
        f=X[B]@np.linalg.lstsq(X[A],r[A],rcond=None)[0]; s,nu=tt(2*r[B]*f-f**2-q*r[B]**2); ps.append(td.sf(s,nu))
    return min(1.,2*min(ps))
def empty_test(X,r,b,w,q):
    n=len(r); h=n//2; ps=[]; Es=patterns(b,w)
    for A,Bb in ((slice(0,h),slice(h,n)),(slice(h,n),slice(0,h))):
        Q,val=certificate(X[A],r[A],Es,q)
        if val>-1e-6: ps.append(1.); continue
        s,nu=tt(Q(X[Bb],r[Bb])); ps.append(td.cdf(s,nu))
    return min(1.,2*min(ps))
if __name__=='__main__':
    Q=(.25,.05); rows=[]; es=[]
    for key in nr.calls:
        X,r,b,w,p=data(key); n,k=X.shape; c=X.T@r/n; M=X.T@X/n; R2=c@np.linalg.solve(M,c)/(r@r/n); d=dict(label=':'.join(key),n=n,k=k,R2=R2,adj=1-(1-R2)*(n-p)/(n-p-k),null=k/(n-p),F=Ftest(X,r))
        for q in Q: d[f'gt{q}']=R2test(X,r,q,(n-p)/(n-p-k)); d[f'split{q}']=R2split(X,r,q)
        for q in Q+(0.,): d[f'empty{q}']=empty_test(X,r,b,w,q)
        z=r**2+((w/b)*X*r[:,None]).sum(1); s,nu=tt(z); d['tau0']=z.mean(); d['ptau']=td.cdf(s,nu); rows.append(d)
        S1=nr.calls[key]; D=np.c_[X,r+X@b]                                             # last column: closing stock, scaled
        for j in range(k):
            if j: e=X[:,j]-np.delete(D,j,1)@np.linalg.lstsq(np.delete(D,j,1),X[:,j],rcond=None)[0]
            else:
                a=D.copy(); a[:,-1]/=b[0]; Vi=np.linalg.inv(a.T@a/n); I=[0,k]; lam,ve=np.linalg.eigh(Vi[np.ix_(I,I)]); g=Vi[:,I]@ve[:,-1]/lam[-1]; e=a@g      # combination with c_t^2+c_{t+1}^2=1
            m=-X[:,j]*r/b[j]; s,nu=tt(m-e**2); s0,_=tt(m); es.append((':'.join(key),j,m.mean(),(e**2).mean(),td.sf(s,nu),td.cdf(s0,nu)))
    D=pd.DataFrame(rows); E=pd.DataFrame(es,columns='label j est bound pabove pneg'.split()); D.to_csv('../results/note_inference.csv',index=False)
    ref=pd.read_csv('../results/note_bounds.csv'); print('check: bounds and estimates agree with note_bounds.csv',np.abs(E.bound.values-ref.regression.values).max().round(9),np.corrcoef(np.sign(E.est),np.sign(ref.est))[0,1])
    print('R2 median',D.R2.median().round(3),'adjusted',D.adj.median().round(3),'k/(n-p) median, max',D.null.median().round(3),D.null.max().round(3)); print('F test rejects Cov(X,R)=0 at 5%:',(D.F<.05).sum())
    rm0=pd.read_csv('../results/note_r2.csv').groupby('label').r2min.first()
    for q in Q: print(q,'R2>q sample',(D.R2>q).sum(),'adjusted',(D.adj>q).sum(),'significant',(D[f'gt{q}']<.05).sum(),'split',(D[f'split{q}']<.05).sum(),'of these nonempty',((D[f'split{q}']<.05)&(D.label.map(rm0)<=q)).sum(),'| emptiness significant',(D[f'empty{q}']<.05).sum(),D[D[f'empty{q}']<.05].label.tolist())
    print('0 emptiness significant',(D['empty0.0']<.05).sum(),D[D['empty0.0']<.05].label.tolist()); print('F among R2>.25:',((D.F<.05)&(D.R2>.25)).sum(),' among R2>.05:',((D.F<.05)&(D.R2>.05)).sum())
    ab=E[E.est>E.bound]; print('estimates above the bound',len(ab),'significantly',(E.pabove<.05).sum(),'negative',(E.est<0).sum(),'significantly',(E.pneg<.05).sum()); print('tau(v0)<0',(D.tau0<0).sum(),'significantly',(D.ptau<.05).sum())
    X,r,b,w,p=data(('oil','GB')); ix=pd.period_range('2002-02',periods=len(nr.calls[('oil','GB')][1]),freq='M'); B0=int(np.where(ix==pd.Period('2013-01'))[0][0])
    for br in (None,B0):
        X,r,b,w,p=data(('oil','GB'),br); n,k=X.shape; print('UK break' if br else 'UK',dict(R2=round(1-((r-X@np.linalg.lstsq(X,r,rcond=None)[0])**2).sum()/(r@r),3),F=round(Ftest(X,r),3)))
        o=nr.moments; nr.moments=lambda key:(X.T@X/n,X.T@r/n,r@r/n,b,w); z=nr.curve(('oil','GB'),[1.,.23,.05]); nr.moments=o; print('  r2min',round(z[2],3),'stock bound',z[1][:,0].round(3),'smallest share at .05',z[4][2,0].round(3),'p R2>.05',round(R2test(X,r,.05),3),'split',round(R2split(X,r,.05),3))
