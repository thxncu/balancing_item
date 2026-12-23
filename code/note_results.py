"""Bounds and estimates for the 206 records: the numbers of Section 6 except the tests. Input: ../data/balances.csv."""
import numpy as np, pandas as pd
import recid as rc
from load_data import calls
def bounds():
    out=[]
    N4={}
    for (db,ar),(S,F,B,ine,tg,mo) in calls.items():
        T=len(F); t=np.arange(1,T); det=np.column_stack([np.ones(T)]+[(mo==j).astype(float) for j in range(2,13)]+[np.arange(T)/12]); R=S[1:]-S[:-1]-F@B-ine
        C=np.c_[det[t],ine[t]] if np.std(ine)>0 else det[t]; P=lambda x: x-C@np.linalg.lstsq(C,x,rcond=None)[0]
        s0,s1,f,r=P(S[t]),P(S[t+1]),P(F[t]),P(R[t]); X0=[s0]+[f[:,j] for j in range(f.shape[1])]; n=len(t); p=C.shape[1]
        lagS,lagF=P(S[t-1]),P(F[t-1]); Q=rc.ewc_basis(n); nu=rc.ewc_nu(n)
        for j in range(len(X0)):
            x=X0[j]; w=2. if j==0 else B[j-1]**2; oth=[X0[i] for i in range(len(X0)) if i!=j]; tot=(x@x)/(n-p); rem=(r@r)/(n-p)/w
            def pv(Z): Z=np.column_stack(Z); e=x-Z@np.linalg.lstsq(Z,x,rcond=None)[0]; return (e@e)/(n-p)          # same divisor for both bounds: they come from one covariance matrix
            if j==0:      # the stock error enters S_t and S_{t+1}: min c'Vc/(c_t^2+c_{t+1}^2)
                Z=np.column_stack(oth); E=np.c_[s0,s1]; E=E-Z@np.linalg.lstsq(Z,E,rcond=None)[0]; reg=np.linalg.eigvalsh(E.T@E/(n-p))[0]
                Z=np.c_[Z,lagF]; E=np.c_[s0,s1]; E=E-Z@np.linalg.lstsq(Z,E,rcond=None)[0]; reg2=np.linalg.eigvalsh(E.T@E/(n-p))[0]
            else: reg=pv(oth+[s1]); reg2=pv(oth+[s1,lagS]+[lagF[:,i] for i in range(lagF.shape[1])])
            m=-x*r/(1. if j==0 else B[j-1]); est=m.sum()/(n-p); u=Q@(m-m.mean()); se=np.sqrt((u**2).mean()*n)/(n-p); 
            out.append(dict(label=f'{db}:{ar}',record='stock' if j==0 else f'flow{j}',target=j-1==tg,remainder=rem/tot,regression=reg/tot,lags=reg2/tot,est=est/tot,t=est/se,nu=nu,n=n))
        N4[(db,ar)]=(np.asarray(B),tg)
    D=pd.DataFrame(out); D.to_csv('../results/note_bounds.csv',index=False)
    print('records',len(D),'balances',D.label.nunique()); print('remainder bound >=1 (no information):',(D.remainder>=1).mean().round(3),(D.remainder>=1).sum()); D['rb']=D.remainder.clip(upper=1)
    print('regression bound tighter:',(D.regression<=D.rb+1e-12).mean().round(3)); print(D[['rb','regression','lags']].describe().loc[['25%','50%','75%']].round(3))
    from scipy.stats import t as td
    c=td.ppf(.95,D.nu); print('estimate negative',(D.est<0).mean().round(3),'significantly negative 5% one-sided',(D.t<-c).sum(),'above regression bound',(D.est>D.regression).sum(),'balances with a significantly negative one',D[D.t<-c].label.nunique(),'balances with any inadmissible',D[(D.est<0)|(D.est>D.regression)].label.nunique()); print('ratio of bounds median',(D.regression/D.rb).median().round(3))
    for l in ('oil:GB','gas:FR','gas:AT'): print(l,N4[tuple(l.split(':'))]); print(D[D.label==l].round(3).to_string(index=False))
    return D

# ---- bounds as a function of r2: largest share of each record with delta'N^-1 delta <= r2 tau (Proposition 3), sample moments
GRID=[1.,.75,.5,.25,.1,.05,.02]
def moments(key):
    S,F,B,ine,tg,mo=calls[key]; T=len(F); t=np.arange(1,T); det=np.column_stack([np.ones(T)]+[(mo==j).astype(float) for j in range(2,13)]+[np.arange(T)/12]); R=S[1:]-S[:-1]-F@B-ine
    C=np.c_[det[t],ine[t]] if np.std(ine)>0 else det[t]; P=lambda x: x-C@np.linalg.lstsq(C,x,rcond=None)[0]; X=P(np.c_[S[t],F[t]]); r=P(R[t]); sc=X.std(0); X=X/sc; q=r.std(); r=r/q; n=len(t)
    b=np.r_[1.,B]*sc/q; return X.T@X/n,X.T@r/n,r@r/n,b,np.r_[2*b[0]**2,b[1:]**2]                  # shares a_j: error variances relative to the variance of the record
def problem(key):
    """the matrix in (4) at r2=q as a function of u = variances relative to their bounds at r2=1, preconditioned with the Cholesky factor of the observed matrix"""
    M,c,ta,b,w=moments(key); k=len(c); O=np.block([[M,c[:,None]],[c[None],np.array([[ta]])]]); T=np.linalg.inv(np.linalg.cholesky(O)); Oi=np.linalg.inv(O); Es=[]; top=np.empty(k)
    for j in range(k):
        E=np.zeros((k+1,k+1)); E[j,j]=1; E[j,k]=E[k,j]=-b[j]; E[k,k]=w[j]; Es.append(E); top[j]=1/np.linalg.eigvals(Oi@E).real.max()
    J=np.zeros((k+1,k+1)); J[k,k]=1; TO=lambda A: T@A@T.T
    def lmi(u,q): A=TO(O)-(1-q)*ta*TO(J)-sum(u[j]*top[j]*(TO(Es[j])-(1-q)*w[j]*TO(J)) for j in range(k)); return (A+A.T)/2
    return M,c,ta,b,w,k,top,lmi
def extreme(S,q,g,sign):
    """largest (sign=1) or smallest (-1) value of g'v over the set at r2=q; nan if the set is empty"""
    import cvxpy as cp
    k,top,lmi=S[5:]; u=cp.Variable(k,nonneg=True); pr=cp.Problem(cp.Maximize(sign*(np.asarray(g)*top)@u),[lmi(u,q)>>0])
    try: pr.solve(solver='CLARABEL')
    except Exception: pass
    if pr.status not in ('optimal','infeasible','infeasible_inaccurate'): print('solver:',pr.status,q)
    return sign*pr.value if pr.status=='optimal' else np.nan
def curve(key,grid=None):
    import cvxpy as cp
    S=problem(key); M,c,ta,b,w,k,top,lmi=S; I=np.eye(k); g=grid or GRID
    hi_=[[extreme(S,q,I[j],1) for j in range(k)] for q in g]; lo_=[[extreme(S,q,I[j],-1) for j in range(k)] for q in g]; tot=[[extreme(S,q,w/ta,m) for m in (-1,1)] for q in g]
    lo,hi=0.,1.                                                                     # smallest compatible r2: bisection on feasibility
    for _ in range(16):
        mid=(lo+hi)/2; u=cp.Variable(k,nonneg=True); t=cp.Variable(); pr=cp.Problem(cp.Maximize(t),[lmi(u,mid)-t*np.eye(k+1)>>0,t<=1]); pr.solve(solver='CLARABEL'); lo,hi=(lo,mid) if t.value is not None and t.value>1e-8 else (mid,hi)
    v0=-c/b; ok0=bool((v0>=0).all() and np.linalg.eigvalsh(M-np.diag(v0))[0]>0 and ta-w@v0>=0)
    R2=c@np.linalg.solve(M,c)/ta
    return key,np.array(hi_),(0. if ok0 else min(hi,R2)),np.array(lo_),np.array(tot),c@np.linalg.solve(M,c)/ta,ok0
if __name__=='__main__':
    D=bounds()
    from multiprocessing import Pool
    with Pool(2) as p: X=p.map(curve,list(calls),chunksize=1)
    L=[]
    for key,res,rm,low,tot,R2,ok0 in X:
        for j in range(res.shape[1]):
            for g,q in enumerate(GRID): L.append((':'.join(key),'stock' if j==0 else f'flow{j}',q,res[g,j],rm,low[g,j],tot[g,0],tot[g,1],R2,ok0))
    L=pd.DataFrame(L,columns=['label','record','r2','bound','r2min','lower','minshareR','maxshareR','R2obs','point_ok']); L.to_csv('../results/note_r2.csv',index=False); W=L.pivot_table(index=['label','record'],columns='r2',values='bound',dropna=False)
    print('nonempty balances',{q:int(L[(L.r2==q)&L.bound.notna()].label.nunique()) for q in GRID}); ok=W.notna().all(axis=1); print('records in balances nonempty at all r2',ok.sum()); print('median bound, all nonempty',W.median().round(3).to_dict()); print('median, common records',W[ok].median().round(3).to_dict()); print('75%',W[ok].quantile(.75).round(3).to_dict())
    rm=L.groupby('label').r2min.first(); print('smallest r2 compatible: quantiles',rm.quantile([.25,.5,.75,.9,1]).round(3).to_dict()); chk=D.set_index(['label','record']).regression; print('r2=1 equals regression bound, largest difference',(W[1.]-chk*0-W[1.]).abs().max(), (W[1.]-chk).abs().max())
    for l in ('oil:GB','gas:FR','oil:AU'): print(l,round(rm[l],3)); print(W.loc[l].round(3).to_string())
    V=np.array([[101.,100],[100,101]]); print('counterexample: remainder',(202-200)/2,'residual variance',101-1e4/101,'1/lambda',1/np.linalg.eigvalsh(np.linalg.inv(V))[-1])
    b1=L.groupby('label').first(); print('observed R2 of the remainder on the records: quartiles',b1.R2obs.quantile([0,.25,.5,.75,1]).round(3).tolist(),'balances with (5) admissible',int(b1.point_ok.sum()))
    for q in GRID:
        z=L[L.r2==q].groupby('label').first(); y=L[(L.r2==q)&L.bound.notna()]; e=z[z.bound.notna()&(z.R2obs>q)]; print(q,'error-free records excluded',int((z.R2obs>q).sum()),'of which set nonempty',len(e),'median smallest share of Var(R) there',round(e.minshareR.median(),3),'balances where some single lower bound is positive',y[y.lower>1e-5].label.nunique())
    fine=[.02,.03,.05,.08,.12,.17,.23,.3,.4,.5,.6,.7,.8,.9,1.]; X=curve(('oil','GB'),fine); uk=X[1]                                   # Figure 1b
    pd.DataFrame(uk,columns=['Stock','Production','Imports','Exports','Refinery intake'],index=pd.Index(fine,name='r2')).assign(minshareR=X[4][:,0],maxshareR=X[4][:,1],R2obs=X[5]).to_csv('../results/note_r2_uk.csv')
    print('UK: R2obs',round(X[5],3)); print(pd.DataFrame(np.c_[X[4],X[3]],index=fine).round(3).to_string())
