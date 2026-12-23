"""Three balances in detail, robustness, absolute limits and simulations. Usage: python jos_extra.py [cases|balances|sim|all]"""
import sys, itertools, numpy as np, pandas as pd
from scipy.stats import t as td, f as fdist
from scipy.linalg import solve_discrete_lyapunov
import warnings; warnings.filterwarnings('ignore',message='Mean of empty slice')
import note_results as nr
from inference import data, lrv, Ftest, R2test, R2split, empty_test
from sdp import patterns, upper, smallest
from load_data import NAMES as RECORDS
NAMES=['Stock','Production','Imports','Exports','Refinery intake or demand']          # only for the three balances in detail, in which every flow varies
GB,FR,AU=('oil','GB'),('gas','FR'),('oil','AU')
def limit(m,base,up=True,df=1.):
    """share mean(m)/mean(base) and its one-sided 95% limit; the series for the ratio is (m-share*base)/mean(base); df: n/(n-k) or (n-p)/(n-p-k)"""
    s=m.mean()/base.mean(); V,nu=lrv((m-s*base)/base.mean()); e=td.ppf(.95,nu)*np.sqrt(V[0,0]); return s,min(1.,s*df+e) if up else max(0.,s-e)
def reg(X,r,b,j):
    """closed form at r2=1: squared best combination"""
    n,k=X.shape; D=np.c_[X,r+X@b]
    if j: return (X[:,j]-np.delete(D,j,1)@np.linalg.lstsq(np.delete(D,j,1),X[:,j],rcond=None)[0])**2
    a=D.copy(); a[:,-1]/=b[0]; Vi=np.linalg.inv(a.T@a/n); I=[0,k]; lam,ve=np.linalg.eigh(Vi[np.ix_(I,I)]); return (a@(Vi[:,I]@ve[:,-1]/lam[-1]))**2
def raw(key,brk=None):
    """partialled-out series in the units of the source"""
    S,F,B,ine,tg,mo=nr.calls[key]; T=len(F); t=np.arange(1,T); det=np.column_stack([np.ones(T)]+[(mo==j).astype(float) for j in range(2,13)]+[np.arange(T)/12]); C=np.c_[det[t],ine[t]] if np.std(ine)>0 else det[t]
    P=lambda x: x-C@np.linalg.lstsq(C,x,rcond=None)[0]; return P(np.c_[S[t],F[t]]),P((S[1:]-S[:-1]-F@B-ine)[t]),B,S[t],F[t],(S[1:]-S[:-1]-F@B-ine)[t]
def omega(key,a):
    """largest variance, relative to Var(R), of unrecorded changes that lie between -a and 0 times total recorded inflows (production and imports) in every month"""
    X,r,B,S,F,R=raw(key); G=F[:,B>0].sum(1).max(); return (a*G/2)**2/(r@r/len(r))
def persist(X,r,b,lo=0.,hi=.95):
    """largest bound for the stock over error autocorrelations in [lo,hi], no limit on the relation: with A the residual covariance matrix of S_t and S_{t+1} given the flows, the bound is
    at most the smaller diagonal element m for every rho, and equals m at rho=A12/m; otherwise the nearer end point is the maximiser. Returns (rho, series whose mean is the bound)"""
    n=len(r); F=X[:,1:]; H=np.c_[X[:,0],(r+X@b)/b[0]]; H=H-F@np.linalg.lstsq(F,H,rcond=None)[0]; A=H.T@H/n; i=int(np.argmin(np.diag(A))); rho=float(np.clip(A[0,1]/A[i,i],lo,hi))
    if lo<A[0,1]/A[i,i]<hi: return rho,H[:,i]**2
    P=np.array([[1,rho],[rho,1]]); L=np.linalg.cholesky(P); w,v=np.linalg.eigh(np.linalg.solve(L,np.linalg.solve(L,A).T)); c=np.linalg.solve(L.T,v[:,0]); return rho,(H@c)**2/(c@P@c)
def persist_limit(X,r,b,df,lo=0.,hi=.95,switch=False):
    """bound and upper 95% limit when the autocorrelation is chosen to maximise the bound. For every autocorrelation the bound is at most each of the two residual variances of the stock given
    the flows, so the smaller of their one-sided 97.5% limits is valid wherever the maximum lies (Bonferroni), but very wide if it is at an end point. switch=True uses the ordinary 95% limit for the end point
    when the sample puts the maximum there; this has no such guarantee (jos_sim_selected.csv). Also returns A12/m, the ratio of the two generalised eigenvalues at the chosen value, and the distance of the two variances in standard errors"""
    n=len(r); F=X[:,1:]; H=np.c_[X[:,0],(r+X@b)/b[0]]; H=H-F@np.linalg.lstsq(F,H,rcond=None)[0]; A=H.T@H/n; m=A.diagonal().min(); q=A[0,1]/m; ro,ms=persist(X,r,b,lo,hi); base=X[:,0]**2; b0=base.mean()
    P=np.array([[1,ro],[ro,1]]); e=np.sort(np.linalg.eigvals(np.linalg.solve(P,A)).real); y=(H[:,0]**2-H[:,1]**2)/b0; V,nu=lrv(y); z=abs(y.mean())/np.sqrt(V[0,0])
    if switch and not lo<q<hi: s,u=limit(ms,base,True,df); return ro,s,u,q,e[1]/e[0],z
    u=[]
    for i in (0,1): s=A[i,i]/b0; V,nu=lrv((H[:,i]**2-s*base)/b0); u.append(s*df+td.ppf(.975,nu)*np.sqrt(V[0,0]))
    return ro,ms.mean()/b0,min(1.,min(u)),q,e[1]/e[0],z
def cases():
    out=[]; top=[]; rho=[]
    for key,qs in ((GB,(1.,.25,.05)),(FR,(1.,.25,.13)),(AU,(1.,.75,.67))):
        X,r,b,w,p=data(key); n,k=X.shape; df=(n-p)/(n-p-k); l=':'.join(key); Xr,rr,B,S,F,R=raw(key); mean=np.r_[S.mean(),F.mean(0)]; sd=Xr.std(0); Es=patterns(b,w); I=np.eye(k)
        for q in qs:
            for j in range(k):
                v,m=upper(X,r,Es,I[j],q); s,u=limit(m,X[:,j]**2,True,df) if m is not None else (np.nan,np.nan); out.append((l,NAMES[j],q,(r@r/n)/w[j],s,u,100*sd[j]*np.sqrt(s)/mean[j]))
        brk=[None]
        if key==GB: ix=pd.period_range('2002-02',periods=len(nr.calls[key][1]),freq='M'); brk.append(int(np.where(ix==pd.Period('2013-01'))[0][0]))
        for q in qs+(.5,.1,.05):
            for bk in brk:
                X1,r1,b1,w1,p1=data(key,bk); v,m=smallest(X1,r1,patterns(b1,w1),q); s,lo=limit(m,r1**2,False) if m is not None else (np.nan,np.nan); top.append((l,bk is not None,n,q,s,lo,Ftest(X1,r1),R2test(X1,r1,q,(n-p1)/(n-p1-k)),R2split(X1,r1,q),empty_test(X1,r1,b1,w1,q)))
        for ro in (0.,.5,.8,.9,.95):                                       # autocorrelation of the stock error
            Eo=patterns(b,w,ro)
            for q in qs[:1]+qs[-1:] if key==GB else qs[:2]:
                _,m=smallest(X,r,Eo,q); ms=upper(X,r,Eo,I[0],q)[1]; rho.append((l,ro,q,limit(ms,X[:,0]**2,True,df)[1],100*sd[0]*np.sqrt(ms.mean())/mean[0],*[upper(X,r,Eo,I[j],q)[0] for j in range(k)],*(limit(m,r**2,False) if m is not None else (np.nan,np.nan))))
        ro,ms=persist(X,r,b); rho.append((l,f'largest up to .95, at {ro:.3f}',1.,persist_limit(X,r,b,df)[2],100*sd[0]*np.sqrt(ms.mean())/mean[0],ms.mean(),*[np.nan]*(k-1),np.nan,np.nan))
        i,h=2,k-1                                                       # an error common to imports and use, which cancels in the remainder
        lo=np.zeros(k+1); lo[i]=1; lo[h]=Xr.std(0)[i]/Xr.std(0)[h]; lo[k]=-(b[i]+b[h]*lo[h]); C=np.outer(lo,lo)
        for q in (1.,qs[1]): rho.append((l,'common error imports/use',q,np.nan,np.nan,upper(X,r,Es+[C],np.r_[I[0],0],q)[0],np.nan,upper(X,r,Es+[C],np.r_[I[i],1],q)[0],np.nan,upper(X,r,Es+[C],np.r_[I[h],lo[h]**2],q)[0],smallest(X,r,Es+[C],q)[0],np.nan))
        R2=1-((r-X@np.linalg.lstsq(X,r,rcond=None)[0])**2).sum()/(r@r); cf=np.linalg.lstsq(Xr,rr,rcond=None)[0]; print(l,'coefficients of the remainder on the records',dict(zip(NAMES,cf.round(3))),'R2',round(R2,3),'mean R',round(R.mean(),2),'in % of mean flow',round(100*R.mean()/F.mean(0).max(),2),'sd R partialled',round(rr.std(),2),'mean stock',round(S.mean(),1),'mean flows',F.mean(0).round(1),'sd stock',sd.round(2))
    C=pd.DataFrame(out,columns=['label','record','r2','remainder','bound','upper','sd_pct_mean']); T=pd.DataFrame(top,columns=['label','break_removed','n','r2','minshare','lower','p_F','p_delta','p_split','p_empty']).drop_duplicates(['label','r2','break_removed'])
    H=pd.DataFrame(rho,columns=['label','rho','r2','upper_stock','sd_stock_pct_mean']+NAMES+['minshare','lower'])
    for d,f in ((C,'jos_cases'),(T,'jos_cases_limits'),(H,'jos_dependence')): d.to_csv(f'../results/{f}.csv',index=False); print(d.round(4).to_string())
    a=pd.read_csv('../results/note_bounds.csv'); a=a[a.label.isin(C.label)]; print('check with note_bounds.csv',max(np.abs(np.sort(C[(C.r2==1)&(C.label==l)].bound.values)-np.sort(a[a.label==l].regression.values)).max() for l in C.label.unique()))
def controls(key):
    S,F,B,ine,tg,mo=nr.calls[key]; T=len(F); t=np.arange(1,T); C=np.column_stack([(mo==j).astype(float) for j in range(1,13)]+[np.arange(T)/12]+([ine] if np.std(ine)>0 else [])); return C[t],(S[1:]-S[:-1]-F@B-ine)[t],F[t],B,S[t],S[t+1]
def width(R,C):
    """narrowest range that contains R-Cb for some b, i.e. every month of the unrecorded change if the errors vanish after partialling out (C spans the constant); linear programme"""
    from scipy.optimize import linprog
    n=len(R); q=np.linalg.qr(C)[0]; p=q.shape[1]; s=np.abs(R).max(); o=linprog(np.r_[np.zeros(p),1.],A_ub=np.r_[np.c_[q,-np.ones(n)],np.c_[-q,-np.ones(n)]],b_ub=np.r_[R/s,-R/s],bounds=[(None,None)]*p+[(0,None)],method='highs'); assert o.status==0; return 2*o.fun*s
def width_moments(key):
    """range of unrecorded changes required by Assumption 1 through first moments: with Z=S_t+S_{t+1}, Cov(Z,E)=0, Cov(S_t,E)<=0 and Cov(B_jF_jt,E)<=0, so 2 mean(YR)/mean|Y| is a lower bound for
    Y=aZ+bS_t+sum c_j B_j F_jt with b,c_j>=0; the best Y by linear programming, then the ratio is computed directly. Returns the bound from Z alone and from the best Y"""
    from scipy.optimize import linprog
    C,R,F,B,S0,S1=controls(key); C=C[:,C.any(0)]; P=lambda x:x-C@np.linalg.lstsq(C,x,rcond=None)[0]; r=P(R); Z=P(S0+S1); W=np.c_[Z,P(S0),P(F*B)]; W=W/np.abs(W).mean(0); n,k=W.shape; g=W.T@r/n; sc=np.abs(g).max()
    o=linprog(np.r_[-g/sc,np.zeros(n)],A_ub=np.r_[np.c_[W,-np.eye(n)],np.c_[-W,-np.eye(n)],np.r_[np.zeros(k),np.full(n,1/n)][None]],b_ub=np.r_[np.zeros(2*n),1.],bounds=[(None,None)]+[(0,None)]*(k-1+n),method='highs'); assert o.status==0
    Y=W@o.x[:k]; return 2*abs(Z@r)/np.abs(Z).sum(),(2*(Y@r)/np.abs(Y).sum() if np.abs(Y).sum()>0 else 0.)
def size():
    """unrecorded changes within a range of a times the largest monthly inflow, Proposition 2: rate_needed and month_needed, ranges below which errors are needed (variance; every month);
    sd: smallest standard deviation of the errors relative to that of the remainder, 1-sqrt(omega); sdlow: with the lower 95% limit of Var(R).
    Compatibility with Assumption 1: H, largest share of errors in Var(R) for r2=1; need, share required by the range, 1-omega; p, test of need<=H; range_A1, narrowest range that the variances allow under it (necessary, not sufficient);
    raw_range, ols_range: month-by-month range of the remainder without controls and with controls fitted by least squares; rate_uncontrolled: rate_needed if minor items are subtracted but not partialled out;
    joint: for compatible balances, largest of the lower bounds of the shares of single records in Var(R) when both assumptions hold"""
    import cvxpy as cp
    out=[]; Q=pd.read_csv('../data/quality.csv').set_index('label')
    for key in nr.calls:
        X,r,b,w,pc=data(key); n,k=X.shape; m=r**2/(r@r/n); V,nu=lrv(m-1); lo=np.exp(-td.ppf(.95,nu)*np.sqrt(V[0,0])); l=':'.join(key); C,R,F,B,S0,S1=controls(key); G=F[:,B>0].sum(1).max(); Es=patterns(b,w); v,q=upper(X,r,Es,[E[-1,-1] for E in Es]); H=min(1.,v/(r@r/n))
        d=dict(label=l,agree=Q.agree[l],comparable=Q.comparable[l]>.9,limit_VarR=lo,rate_needed=.01/np.sqrt(omega(key,.01)),month_needed=width(R,C)/G,H=H); d['range_A1']=d['rate_needed']*np.sqrt(1-H); ca=C[:,C.any(0)]; cb=ca[:,:-1] if np.std(nr.calls[key][3])>0 else ca; z1,z2=[R-c_@np.linalg.lstsq(c_,R,rcond=None)[0] for c_ in (ca,cb)]; d.update(raw_range=np.ptp(R)/G,ols_range=np.ptp(z1)/G,rate_uncontrolled=2*z2.std()/G); wz,wy=width_moments(key); d['range_Z']=wz/G; d['range_moments']=max(wy/G,wz/G); df=(n-pc)/(n-pc-k); d['rho_max'],d['stock_max'],d['stock_max_limit'],d['A12_m'],d['ratio_max'],d['gap_se']=persist_limit(X,r,b,df)
        for a in (.01,.02,.05):
            o=omega(key,a); d.update({f'sd{a}':max(0,1-np.sqrt(o)),f'sdlow{a}':max(0,1-np.sqrt(o/lo)),f'need{a}':max(0,1-o)}); y=(q-r**2)/(r@r/n)+o; Vy,nu=lrv(y); d[f'p{a}']=td.cdf(y.mean()/np.sqrt(Vy[0,0]),nu) if o<1 else 1.
            if a==.01:
                j=np.nan
                if 0<d['need0.01']<=H:
                    S=nr.problem(key); top,lmi=S[6:]; u=cp.Variable(k,nonneg=True); f=[cp.Problem(cp.Minimize(w[i]*top[i]*u[i]/(r@r/n)),[lmi(u,1.)>>0,(w*top)@u/(r@r/n)>=d['need0.01']]) for i in range(k)]; vals=[]
                    for p_ in f: p_.solve(solver='CLARABEL'); vals.append(p_.value if p_.status in ('optimal','optimal_inaccurate') else np.nan)
                    j=np.nanmax(vals); d['joint_record']=RECORDS[key][int(np.nanargmax(vals))] if j>.001 else ''
                d['joint']=j
        out.append(d)
    O=pd.DataFrame(out); O.to_csv('../results/jos_size.csv',index=False); print(O.round(3).to_string())
    for g,t in ((O,'all'),(O[O.comparable],'best rating'),(O[O.agree>.9],'agrees with the published difference'),(O[O.agree<=.9],'does not'),(O[O.label.str.startswith('oil')],'oil'),(O[O.label.str.startswith('gas')],'gas')):
        print(t,len(g),'medians',g[['rate_needed','month_needed','sd0.01','range_A1','H']].median().round(4).to_dict(),'errors needed',[(int((g[f'sd{a}']>0).sum()),int((g[f'sdlow{a}']>0).sum())) for a in (.01,.02,.05)],'month_needed>5%',int((g.month_needed>.05).sum()),'incompatible',[(int((g[f'need{a}']>g.H+1e-7).sum()),int(((g[f'need{a}']>g.H+1e-7)&(g[f'p{a}']<.05)).sum())) for a in (.01,.02,.05)],'quartiles',g.rate_needed.quantile([.25,.75]).round(4).tolist(),'oil',int(g.label.str.startswith('oil').sum()))
    print('incompatible: variance, with the sum of the stocks, with the best combination',[(int((O.range_A1>a+1e-9).sum()),int(((O.range_A1>a+1e-9)|(O.range_Z>a)).sum()),int(((O.range_A1>a+1e-9)|(O.range_moments>a)).sum())) for a in (.01,.02,.05)],'medians',O[['range_A1','range_moments']].median().round(4).tolist()); print('ratio of the eigenvalues at the chosen autocorrelation below 1.21, 1.05:',(O.ratio_max<1.21).sum(),(O.ratio_max<1.05).sum(),'A12>m',(O.A12_m>1).sum())
    print('medians of the other definitions',O[['raw_range','ols_range','month_needed','rate_needed','rate_uncontrolled']].median().round(4).to_dict(),'errors needed at 1%',int((O.rate_needed>.01).sum()),int((O.rate_uncontrolled>.01).sum()))
    ok=(O.range_A1<=.01+1e-9)&(O.range_moments<=.01); print('at 1%, no conflict with any condition:',int(ok.sum()),'need>0:',int((O['need0.01']>0)[ok].sum()),'some record above 0.1%:',int((O.joint>.001)[ok].sum()))
    print('Holm rejections',[int(np.cumprod(np.sort(O[f'p{a}'])*np.arange(len(O),0,-1)<.05).sum()) for a in (.01,.02,.05)])
    print('compatible at 1%:',(O['need0.01']<=O.H+1e-7).sum(),'of these with need>0:',O.joint.notna().sum(),'some record with a positive lower bound',(O.joint>.001).sum(),O.joint.median())
def sensitivity():
    """subsamples around known breaks, and the month with the largest remainder left out"""
    def one(key,sel):
        C,R,F,B,S0,S1=(x[sel] if i!=3 else x for i,x in enumerate(controls(key))); C=C[:,C.any(0)]; P=lambda x:x-C@np.linalg.lstsq(C,x,rcond=None)[0]; r=P(R); f=P(F); H=np.c_[S0,S1]; Z=np.c_[C,F]; H=H-Z@np.linalg.lstsq(Z,H,rcond=None)[0]; s0=P(S0); X=np.c_[s0,f]; G=F[:,B>0].sum(1).max(); e=r-X@np.linalg.lstsq(X,r,rcond=None)[0]
        return len(r),2*r.std()/G,width(R,C)/G,np.linalg.eigvalsh(H.T@H/(s0@s0))[0],1-(e@e)/(r@r),(r**2).max()/(r@r),int(np.argmax(r**2))
    ix=lambda key: pd.period_range('2002-03',periods=len(nr.calls[key][1])-1,freq='M'); out=[]
    for key,c in ((GB,'2013-01'),(AU,'2018-01')):
        h=ix(key); out+=[(':'.join(key),t,*one(key,np.asarray(s))) for t,s in (('all',h>=h[0]),('before '+c,h<pd.Period(c)),('from '+c,h>=pd.Period(c)))]
    for key in nr.calls:
        n=len(nr.calls[key][1])-1; a=one(key,np.ones(n,bool)); s=np.ones(n,bool); s[a[-1]]=False; out+=[(':'.join(key),'every month',*a),(':'.join(key),'largest month left out',*one(key,s))]
    O=pd.DataFrame(out,columns='label sample n rate_needed month_needed stock_bound R2obs peak at'.split()); O.to_csv('../results/jos_sensitivity.csv',index=False); print(O.head(6).round(4).to_string()); a,c=(O[O['sample']==t].set_index('label') for t in ('every month','largest month left out')); print('medians all',a[['rate_needed','month_needed']].median().round(4).tolist(),'without the largest month',c[['rate_needed','month_needed']].median().round(4).tolist()); z=(a.rate_needed/c.rate_needed).sort_values(); print(z.tail(8).round(2).to_dict()); print(a.loc[z.index[-4:],['rate_needed','month_needed','peak']].round(4),c.loc[z.index[-4:],['rate_needed','month_needed']].round(4))
def seltie(N=(120,240,480,1920),reps=10000,phi=.6,c=1e-4):
    """coverage when the autocorrelation is chosen again in every sample and the two residual variances of the stock are nearly equal: normal AR(1) stock, flow (S_{t+1}-S_t)/2+c S_t+noise, no errors.
    Noise variance .2: best autocorrelation .778; .023: .9499, just inside the admissible interval. one: limit from the variance that gives the bound; switch, two: see persist_limit; end: share of samples with the maximum at an end point"""
    from scipy.signal import lfilter
    import recid as rc
    G=np.array([[1,phi],[phi,1]]); a=np.array([c-.5,.5]); f=G@a; out=[]
    for v2 in (.2,.023):
        A=G-np.outer(f,f)/(a@f+v2); i=int(np.argmin(np.diag(A))); m=A[i,i]; best=A[0,1]/m; assert 0<best<.95; g=np.random.default_rng(43)
        for n in N:
            C=np.column_stack([(np.arange(n)%12==j).astype(float) for j in range(12)]+[np.arange(n)/12]); q=np.linalg.qr(C)[0]; Q=rc.ewc_basis(n); nu=rc.ewc_nu(n); h1=h2=h3=en=0; dfc=(n-13)/(n-15)
            for _ in range(reps):
                z=g.normal(size=n+1); z[1:]*=np.sqrt(1-phi**2); S=lfilter([1.],[1.,-phi],z); F=.5*(S[1:]-S[:-1])+c*S[:-1]+np.sqrt(v2)*g.normal(size=n); M=np.column_stack([S[:-1],S[1:],F]); M=M-q@(q.T@M); f_=M[:,2]; H=M[:,:2]-np.outer(f_,f_@M[:,:2])/(f_@f_); b0=M[:,0]@M[:,0]/n; B=H.T@H/n; s=np.diag(B)/b0; y=(H**2-s*M[:,[0]]**2)/b0; u=Q@(y-y.mean(0)); se=np.sqrt((u**2).sum(0)/nu/n); j=int(np.argmin(s)); r_=B[0,1]/B[j,j]; two=sw=(s*dfc+td.ppf(.975,nu)*se).min()
                if 0<r_<.95: one=s[j]*dfc+td.ppf(.95,nu)*se[j]
                else:
                    en+=1; r_=np.clip(r_,0,.95); P=np.array([[1,r_],[r_,1]]); L=np.linalg.cholesky(P); w,vv=np.linalg.eigh(np.linalg.solve(L,np.linalg.solve(L,B).T)); k=np.linalg.solve(L.T,vv[:,0]); mm=(H@k)**2/(k@P@k); v=mm.mean()/b0; yy=(mm-v*M[:,0]**2)/b0; uu=Q@(yy-yy.mean()); one=sw=v*dfc+td.ppf(.95,nu)*np.sqrt((uu@uu)/nu/n)
                h1+=one>=m; h2+=sw>=m; h3+=two>=m
            out.append((v2,best,n,reps,m,h1/reps,h2/reps,h3/reps,en/reps))
    O=pd.DataFrame(out,columns='noise best_rho n reps bound cover_one cover_switch cover_two end'.split()); O.to_csv('../results/jos_sim_selected.csv',index=False); print(O.round(4).to_string())
def sim4(i,key,reps=1000):
    """coverage of the limit with chosen autocorrelation at the length of the balance, resampled residuals"""
    g=np.random.default_rng([26,i]); P=Pop(key); n=len(nr.calls[key][1])-1; Xt,rt=P.D; k=P.k; T=persist(Xt,rt,P.b)[1].mean(); c=d=0
    for _ in range(reps): X,r,p=P.draw(g,n,True); df=(n-p)/(n-p-k); c+=persist_limit(X,r,P.b,df,switch=True)[2]>=min(1.,T); d+=persist_limit(X,r,P.b,df)[2]>=min(1.,T)
    return ':'.join(key),n,T,c/reps,d/reps
def selected():
    from multiprocessing import Pool
    with Pool(2) as p: O=pd.DataFrame(p.starmap(sim4,list(enumerate(nr.calls)),chunksize=1),columns='label n bound cover_switch cover_two'.split())
    O.to_csv('../results/jos_sim_selected44.csv',index=False); print(O.round(3).to_string()); print(O[['cover_switch','cover_two']].quantile([0,.1,.5]))
def neartie(N=(120,240,480,1920),reps=10000,phi=.251):
    """coverage of the upper limit of the stock bound when the two smallest eigenvalues are close: normal AR(1) stock, one flow .4(S_t+S_{t+1})+noise, no errors"""
    from scipy.signal import lfilter
    import recid as rc
    ev=sorted((1-phi,1+phi-2*(.4*(1+phi))**2/(.32*(1+phi)+.6))); g=np.random.default_rng(41); out=[]
    for n in N:
        C=np.column_stack([(np.arange(n)%12==j).astype(float) for j in range(12)]+[np.arange(n)/12]); q=np.linalg.qr(C)[0]; Q=rc.ewc_basis(n); nu=rc.ewc_nu(n); cr=td.ppf(.95,nu); h=0
        for _ in range(reps):
            z=g.normal(size=n+1); z[1:]*=np.sqrt(1-phi**2); S=lfilter([1.],[1.,-phi],z); F=.4*(S[:-1]+S[1:])+np.sqrt(.6)*g.normal(size=n); M=np.column_stack([S[:-1],S[1:],F]); M=M-q@(q.T@M); f=M[:,2]; E=M[:,:2]-np.outer(f,f@M[:,:2])/(f@f); w,v=np.linalg.eigh(E.T@E); m=(E@v[:,0])**2; b0=M[:,0]@M[:,0]/n; s=m.mean()/b0; y=(m-s*M[:,0]**2)/b0; u=Q@(y-y.mean()); h+=min(1.,s*(n-13)/(n-15)+cr*np.sqrt((u@u)/nu/n))>=ev[0]
        out.append((n,reps,ev[0],ev[1],h/reps))
    O=pd.DataFrame(out,columns='n reps smallest second cover'.split()); O.to_csv('../results/jos_sim_neartie.csv',index=False); print(O.round(4).to_string())
def balances():
    """for each balance: autocorrelation, size of the remainder, loss rate needed if records were error-free, gain from leads and lags"""
    out=[]; lg=[]
    for key,(S,F,B,ine,tg,mo) in nr.calls.items():
        X,r,B,S0,F0,R0=raw(key); n,k=X.shape; T=len(F); t=np.arange(1,T-1); rho=[np.corrcoef(X[1:,j],X[:-1,j])[0,1] for j in range(k)]; p=13+(np.std(ine)>0)
        c=np.linalg.lstsq(X,r,rcond=None)[0]; ev=((X@c)**2).mean(); R2=ev/(r@r/n); u=np.median(np.abs(R0))
        out.append((':'.join(key),n,rho[0],np.median(rho[1:]),np.corrcoef(r[1:],r[:-1])[0,1],r.std()/F0.sum(1).mean()*2,(np.abs(R0)<=1).mean(),u,R0.mean()/F0.sum(1).mean()*2,R2))
        det=np.column_stack([np.ones(T)]+[(mo==j).astype(float) for j in range(2,13)]+[np.arange(T)/12])[t]; det=np.c_[det,ine[t]] if np.std(ine)>0 else det; P=lambda x: x-det@np.linalg.lstsq(det,x,rcond=None)[0]; m=len(t)
        for j in range(k):
            Fs=[P(F[t+d]) for d in (-1,0,1)]; Ss=np.column_stack([P(S[t+d]) for d in (-1,0,1)])
            if j: base=np.c_[np.delete(Fs[1],j-1,1),Ss[:,1:]]; ext=np.c_[tuple(np.delete(f,j-1,1) for f in Fs)+(Ss,)]; Y=Fs[1][:,j-1:j]; g=[]
            else: base=Fs[1]; ext=np.c_[Fs[0],Fs[1]]; g=[]
            for Z,Y in ((base,Fs[1][:,j-1:j] if j else Ss[:,1:]),(ext,Fs[1][:,j-1:j] if j else Ss)): e=Y-Z@np.linalg.lstsq(Z,Y,rcond=None)[0]; g.append(np.linalg.eigvalsh(e.T@e)[0]/(m-p-Z.shape[1]-(Y.shape[1]-1)))
            tot=(Fs[1][:,j-1] if j else Ss[:,1]); tot=tot@tot/(m-p); lg.append((':'.join(key),j,g[0]/tot,g[1]/tot))
    O=pd.DataFrame(out,columns='label n rho_stock rho_flow rho_R sdR_flow R_le_1unit medianabsR meanR_flow R2obs'.split()); G=pd.DataFrame(lg,columns='label j one_month leads_lags'.split()); O.to_csv('../results/jos_balances.csv',index=False); G.to_csv('../results/jos_leads.csv',index=False); print(O.round(3).to_string()); print(O.iloc[:,1:].median().round(3).to_dict()); q=pd.read_csv('../data/quality.csv').set_index('label'); print('agreement with the JODI difference in more than 90% of months',(q.agree>.9).sum(),'best rating',(q.comparable>.9).sum(),'remainder within one unit in 10% of months',(O.R_le_1unit>=.1).sum()); print('leads and lags: medians flows',G[G.j>0][['one_month','leads_lags']].median().round(3).tolist(),'stocks',G[G.j==0][['one_month','leads_lags']].median().round(3).tolist(),'all',G[['one_month','leads_lags']].median().round(3).tolist(),'cut by >10%',(G.leads_lags<.9*G.one_month).mean().round(3))
    b=pd.read_csv('../results/note_bounds.csv').merge(O[['label','R_le_1unit','sdR_flow']],on='label'); b['rb']=b.remainder.clip(upper=1); c=b[b.remainder<=.1]; print('records with remainder bound<=.1',len(c),'ratio',(c.regression/c.rb).median(),'balances',c.label.nunique()); print(b[['regression']].median(),'without balances with many remainders within one unit',b[b.R_le_1unit<.1].regression.median(),(b.R_le_1unit<.1).sum())
# ---- losses: with error-free records the unrecorded change has exactly the coefficients of the regression of the remainder on the records
def ols(X,r,p):
    """coefficients and their covariance (cosine transforms), scaled for degrees of freedom"""
    n,k=X.shape; M=np.linalg.inv(X.T@X/n); a=M@(X.T@r)/n; e=r-X@a; V,nu=lrv(X*e[:,None]); return a,M@V@M*(n-p)/(n-p-k),nu
def box(a,V,nu,lo,hi):
    """p value of the hypothesis that all coefficients lie in [lo,hi]: smallest two-sided p value of the distance to the interval times the number of coefficients (Bonferroni)"""
    d=np.maximum(np.maximum(lo-a,a-hi),0.)/np.sqrt(np.diag(V)); return min(1.,len(a)*2*td.sf(d.max(),nu)) if d.max()>0 else 1.
def losses():
    out=[]; co=[]
    qf=pd.read_csv('../data/quality.csv').set_index('label').comparable
    for key in nr.calls:
        brk=[None]
        if key==GB: ix=pd.period_range('2002-02',periods=len(nr.calls[key][1]),freq='M'); brk.append(int(np.where(ix==pd.Period('2013-01'))[0][0]))
        for br in brk:
            X,r,b,w,p=data(key,br); n,k=X.shape; Xr,rr,B,*_=raw(key); D=rr.std()/Xr.std(0) if br is None else None
            if br is not None: S,F,B,ine,tg,mo=nr.calls[key]; bb=b/np.r_[1.,B]; D=1/bb                        # b=(1,B)*sd(X)/sd(R)
            a,V,nu=ols(X,r,p); a=a*D; V=V*np.outer(D,D); inf=np.inf; f=lambda st,fl: box(a,V,nu,np.r_[st[0],np.full(k-1,-fl)],np.r_[st[1],np.zeros(k-1)])
            sg=np.r_[1.,B]*a; l=':'.join(key)+(' break' if br is not None else ''); se=np.sqrt(np.diag(V)); out.append((l,qf[':'.join(key)]>.9,n,k,nu,f((-.01,0.),.01),f((-.05,0.),.05),f((-1.,0.),1.),f((-inf,inf),1.),f((-inf,inf),.05),a[0],a[0]/se[0],np.abs(a[1:]).max(),(a[1:]<=0).all(),(sg<0).all(),(a[1:]>2*se[1:]).any(),np.linalg.cond(np.corrcoef(Xr.T))))
            if key in (GB,FR,AU):
                for j in range(k): co.append((l,NAMES[j],a[j],se[j]))
    O=pd.DataFrame(out,columns='label comparable n k nu p01 p05 p_any p_any_stockfree p05_stockfree a_stock t_stock max_flow all_loss_sign error_sign positive_flow cond'.split()); C=pd.DataFrame(co,columns='label record coef se'.split()); O.to_csv('../results/jos_losses.csv',index=False); C.to_csv('../results/jos_coefficients.csv',index=False); print(O.round(3).to_string()); print(C.round(3).to_string())
    A=O[~O.label.str.contains('break')]
    g=np.random.default_rng(31); W=[]
    for key in nr.calls:                                               # circular shifts of the remainder by at least 24 months: no relation to the records of the same month, serial correlation kept
        X,r,b,w,p=data(key); n=len(r); M=np.linalg.pinv(X); sh=np.arange(24,n-23); W.append(np.array([((b/np.abs(b))*(M@np.roll(r,h))<0).all() for h in sh]))
    e=np.array([x.mean() for x in W]); sim=np.array([sum(x[g.integers(len(x))] for x in W) for _ in range(20000)]); print('error signs by chance: expected',e.sum().round(1),'largest of 20000 draws',sim.max(),'95% quantile',np.quantile(sim,.95),'best rating',e[A.comparable.values].sum().round(1))
    for g,t in ((A,'all'),(A[A.comparable],'best rating'),(A[A.label.str.startswith('oil')],'oil'),(A[A.label.str.startswith('gas')],'gas')): print(t,len(g),{c:int((g[c]<.05).sum()) for c in 'p01 p05 p_any p_any_stockfree p05_stockfree'.split()},'loss signs',g.all_loss_sign.sum(),'error signs',g.error_sign.sum(),'both',int((g.error_sign&(g.p_any<.05)).sum()),'negative stock coefficient',(g.a_stock<0).sum(),'median largest flow coefficient',g.max_flow.median().round(3),'some flow coefficient above 2 se',g.positive_flow.sum())
# ---- simulation: first-order vector autoregression of (S_t,F_t,error-free item) fitted to each balance, so that next month's opening stock is this month's closing stock
class Pop:
    def __init__(s,key,rmax=.98):
        S,F,B,ine,tg,mo=nr.calls[key]; T=len(F); s.det=np.column_stack([np.ones(T)]+[(mo==j).astype(float) for j in range(2,13)]+[np.arange(T)/12]); P=lambda x: x-s.det@np.linalg.lstsq(s.det,x,rcond=None)[0]; s.o=np.std(ine)>0
        Y=P(np.c_[S[:-1],F,ine] if s.o else np.c_[S[:-1],F]); sc=Y.std(0); Y=Y/sc; A=np.linalg.lstsq(Y[:-1],Y[1:],rcond=None)[0].T; e=Y[1:]-Y[:-1]@A.T; rr=np.abs(np.linalg.eigvals(A)).max(); s.capped=rr>rmax; A=A*min(1,rmax/rr)
        s.A,s.Om,s.B,s.sc=A,e.T@e/len(e),B,sc; s.e=e-e.mean(0); s.e=s.e@np.linalg.inv(np.linalg.cholesky(s.e.T@s.e/len(e))).T@np.linalg.cholesky(s.Om).T; G=solve_discrete_lyapunov(A,s.Om); k=1+len(B); s.k=k; a=A[0]*sc[0]/sc/1.; a=np.r_[a]; c=np.r_[sc[0],sc[1:k]*B,sc[k:]]        # R_t=S_{t+1}-S_t-B'F_t-O_t in scaled variables
        l=A[0]*sc[0]-c; m=len(A); s.C=np.linalg.cholesky(s.Om); J=np.zeros((m+1,m+1)); J[:m,:m]=G; J[m,:m]=J[:m,m]=G@l; J[m,m]=l@G@l+s.Om[0,0]*sc[0]**2
        if s.o: J=J-np.outer(J[:,k],J[k])/J[k,k]; J=np.delete(np.delete(J,k,0),k,1)
        q=np.sqrt(J[-1,-1]); d=np.r_[np.sqrt(np.diag(J)[:-1]),q]; s.O=J/np.outer(d,d); s.scale=d; s.b=np.r_[1.,B]*sc[:k]*d[:-1]/q; s.w=np.r_[2*s.b[0]**2,s.b[1:]**2]
        L=np.linalg.cholesky(s.O); D=np.sqrt(k+1)*L.T; s.D=D[:,:k],D[:,k]; s.R2=1-1/(np.linalg.inv(s.O)[k,k]); s.a=np.linalg.solve(s.O[:k,:k],s.O[:k,k])
        s.start=np.linalg.cholesky(G+1e-10*np.eye(m))
    def draw(s,g,n,boot=False):
        """n months, with constant, month indicators, trend (and the error-free item) partialled out as in the data; returns X, R in the scale of the true standard deviations"""
        m=len(s.A); y=np.empty((n+1,m)); y[0]=s.start@g.normal(size=m); E=s.e[g.integers(len(s.e),size=n)] if boot else g.normal(size=(n,m))@s.C.T; At=s.A.T
        for t in range(n): y[t+1]=y[t]@At+E[t]
        Z=y*s.sc; k=s.k; R=Z[1:,0]-Z[:-1,0]-Z[:-1,1:k]@s.B-(Z[:-1,k] if s.o else 0.); t=np.arange(n); C=np.column_stack([np.ones(n)]+[(t%12==j).astype(float) for j in range(1,12)]+[t/12]+([Z[:-1,k]] if s.o else [])); Y=np.c_[y[:-1,:k],R]; Y=Y-C@np.linalg.lstsq(C,Y,rcond=None)[0]; Y=Y/s.scale; return Y[:,:-1],Y[:,-1],C.shape[1]
def rmin(D,Es):
    lo,hi=0.,1.
    for _ in range(12): mid=(lo+hi)/2; v,m=upper(*D,Es,np.eye(len(Es))[0],mid); ok=m is not None; lo,hi=(lo,mid) if ok else (mid,hi)
    return hi
def sim1(i,key,boot=False,N=(60,120,240,480),reps=200):
    g=np.random.default_rng([24 if boot else 21,i]); P=Pop(key); k=P.k; tr=[reg(*P.D,P.b,j).mean() for j in range(k)]; res=[]
    for n in N:
        for _ in range(reps):
            X,r,p=P.draw(g,n,boot); df=(n-p)/(n-p-k); m=r**2/(r@r/n); Vr,nu=lrv(m-1); lv=(r@r/n)*np.exp(-td.ppf(.95,nu)*np.sqrt(Vr[0,0]))<=1.; ah,Vh,nh=ols(X,r,p); wa=box(ah,Vh,nh,P.a,P.a)<.05; R=1-((r-X@np.linalg.lstsq(X,r,rcond=None)[0])**2).sum()/(r@r)
            for j in range(k): s,u=limit(reg(X,r,P.b,j),X[:,j]**2,True,df); res.append((':'.join(key),n,j,tr[j],s/tr[j],u/tr[j],u>=tr[j],R-P.R2,1-(1-R)*df-P.R2,lv,wa))
    return pd.DataFrame(res,columns='label n j true ratio uratio cover dR2 dadj varR coef'.split())
def sim2(i,key,q,N=(60,120,240,480),reps=300):
    """accuracy at a limit; q=None: at the true R2obs, where the smallest share of errors is zero"""
    g=np.random.default_rng([22,i]); P=Pop(key); k=P.k; Es=patterns(P.b,P.w); I=np.eye(k); z=q is None; q=P.R2+1e-9 if z else q; tr=[upper(*P.D,Es,I[j],q)[0] for j in range(k)]; t0=smallest(*P.D,Es,q)[0]; rm=rmin(P.D,Es); res=[]
    for n in N:
        for h in range(reps):
            X,r,p=P.draw(g,n); df=(n-p)/(n-p-k)
            for j in [-1]+list(range(k)):
                T=t0 if j<0 else tr[j]; v,m=smallest(X,r,Es,q) if j<0 else upper(X,r,Es,I[j],q)
                if m is None: res.append((':'.join(key),z,q,rm,P.R2,n,h,j,T,np.nan,np.nan,np.nan)); continue
                s,u=limit(m,r**2 if j<0 else X[:,j]**2,j>=0,df); res.append((':'.join(key),z,q,rm,P.R2,n,h,j,T,s,u,float(u>=T-1e-9 if j>=0 else u<=T+1e-6)))
    return pd.DataFrame(res,columns='label zero r2 rmin R2obs n h j true est limit cover'.split())
def sim3(i,key,boot=False,reps=400):
    """rejection rates of the tests at the length of the balance"""
    g=np.random.default_rng([25 if boot else 23,i]); P=Pop(key); k=P.k; Es=patterns(P.b,P.w); rm=rmin(P.D,Es); n=len(nr.calls[key][1])-1; a=[]; tg=[E[-1,-1] for E in Es]; o0=1-min(1.,upper(*P.D,Es,tg)[0])
    for _ in range(reps):
        X,r,p=P.draw(g,n,boot); df=(n-p)/(n-p-k); q=P.R2; ah,Vh,nh=ols(X,r,p); wa=box(ah,Vh,nh,P.a,P.a)<.05; qh=upper(X,r,Es,tg)[1]; y=qh-r**2+o0; Vy,ny=lrv(y); cj=td.cdf(y.mean()/np.sqrt(Vy[0,0]),ny)<.05; v,m=smallest(X,r,Es,q); lo=np.nan if m is None else limit(m,r**2,False)[1]>1e-4; v2,m2=smallest(X,r,Es,q/2); lo2=np.nan if m2 is None else limit(m2,r**2,False)[1]>1e-4
        a.append((R2test(X,r,q)<.05,R2test(X,r,q,df)<.05,lo,R2split(X,r,q)<.05,R2test(X,r,q/2,df)<.05,lo2,R2split(X,r,q/2)<.05,empty_test(X,r,P.b,P.w,rm)<.05 if rm>.001 else np.nan,empty_test(X,r,P.b,P.w,rm/3)<.05 if rm>.001 else np.nan,wa,cj))
    return (':'.join(key),n,P.capped,P.R2,rm,*np.nanmean(np.array(a,float),0))
def sim():
    from multiprocessing import Pool
    keys=list(enumerate(nr.calls)); CO='label n capped R2obs r2min delta_true deltaadj_true lower_true split_true deltaadj_false lower_false split_false empty_true empty_false coef_true conflict_true'.split()
    with Pool(2) as p: A=pd.concat(p.starmap(sim1,keys,chunksize=1)); A2=pd.concat(p.starmap(sim1,[(i,k,True) for i,k in keys],chunksize=1)); B=pd.concat(p.starmap(sim2,[(0,GB,.25),(1,GB,.05),(2,FR,.25),(3,AU,.75),(4,GB,None),(5,FR,None),(6,AU,None)],chunksize=1)); M=pd.concat([pd.DataFrame(p.starmap(sim3,[(i,k,bt) for i,k in keys],chunksize=1),columns=CO).assign(design=ds) for bt,ds in ((False,'normal'),(True,'resampled'))]); T3=pd.concat(p.starmap(sim1,[(i,k,True,(len(nr.calls[k][1])-1,),1000) for i,k in keys if k in (GB,FR,AU)],chunksize=1))
    a=pd.concat([A.assign(design='normal'),A2.assign(design='resampled')]).groupby(['design','label','j','n']).agg(true=('true','first'),median=('ratio','median'),p5=('ratio',lambda x:x.quantile(.05)),p95=('ratio',lambda x:x.quantile(.95)),umed=('uratio','median'),cover=('cover','mean'),dR2=('dR2','mean'),dadj=('dadj','mean'),varR=('varR','mean'),coef=('coef','mean')).reset_index(); a.to_csv('../results/jos_sim_bounds.csv',index=False); print(a.groupby(['design','n'])[['median','p5','p95','umed','cover']].quantile([.1,.5,.9]).round(3).to_string()); print(a.groupby(['design','n']).cover.min()); print(a[a.j==0].groupby(['design','n'])[['dR2','dadj','varR','coef']].quantile([.1,.5,.9]).round(3).to_string())
    B['ok']=B.est.notna().groupby([B.label,B.zero,B.r2,B.n,B.h]).transform('all'); e=B[B.j==0].groupby(['label','zero','r2','n']).ok.mean().rename('nonempty').reset_index(); b=B[B.ok].groupby(['label','zero','r2','rmin','R2obs','n','j']).agg(true=('true','first'),mean=('est','mean'),median=('est','median'),p5=('est',lambda x:x.quantile(.05)),p95=('est',lambda x:x.quantile(.95)),limit=('limit','median'),cover=('cover','mean')).reset_index().merge(e); b.to_csv('../results/jos_sim_limits.csv',index=False); print(b[(b.j<0)|~b.zero].round(3).to_string())
    T3=T3.groupby(['label','n','j']).cover.mean().reset_index(); T3.to_csv('../results/jos_sim_three.csv',index=False); print(T3.to_string())
    M.to_csv('../results/jos_sim_tests.csv',index=False); print(M.round(3).to_string()); print(M.drop(columns=['label','n','capped']).groupby('design').quantile([0,.25,.5,.75,1]).round(3).to_string())
if __name__=='__main__':
    a=sys.argv[1] if len(sys.argv)>1 else 'all'; quick=a=='quick'; a='all' if quick else a
    if a in('cases','all'): cases()
    if a in('balances','all'): balances(); losses(); size(); sensitivity()
    if a in('sim','all') and not quick: sim(); neartie(); seltie(); selected()
