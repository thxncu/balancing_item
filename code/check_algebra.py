"""Numerical check of Propositions 1 and 3 on random problems."""
import numpy as np
g=np.random.default_rng(20261222); bad=dict(bound=0,order=0,truth=0,set=0,reach=0,point=0,rho=0,lmi=0,convex=0,zero=0); inside=0; n=4000
for _ in range(n):
    m=g.integers(1,5); B=g.choice([-1,1],m)*g.uniform(.3,2,m); k=m+1
    A=g.normal(size=(k+1,k+1)); W=A@A.T+.05*np.eye(k+1)                      # Var(S*,F*,U)
    v=g.exponential(1,k)*g.uniform(0,2)*(g.random(k)<.8); w=np.r_[2.,B**2]
    L=np.eye(k+1); L[k]=np.r_[1.,B,1.]                                       # (S*,F*,U) -> (S*,F*,S*_next)
    V=L@W@L.T+np.diag(np.r_[v,v[0]]); Vi=np.linalg.inv(V); a=np.r_[-1.,-B,1.]; vr=a@V@a
    bd=np.r_[1/np.linalg.eigvalsh(Vi[np.ix_([0,k],[0,k])])[-1],1/np.diag(Vi)[1:k]]
    bad['bound']+=(v>bd*(1+1e-9)).any(); bad['order']+=(bd>vr/w*(1+1e-9)).any()
    X=V[:k,:k]; c=V[:k]@a; b=np.r_[1.,B]
    def cond(z,r2):
        N=X-np.diag(z); de=c+b*z; ta=vr-w@z
        return np.linalg.eigvalsh(N)[0]>0 and ta>=0 and de@np.linalg.solve(N,de)<=r2*ta+1e-9
    r2=W[:k,k]@np.linalg.solve(W[:k,:k],W[:k,k])/W[k,k]; bad['truth']+=not cond(v,min(1,r2*(1+1e-8)))
    z=bd*g.uniform(0,1.1,k)*g.uniform(0,1); e=np.linalg.eigvalsh(V-np.diag(np.r_[z,z[0]]))[0]
    if abs(e)>1e-7: bad['set']+=cond(z,1.)!=(e>0); inside+=e>0
    for j in range(k):
        z=np.zeros(k); z[j]=bd[j]; bad['reach']+=not(cond(z*(1-1e-6),1.) and not cond(z*(1+1e-6),1.))
    q=g.random(); mat=lambda z,q: np.block([[X-np.diag(z),(c+b*z)[:,None]],[(c+b*z)[None],np.array([[q*(vr-w@z)]])]]); z=bd*g.uniform(0,1.1,k)*g.uniform(0,1); e=np.linalg.eigvalsh(mat(z,q))[0]
    if abs(e)>1e-7: bad['lmi']+=cond(z,q)!=(e>0)                             # (4) as a matrix inequality
    q=min(1,r2*1.0001+.001); y=[u for u in (bd*g.uniform(0,1,(30,k))*g.uniform(0,1,(30,1))) if cond(u,q)]+[v]
    for _ in range(10): i,j=g.integers(len(y),size=2); h=g.random(); bad['convex']+=not cond(h*y[i]+(1-h)*y[j],q+1e-9)
    R2=c@np.linalg.solve(X,c)/vr; bad['zero']+=not cond(np.zeros(k),min(1,R2*1.0001)); bad['zero']+=bool(cond(np.zeros(k),R2*.999-1e-6))
    W0=W.copy(); W0[:k,k]=W0[k,:k]=0; V0=L@W0@L.T+np.diag(np.r_[v,v[0]]); bad['point']+=not np.allclose(-(V0[:k]@a)/b,v)
    rho=g.uniform(-.9,.9); V1=V.copy(); V1[0,k]+=rho*v[0]; V1[k,0]+=rho*v[0]; bad['rho']+=(v[0]>a@V1@a/(2*(1-rho))*(1+1e-9)) or (v[1:]>1/np.diag(np.linalg.inv(V1))[1:k]*(1+1e-9)).any()
print('random problems',n,'candidate points inside the set',int(inside),'violations',{q:int(x) for q,x in bad.items()})
