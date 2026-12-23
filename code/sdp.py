"""Bounds as means of quadratic forms (Proposition 4): the dual semidefinite programmes, solved with Clarabel.
D_t=(X_t,R_t) has second-moment matrix O. An error of record i with unit variance changes O by the matrix E_i. Admissible error variances v satisfy
  O_q-sum v_i E_i,q psd, where the last diagonal element is multiplied by q, and O_kk-sum v_i E_i,kk>=0.
upper(): least upper bound of sum target_i v_i.  smallest(): smallest share of errors in Var(R).  Each returns (value, series) with value = mean(series)."""
import sys, numpy as np, clarabel
from scipy import sparse as sp
s2=np.sqrt(2.)
def idx(m): i=[(a,b) for b in range(m) for a in range(b+1)]; return np.array(i).T
def svec(A): i,j=idx(len(A)); return A[i,j]*np.where(i==j,1.,s2)
def smat(x,m): i,j=idx(m); A=np.zeros((m,m)); A[i,j]=x/np.where(i==j,1.,s2); return A+A.T-np.diag(np.diag(A))
def patterns(b,w,rho=0.):
    """E_i for the stock (error autocorrelation rho) and the flows; b, w as returned by inference.data"""
    k=len(b); Es=[]
    for i in range(k):
        E=np.zeros((k+1,k+1)); f=1-rho if i==0 else 1.; E[i,i]=1; E[i,k]=E[k,i]=-f*b[i]; E[k,k]=f*w[i]; Es.append(E)
    return Es
def corner(A,c): A=A.copy(); A[-1,-1]=c; return A
def solve(c,A,h,m,nblock,norm=None):
    """min c'x s.t. Ax>=h; x=(svec of nblock psd matrices, nonnegative numbers)"""
    d=m*(m+1)//2; N=len(c); I=sp.identity(N,format='csc'); rows=[-sp.csc_matrix(A)]; b=[-h]; cones=[clarabel.NonnegativeConeT(len(h))]; r=N-d*nblock
    if r: rows.append(-I[d*nblock:]); b.append(np.zeros(r)); cones.append(clarabel.NonnegativeConeT(r))
    for i in range(nblock): rows.append(-I[d*i:d*(i+1)]); b.append(np.zeros(d)); cones.append(clarabel.PSDTriangleConeT(m))
    if norm is not None: rows.append(sp.vstack([sp.csc_matrix(norm[None]),-I[:d]])); b.append(np.r_[1.,np.zeros(d)]); cones.append(clarabel.SecondOrderConeT(d+1))
    st=clarabel.DefaultSettings(); st.verbose=False; s=clarabel.DefaultSolver(sp.csc_matrix((N,N)),c,sp.vstack(rows,format='csc'),np.concatenate(b),cones,st).solve()
    z=str(s.status)
    if z in ('Solved','AlmostSolved'): return np.array(s.x)
    if 'Infeasible' not in z: print('solver ended with neither a solution nor a certificate of infeasibility:',z,file=sys.stderr)
    return None
def program(X,r,Es,h,q=1.):
    n,k=X.shape; D=np.c_[X,r]; O=D.T@D/n; Li=np.linalg.inv(np.linalg.cholesky(O)); T=lambda A: svec(Li@A@Li.T); m=k+1
    c=np.r_[T(corner(O,q*O[k,k])),O[k,k]]; A=np.array([np.r_[T(corner(E,q*E[k,k])),E[k,k]] for E in Es]); x=solve(c,A,np.asarray(h,float),m,1)
    if x is None: return np.nan,None
    d=m*(m+1)//2; Z=Li.T@smat(x[:d],m)@Li; f=np.einsum('ti,ij,tj->t',X,Z[:k,:k],X)+2*r*(X@Z[:k,k])+(q*Z[k,k]+x[-1])*r**2; return f.mean(),f
def upper(X,r,Es,target,q=1.):
    v,f=program(X,r,Es,target,q); return (np.nan,None) if f is None or v<-1e-7 else (v,f)
def smallest(X,r,Es,q=1.):
    v,f=program(X,r,Es,[-E[-1,-1] for E in Es],q); return (np.nan,None) if f is None else (-v,-f)
def certificate(X,r,Es,q):
    """weights with g_i>=0 for which the mean of Q_t is most negative relative to a norm; returns the function that gives Q_t in another sample, and the mean"""
    n,k=X.shape; D=np.c_[X,r]; O=D.T@D/n; Li=np.linalg.inv(np.linalg.cholesky(O)); T=lambda A: svec(Li@A@Li.T); m=k+1; d=m*(m+1)//2
    c=np.r_[T(corner(O,q*O[k,k])),O[k,k]]; x=solve(c,np.array([np.r_[T(corner(E,q*E[k,k])),E[k,k]] for E in Es]),np.zeros(k),m,1,np.r_[np.zeros(d),O[k,k]])
    if x is None: return None,0.
    Z=Li.T@smat(x[:d],m)@Li; return (lambda X,r: np.einsum('ti,ij,tj->t',X,Z[:k,:k],X)+2*r*(X@Z[:k,k])+(q*Z[k,k]+x[-1])*r**2),c@x
