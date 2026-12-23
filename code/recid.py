"""Cosine transforms for variances that allow for serial correlation (Lazarus et al., 2018)."""
import numpy as np
def ewc_nu(n): return max(2,int(np.floor(0.4*n**(2/3))))
def ewc_basis(n):
    nu=ewc_nu(n); t=(np.arange(1,n+1)-.5)/n
    return np.sqrt(2./n)*np.cos(np.pi*np.arange(1,nu+1)[:,None]*t)      # nu x n
