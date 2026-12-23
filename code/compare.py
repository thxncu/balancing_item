"""Compares the files in ../results with the results of the paper in ../reference. A missing file counts as a difference, except the simulations after a quick run."""
import sys, numpy as np, pandas as pd
bad=0
for f in ('note_bounds','note_r2','note_r2_uk','note_inference','jos_cases','jos_cases_limits','jos_dependence','jos_size','jos_balances','jos_leads','jos_losses','jos_coefficients','jos_sim_bounds','jos_sim_limits','jos_sim_tests','jos_sim_three','jos_sim_neartie','jos_sim_selected','jos_sim_selected44','jos_sensitivity'):
    try: a=pd.read_csv(f'../results/{f}.csv')
    except FileNotFoundError: miss=not('quick' in sys.argv and 'sim' in f); bad+=miss; print(f"{f}: {'MISSING' if miss else 'not computed in a quick run'}"); continue
    b=pd.read_csv(f'../reference/{f}.csv'); same=list(a.columns)==list(b.columns) and len(a)==len(b); num=b.select_dtypes('number').columns; oth=[z for z in b.columns if z not in num]; tol=.03 if 'sim' in f else 1e-3
    d=float(np.nanmax(np.abs(a[num]-b[num]).to_numpy()/np.maximum(1,np.abs(b[num].to_numpy())))) if same else np.inf; same=same and (a[num].isna().values==b[num].isna().values).all() and d<=tol and all((a[z].fillna('').astype(str)==b[z].fillna('').astype(str)).all() for z in oth); bad+=not same; print(f"{f}: {'agrees' if same else 'DIFFERS'} (largest difference {d:.1e}, tolerance {tol})")
sys.exit(bad>0)
