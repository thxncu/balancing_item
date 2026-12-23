"""Reads ../data/balances.csv into calls[(commodity, area)] = (S, F, B, other, target, month).
S has one element more than F has rows: S[t] is the stock at the start of the month of row t. target: column of the larger trade flow (not used in the results)."""
import numpy as np, pandas as pd
NAMES={}                                                        # NAMES[(commodity, area)]: the stock and the flows that vary, in the order of the columns of F
SIGN=dict(production=1.,imports=1.,exports=-1.,use=-1.); calls={}
for (c,a),x in pd.read_csv('../data/balances.csv',keep_default_na=False,na_values=[''],float_precision='round_trip').groupby(['commodity','area'],sort=False):
    nm=[k for k in SIGN if x[k].iloc[1:].notna().all()]; y=x.iloc[1:]; im,ex=[y[k].mean() if k in nm else 0. for k in ('imports','exports')]
    NAMES[c,a]=['Stock']+[dict(production='Production',imports='Imports',exports='Exports',use='Refinery intake' if c=='oil' else 'Total demand')[k] for k in nm]
    calls[c,a]=(x.closing_stock.to_numpy(float),y[nm].to_numpy(float),np.array([SIGN[k] for k in nm]),y.other.to_numpy(float),nm.index('imports' if im>=ex else 'exports'),y.month.str[5:7].astype(int).to_numpy())
