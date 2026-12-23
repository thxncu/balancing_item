"""Step 0 (optional): builds ../data/balances.csv from the public JODI files in ../raw. See README.md for the files.
Selection: one balance per country; stock and flows reported without a gap for at least 120 months; remainder exactly zero in at most 10% of the months;
country notes do not say that an item was derived; the United States is left out."""
import io, zipfile, numpy as np, pandas as pd
RAW='../raw/'; B4=np.array([1.,1.,-1.,-1.]); DERIVED={'PH'}      # Philippines, crude oil: the country note says that the stock change is calculated as a residual
NAMES=['production','imports','exports','use']; rows=[]; sel=[]
def longest(ok):
    b=c=0; e=-1
    for i,v in enumerate(ok):
        c=c+1 if v else 0
        if c>b: b,e=c,i
    return e-b+1,e,b
def add(db,a,unit,x,q,zero=None):
    """x: gap-free run with closing stock CL, flows q[1:] and the error-free net inflow O"""
    S=x.CL.values.astype(float); F=x[q[1:]].values.astype(float); O=x.O.values.astype(float); R=np.diff(S)-F[1:]@B4-O[1:]
    if np.std(S)==0: return 'stock constant or zero'
    if (float((np.abs(R)<=1e-9).mean()) if zero is None else zero)>.10: return 'remainder zero'
    vary=np.std(F[1:],axis=0)>0
    if not vary[1 if F[:,1].mean()>=F[:,2].mean() else 2]: return 'no variation in trade'
    for i,m in enumerate(x.index): rows.append([db,a,unit,m,S[i]]+[F[i,j] if vary[j] and i else np.nan for j in range(4)]+[O[i] if i else np.nan])
    return 'selected'
def gas():
    z=zipfile.ZipFile(RAW+'GAS_world_NewFormat.zip'); g=pd.read_csv(z.open([n for n in z.namelist() if n.endswith('.csv')][0]),keep_default_na=False,na_values=['']); g['OBS_VALUE']=pd.to_numeric(g.OBS_VALUE,errors='coerce')
    W=g[g.UNIT_MEASURE=='M3'].pivot(index=['REF_AREA','TIME_PERIOD'],columns='FLOW_BREAKDOWN',values='OBS_VALUE'); ix=pd.period_range('2009-01','2026-11',freq='M').astype(str); q=['CLOSTLV','INDPROD','TOTIMPSB','TOTEXPSB','TOTDEMO']
    for a in sorted(g.REF_AREA.astype(str).unique()):
        if a=='US' or a not in W.index.get_level_values(0): sel.append(('gas',a,0,'excluded, analysed before' if a=='US' else 'no data in this unit')); continue
        x=W.loc[a].reindex(ix); x=x.assign(CL=x.CLOSTLV,O=x.OSOURCES.fillna(0)); s,e,b=longest(x[q].notna().all(axis=1).values); sel.append(('gas',a,b,'run shorter than 120 months' if b<120 else add('gas',a,'M3',x.iloc[s:e+1],q)))
def oil():
    z=zipfile.ZipFile(RAW+'jodi-oil.zip'); L=[]; w=None; unit={}
    for i in z.infolist():
        if i.filename.endswith('.csv'): d=pd.read_csv(z.open(i),dtype=str,keep_default_na=False,na_values=['']); L.append(d[d.ENERGY_PRODUCT=='CRUDEOIL'])
        elif i.filename.endswith('.xlsx'): w=pd.read_excel(io.BytesIO(z.read(i)),sheet_name=None,header=None,keep_default_na=False,na_values=[''])
    c=pd.concat(L); c['v']=pd.to_numeric(c.OBS_VALUE,errors='coerce')
    for sh,v in w.items():                                       # unit in which the country reports, from the country notes
        if v.shape[1]<3 or sh=='Country names': continue
        for _,r in v.iloc[1:].iterrows():
            if 'which the country reports' in str(r[1]): unit.setdefault(str(r[0]),str(r[2]).lower())
    def native(a):
        t=unit.get(a)
        if a in ('AR','AO') or t is None: return 'KBBL'
        if a=='MX': return 'KTONS'
        if any(k in t[:110] for k in ('liter','kloe','cubic')): return 'KL'
        return 'KBBL' if ('barrel' in t or 'bbl' in t) and 'metric ton' not in t else 'KTONS'
    P={u:c[c.UNIT_MEASURE==u].pivot(index=['REF_AREA','TIME_PERIOD'],columns='FLOW_BREAKDOWN',values='v') for u in ('KBBL','KTONS','KL')}; ix=pd.period_range('2002-01','2026-10',freq='M').astype(str); q=['CLOSTLV','INDPROD','TOTIMPSB','TOTEXPSB','REFINOBS']
    prep=lambda a,u: (lambda x: x.assign(CL=x.CLOSTLV,O=x.OSOURCES.fillna(0)+x.TRANSBAK.fillna(0)-x.DIRECUSE.fillna(0)))(P[u].loc[a].reindex(ix))
    for a in sorted(c.REF_AREA.unique()):
        if a=='US': sel.append(('oil',a,0,'excluded, analysed before')); continue
        u=native(a); x=prep(a,u); s,e,b=longest(x[q].notna().all(axis=1).values)
        if b<120: sel.append(('oil',a,b,'run shorter than 120 months')); continue
        if a in DERIVED: sel.append(('oil',a,b,'derived (country note)')); continue
        zz=[]                                                    # a balance that closes in any unit counts as derived
        for k in P:
            y=prep(a,k).iloc[s:e+1]
            if y[q].notna().all().all(): zz.append((np.abs(np.diff(y.CL.values)-y[q[1:]].values[1:]@B4-y.O.values[1:])<=1e-9).mean())
        sel.append(('oil',a,b,add('oil',a,u,x.iloc[s:e+1],q,float(max(zz)))))
if __name__=='__main__':
    gas(); oil(); D=pd.DataFrame(rows,columns=['commodity','area','unit','month','closing_stock']+NAMES+['other']); D.to_csv('../data/balances.csv',index=False,float_format='%.17g'); S=pd.DataFrame(sel,columns=['commodity','area','longest_run','status']); S.to_csv('../data/selection.csv',index=False)
    print(S.groupby(['commodity','status']).size().to_string()); print('balances',D.groupby(['commodity','area']).ngroups)
