"""Needs the raw JODI files: for each balance the share of values that JODI rates as comparable (assessment code 1), and the share of months in which the
remainder equals the statistical difference that JODI publishes, up to its sign and rounding (two units). Writes ../data/quality.csv."""
import zipfile, numpy as np, pandas as pd
R='../raw/'; z=zipfile.ZipFile(R+'jodi-oil.zip'); rd=lambda f: pd.read_csv(f,dtype=str,keep_default_na=False)
O=pd.concat([(lambda x:x[x.ENERGY_PRODUCT=='CRUDEOIL'])(rd(z.open(n))) for n in z.namelist() if n.endswith('.csv')]); g=zipfile.ZipFile(R+'GAS_world_NewFormat.zip'); G=rd(g.open([n for n in g.namelist() if n.endswith('.csv')][0])); out=[]
for (c,a),x in pd.read_csv('../data/balances.csv',keep_default_na=False,na_values=['']).groupby(['commodity','area']):
    x=x.set_index('month'); f=x[['production','imports','exports','use','other']].fillna(0); r=(x.closing_stock.diff()-f.production-f.imports+f.exports+f.use-f.other).iloc[1:]; s=O if c=='oil' else G; s=s[(s.REF_AREA==a)&(s.UNIT_MEASURE==x.unit.iloc[0])&s.TIME_PERIOD.isin(r.index)]
    d=pd.to_numeric(s[s.FLOW_BREAKDOWN=='STATDIFF'].set_index('TIME_PERIOD').OBS_VALUE,errors='coerce').reindex(r.index); ok=d.notna(); q=s[s.FLOW_BREAKDOWN.isin(['CLOSTLV','INDPROD','TOTIMPSB','TOTEXPSB','REFINOBS' if c=='oil' else 'TOTDEMO'])]
    out.append((c+':'+a,(q.ASSESSMENT_CODE=='1').mean(),ok.mean(),max(((d+r).abs()[ok]<=2).mean(),((d-r).abs()[ok]<=2).mean()) if ok.any() else np.nan))
pd.DataFrame(out,columns=['label','comparable','published','agree']).to_csv('../data/quality.csv',index=False)
