"""The 2024-2025 test: saved 1.7, 1.8 and 1.9 models (trained on 1980-2020) on storms they never used.
First run train_v1_7.py, train_v1_8.py and train_v1_9.py, then:  python test_new.py
NHC is shown too if nhc_forecasts.csv.gz is here (get_nhc.py). Takes a few minutes and prints progress."""
import os, time, joblib, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")

# add the 2024-2025 forecast rows whenever the two forecast files are read
_read = pd.read_csv
NEW = {"forecast_features.csv.gz": "new_straight.csv.gz", "forecast_follow.csv.gz": "new_follow.csv.gz"}
def _with_new(path, *a, **k):
    d = _read(path, *a, **k)
    name = os.path.basename(str(path))
    if name in NEW:
        extra = _read(os.path.join(os.path.dirname(str(path)), NEW[name]), *a, **k)
        d = pd.concat([d, extra[d.columns]], ignore_index=True)
    return d
pd.read_csv = _with_new

import data_v1_8 as D, train_v1_9 as V9
T0=time.time()
here=lambda f: os.path.join(D.HERE, f)
M7=joblib.load(here('cyclone_track_v1_7.joblib'))['ahead']; M8=joblib.load(here('cyclone_track_v1_8.joblib'))['ahead']; M9=joblib.load(here('cyclone_track_v1_9.joblib'))['ahead']
src=open(here('test_v1_9.py')).read()
ns={'D':D,'np':np,'pd':pd,'os':os,'here':here}
exec(src[src.index('names = pd.read_csv'):src.index('out = []\nfor h')],ns)
km,nhc,tropical=ns['km'],ns['nhc'],ns['tropical']
out=[]
for h in (12,24,48,72):
    x,c17,c=D.rows(h); y=x.ISO_TIME.dt.year
    t=x[y.isin([2024,2025])&x.has].copy()
    err=lambda e,n: np.hypot(e-t.te,n-t.tn)
    r=t[['SID','ISO_TIME','LAT','LON','e12','n12','lat_h','lon_h']].copy() if 'lat_h' in t else t[['SID','ISO_TIME','LAT','LON','e12','n12']].copy()
    r['h']=h; r['simple']=err(t.e12*h/12,t.n12*h/12)
    m=D.fit(x[y<=2020],D.D7.COLS16); r['v16']=err(m[0].predict(t[D.D7.COLS16]),m[1].predict(t[D.D7.COLS16]))
    r['v17']=err(*[k.predict(t[M7[h]['cols']]) for k in M7[h]['track']])
    p8=[k.predict(t[M8[h]['cols']]) for k in M8[h]['track']]; r['v18']=err(*p8); r['e18'],r['n18']=p8
    if h in M9:
        p9=V9.predict(M9[h]['track'],t,M9[h]['cols']); r['v19']=err(*p9); r['e19'],r['n19']=p9
    for v in ('18','19'):
        if 'e'+v in r:
            la=r.LAT+r['n'+v]/111.2; lo=r.LON+r['e'+v]/(111.2*np.cos(np.radians((r.LAT+la)/2)))
            if nhc is None:
                r['nhc']=np.nan; r['c'+v]=np.nan; continue
            z=r[['SID','ISO_TIME']].assign(a=la.values,b=lo.values).merge(nhc[nhc.tau==h][['SID','ISO_TIME','lat','lon']],on=['SID','ISO_TIME'],how='left')
            d=km(t.lat_h.values,t.lon_h.values,z.lat.values,z.lon.values)
            then=r[['SID','ISO_TIME']].merge(tropical.assign(q=1),how='left').q.notna().values
            after=r[['SID']].assign(ISO_TIME=r.ISO_TIME+pd.Timedelta(hours=h)).merge(tropical.assign(q=1),how='left').q.notna().values
            r['nhc']=np.where(then&after,d,np.nan)
            r['c'+v]=np.where(r.nhc.notna(),r['v'+v],np.nan)
    out.append(r); print(f'{h} h done, {(time.time()-T0)/60:.0f} min',flush=True)
S=pd.concat(out); S.to_csv(here('results_new_cases.csv'),index=False)
rng=np.random.default_rng(0)
def cmp(g,a,b):
    s=g.assign(d=g[b]-g[a]).groupby('SID').d.agg(['sum','count']); i=rng.integers(0,len(s),(4000,len(s)))
    lo,hi=np.percentile(s['sum'].values[i].sum(1)/s['count'].values[i].sum(1),[2.5,97.5])
    return f"{b}-{a}: {s['sum'].sum()/s['count'].sum():6.1f} [{lo:6.1f},{hi:6.1f}] better/worse {(s['sum']<0).sum()}/{(s['sum']>0).sum()}"
S['year']=S.ISO_TIME.dt.year
for lab,q in (('2024+2025',S),('2024',S[S.year==2024]),('2025',S[S.year==2025])):
    print('\n'+lab)
    for h,g in q.groupby('h'):
        m=g[['simple','v16','v17','v18']+(['v19'] if h>=48 else [])].mean()
        print(h,'h n',len(g),'storms',g.SID.nunique(),{k:round(float(v),1) for k,v in m.items()})
        for a,b in [('v16','v17'),('v17','v18')]+([('v18','v19')] if h>=48 else []): print('    ',cmp(g,a,b))
        k=g.dropna(subset=['nhc'])
        if not len(k): continue
        print('     NHC cases',len(k),'storms',k.SID.nunique(),'| NHC %.0f | 1.8 %.0f'%(k.nhc.mean(),k.c18.mean())+(' | 1.9 %.0f'%k.c19.mean() if h>=48 else ''))
