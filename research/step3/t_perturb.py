"""Does the equity sleeve depend on its exact settings or trading day?"""
import itertools, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import blocks as B, f6_sleeves as F, regimes, lib
c=B.Ctx(); sig=pd.read_pickle('/home/user/research/sig.pkl'); p=c.p['SPY']; d=c.dates
def band(n,b):
    x=p/p.rolling(n).mean()-1
    return pd.Series(np.where(x>b,1.,np.where(x<-b,0.,np.nan)),x.index).ffill().fillna(1.).loc[d]
def vs(n): return (p>B.variance_clock_sma(c.p[['SPY']],c.r[['SPY']],n)['SPY']).astype(float).loc[d]
def lv(w,q):
    v=c.r['SPY'].rolling(w).std(); return (v<v.expanding(252).quantile(q)).astype(float).loc[d]
def one(a):
    n,b,m,w,q=a; s=(band(n,b)+vs(m))/2*(sig['anomaly']+lv(w,q))/2
    return {**dict(zip(('n','band','vs','volw','volq'),a)),**lib.score(c.sim(F.s_equity(c,sig,s=s))[0],c.rf)}
if __name__=='__main__':
    G=list(itertools.product((150,200,250),(.01,.02,.03),(150,200,250),(20,40),(.7,.8,.9)))
    with ProcessPoolExecutor(2) as ex: t=pd.DataFrame(ex.map(one,G,chunksize=6))
    print(len(t)); print(t[['ret','vol','sharpe','dd','s1','s2']].describe().loc[['mean','min','25%','50%','max']].round(3).to_string())
    for k in ('n','band','vs','volw','volq'): print(t.groupby(k)[['ret','sharpe','dd','s1','s2']].mean().round(3).to_string())
    W={'E':F.s_equity(c,sig),'R':F.s_risk(c),'M':F.s_mom(c)}; W['ERM']=sum(W.values())/3
    print('costs x3 / +1 day / both'); 
    for k,v in W.items(): print(k,[round(lib.sharpe(c.sim(v,cost_bps=cb,lag=l)[0]['2008':],c.rf),3) for cb,l in ((10,0),(30,0),(10,1),(30,1),(10,2),(10,4))])
