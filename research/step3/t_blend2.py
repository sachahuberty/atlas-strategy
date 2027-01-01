import pandas as pd, numpy as np, glob, itertools, blocks as B, f6_sleeves as F, lib
c=B.Ctx(); fs=[f'/home/user/research/f5_pred{F.TAG}.pkl']+([] if F.TAG else sorted(glob.glob('/home/user/research/f5_pred_h*.pkl'))); print(fs)
P=[pd.read_pickle(f) for f in fs]; sig=pd.read_pickle(f'/home/user/research/sig{F.TAG}.pkl'); d=c.dates[c.dates>='2010']
m1=F.ml_score(c,P[:1]); mA=F.ml_score(c,P)
S={'E':F.s_equity(c,sig),'R':F.s_risk(c),'M':F.s_mom(c),'L':F.s_ml(c,{'avg|rank':m1},targets=('rank',)),'H':F.s_ml(c,{'avg|rank':mA},targets=('rank',)),'O':F.s_opt(c,mA),'N':F.s_opt(c)}
x={k:c.sim(w.loc[d])[0]['2010-02-01':] for k,w in S.items()}; print(pd.DataFrame(x).assign(SPY=c.r['SPY']).corr().round(2).to_string())
W=dict(S)
for n in ('EO','RO','EH','EHO','ERH','ERO','ERHO','ERMH','ERMHO','ERMN','EEO','EERHO'): W[n]=sum(S[q] for q in n)/len(n)
a,mid=pd.Timestamp('2010-02-01'),pd.Timestamp('2016-01-01'); rows={}
for k,w in W.items():
    q,to=c.sim(w.loc[d]); rows[k]={**lib.score(q,c.rf,a,mid),'to':to['2010':].sum()/12}
    q,_=c.sim(w.loc[d],cost_bps=30,lag=1); rows[k]['hard']=lib.sharpe(q['2010-02-01':],c.rf)
rows['SPY']=lib.score(c.r['SPY'],c.rf,a,mid)
print(pd.DataFrame(rows).T.round(3).to_string())
