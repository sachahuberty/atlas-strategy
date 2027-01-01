import pandas as pd, numpy as np, itertools, blocks as B, lib, t_dotcom as D
m=D.Mini(); c=B.Ctx(); S0=pd.read_pickle('/home/user/research/sig_dotcom.pkl'); S1=pd.read_pickle('/home/user/research/sig.pkl')
def combos(S):
    T=(S['sma200band']+S['vsma']+S['12m']+S['blend_slow'])/4
    T2=(S['sma200band']+S['vsma'])/2; T3=(S['sma200band']+S['vsma']+S['12m']+S['blend_slow']+S['jump'])/5
    A=(S['anomaly']+S['lowvol'])/2; an=S['anomaly']
    return {'T':T,'T2':T2,'T3':T3,'T*A':T*A,'min(T,A)':np.minimum(T,A),'(T+A)/2':(T+A)/2,'T*(1+A)/2':T*(1+A)/2,'T*an':T*an,'T*(1+an)/2':T*(1+an)/2,'T2*an':T2*an,'T2*A':T2*A,'T3*an':T3*an,
            'geo':np.sqrt(T*A),'round(T*an)':(T*an>.5)*1., 'T>.5':(T>.5)*1.,'T2max*an':np.maximum(S['sma200band'],S['vsma'])*an,'vsma*an':S['vsma']*an,'band*an':S['sma200band']*an,'vsma*A':S['vsma']*A,'none':S['none']}
rows={}
C0,C1=combos(S0),combos(S1)
for eq in ('SPY','QQQ'):
    for k in C0:
        r={}
        for tag,ctx,s,(a,mid,b) in (('01',m,C0[k],('2001-01-08','2004-01-01','2007-12-31')),('08',c,C1[k],('2008-01-01','2015-01-01','2021-12-31'))):
            w=pd.DataFrame(0.0,ctx.dates,ctx.cols); w[eq]=s; w['BIL']=1-s
            x,to=lib.simulate(w,ctx.r); q=lib.score(x,ctx.rf,pd.Timestamp(a),pd.Timestamp(mid),pd.Timestamp(b))
            r.update({tag+n:q[n] for n in ('ret','vol','sharpe','dd','s1','s2')}); r[tag+'to']=to[a:b].sum()/(7 if tag=='01' else 14)
        rows[eq+' '+k]=r
print(pd.DataFrame(rows).T.round(2).to_string())
