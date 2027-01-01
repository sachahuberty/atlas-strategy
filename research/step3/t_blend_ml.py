import pandas as pd, numpy as np, blocks as B, f6_sleeves as F, lib
c=B.Ctx(); P=pd.read_pickle(f'/home/user/research/f5_pred{F.TAG}.pkl'); sig=pd.read_pickle(f'/home/user/research/sig{F.TAG}.pkl')
d=c.dates[c.dates>='2010']
E,E1,R,M=F.s_equity(c,sig),F.s_equity(c,sig,("SPY",)),F.s_risk(c),F.s_mom(c); L=F.s_ml(c,P,targets=('rank',))
S={'E':E,'E1':E1,'R':R,'M':M,'L':L}
x={k:c.sim(w.loc[d])[0]['2010-02-01':] for k,w in S.items()}; print(pd.DataFrame(x).assign(SPY=c.r['SPY']).corr().round(2).to_string())
W={}
for n in ('E','E1','R','M','L','ER','EM','EL','RL','ML','ERM','ERL','EML','ERML','EERL','EERML'): 
    W[n]=sum(S[q] for q in n.replace('E1','Z').replace('Z','E')) / len(n.replace('E1','E')) if n!='E1' else E1
rows={k:{**lib.score(c.sim(w.loc[d])[0],c.rf,pd.Timestamp('2010-02-01'),pd.Timestamp('2016-01-01')),'to':c.sim(w.loc[d])[1]['2010':].sum()/12} for k,w in W.items()}
rows['SPY']=lib.score(c.r['SPY'],c.rf,pd.Timestamp('2010-02-01'),pd.Timestamp('2016-01-01'))
print(pd.DataFrame(rows).T.round(3).to_string())
