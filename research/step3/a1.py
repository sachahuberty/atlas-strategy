import pandas as pd, numpy as np
d=pd.read_pickle('/home/user/research/f1.pkl')
print(d[['ret','vol','sharpe','dd','s1','s2','score','to']].describe().round(3).to_string())
for c in ['uni','score_kind','k','wt','absf','canary','defn','smooth']:
    print(d.groupby(c)[['ret','vol','sharpe','dd','s1','s2','score','to']].mean().round(3).to_string())
print((d.sharpe>0.547).mean(), (d.ret>0.11).mean())
print(d.sort_values('score',ascending=False).head(25).round(3).to_string())
