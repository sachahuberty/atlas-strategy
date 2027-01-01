"""Combine the normal and stressed runs of a family and show what matters."""
import sys
import numpy as np, pandas as pd
import lib
def both(name):
    a=pd.read_pickle(f'/home/user/research/{name}.pkl'); b=pd.read_pickle(f'/home/user/research/{name}_stress.pkl')
    n=[c for c in a.columns if c not in ('ret','vol','sharpe','dd','s1','s2','score','to')]
    a['x_sharpe']=b['sharpe']; a['x_ret']=b['ret']; a['x_score']=b['score']; a['score4']=np.minimum(a.score,b.score)
    return a,n
if __name__=='__main__':
    for name in sys.argv[1:]:
        d,n=both(name); m=['ret','vol','sharpe','dd','s1','s2','x_ret','x_sharpe','score4','to']
        print('#####',name,len(d),'beat SPY sharpe', round(((d.sharpe>.547)&(d.x_sharpe>.547)).mean(),3))
        for c in n: print(d.groupby(c)[m].mean().round(3).to_string())
        print(d.sort_values('score4',ascending=False)[n+m].head(12).round(3).to_string())
        g=d[(d.dd>-.30)&(d.x_sharpe>.547)].sort_values('x_ret',ascending=False)
        print('growth'); print(g[n+m].head(12).round(3).to_string())
