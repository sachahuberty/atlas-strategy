import sys, warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
import blocks as B, regimes, lib, pandas as pd
def f(a):
    q,sd,h=a; c=B.Ctx(); s=regimes._ae_one(c,q,sd,h)
    w=pd.DataFrame(0.0,c.dates,c.cols); w['SPY']=s; w['BIL']=1-s
    x,to=c.sim(w); return {'q':q,'sd':sd,'h':str(h),**lib.score(x,c.rf),'on':s.mean(),'to':to['2008':].sum()/14}
if __name__=='__main__':
    jobs=[(q,sd,h) for h in ((6,2,6),(4,),(2,)) for sd in (0,1,2) for q in (.9,.95)]
    with ProcessPoolExecutor(4) as ex: print(pd.DataFrame(ex.map(f,jobs)).round(3).to_string())
