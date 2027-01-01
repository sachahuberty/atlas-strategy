"""Variants of the equity and blend sleeves, including book overlays."""
import numpy as np, pandas as pd
import blocks as B, f6_sleeves as F, lib
c=B.Ctx(); sig=pd.read_pickle(f"/home/user/research/sig{F.TAG}.pkl")
def cppi(x, rf, dates, D, lb=252):
    """Chan ch. 8: exposure shrinks with the drawdown from the 1-year high."""
    X=x.to_numpy(); f=rf.reindex(x.index).to_numpy(); dec=x.index.isin(dates)
    nav=np.ones(len(X)+1); e=1.0; out=np.empty(len(X))
    for t in range(len(X)):
        out[t]=e*X[t]+(1-e)*f[t]; nav[t+1]=nav[t]*(1+out[t])
        if dec[t]:
            n=max(0.0,min(1.0,1+(nav[t+1]/nav[max(0,t+2-lb):t+2].max()-1)/D)); out[t]-=abs(n-e)*.001; e=n
    return pd.Series(out,x.index)
W={}
t=(sig['sma200band']+sig['vsma'])/2
for h in (0,.1,.2,.3,.4): W[f'eq hedge{h}']=F.s_equity(c,sig,hedge=h)
W['eq T2 only']=F.s_equity(c,sig,s=t)
W['eq T2*an']=F.s_equity(c,sig,s=t*sig['anomaly'])
W['eq T2*lowvol']=F.s_equity(c,sig,s=t*sig['lowvol'])
W['eq T4*A']=F.s_equity(c,sig,s=(sig['sma200band']+sig['vsma']+sig['12m']+sig['blend_slow'])/4*(sig['anomaly']+sig['lowvol'])/2)
W['eq T2*A credit']=F.s_equity(c,sig,s=F.regime(sig)*(1+sig['credit'])/2)
W['eq T2*A jump']=F.s_equity(c,sig,s=F.regime(sig)*(1+sig['jump'])/2)
W['eq hmm*T2']=F.s_equity(c,sig,s=t*(1+sig['hmm4'])/2)
E,R,M=F.s_equity(c,sig),F.s_risk(c),F.s_mom(c)
W['R trend=blend']=F.s_risk(c,trend='blend'); W['R 12m']=F.s_risk(c,trend='12m'); W['R wts hrp,gmv']=F.s_risk(c,wts=('hrp','gmv'))
W['R core5+multi9']=F.s_risk(c,('core5','multi9'))
for a,b,d in ((.5,.25,.25),(.6,.4,0),(.7,.3,0),(.4,.3,.3),(1/3,1/3,1/3)): W[f'E{a:.2f} R{b:.2f} M{d:.2f}']=E*a+R*b+M*d
Z=E*.5+R*.25+M*.25
for v in (.08,.10,.12,.15): W[f'mix vt{v}']=B.vol_target(c,Z.drop(columns='BIL').assign(BIL=0.0),v)
for v in (.10,.12,.15): W[f'eq vt{v}']=B.vol_target(c,E.drop(columns='BIL').assign(BIL=0.0),v)
T=F.table(c,W)
for nm,w in (('mix',Z),('eq',E)):
    x,_=c.sim(w)
    for D in (.15,.2,.3): T.loc[f'{nm} cppi{D}']=lib.score(cppi(x,c.rf,c.dates,D),c.rf)
for cap in (.02,.05,.1,.25):
    x,to=c.sim(Z,cap=cap); T.loc[f'mix turncap{cap}']={**lib.score(x,c.rf),'to':to['2008':].sum()/14}
print(T.round(3).to_string())
