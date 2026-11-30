import sys, numpy as np, pandas as pd
import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import backtest as bt
from multiprocessing import Pool
def market(kind, n, rng):
    sd=0.18/np.sqrt(252)
    if kind=="rw": return rng.normal(0.06/252-0.5*sd*sd, sd, n)
    st=0; r=np.empty(n)
    for i in range(n):
        if st==0 and rng.random()<1/500: st=1
        elif st==1 and rng.random()<1/200: st=0
        r[i]=rng.normal(0.15/252 if st==0 else -0.45/252, sd*(0.8 if st==0 else 1.6))
    return r
def panel(kind, seed, N=30, years=12):
    rng=np.random.default_rng(seed); n=years*252; m=market(kind,n,rng)
    dates=pd.bdate_range("2012-01-02",periods=n); idx=100*np.exp(np.cumsum(m))
    out={}
    for i in range(N):
        beta=rng.uniform(0.7,1.4); e=rng.normal(0,0.30/np.sqrt(252),n)
        r=beta*m+e; c=50000*np.exp(np.cumsum(r)); pc=np.r_[c[0],c[:-1]]; sd=0.02
        o=pc*np.exp(rng.normal(0,sd*0.3,n)); h=np.maximum(o,c)*np.exp(np.abs(rng.normal(0,sd*0.5,n))); l=np.minimum(o,c)*np.exp(-np.abs(rng.normal(0,sd*0.5,n)))
        out[f"s{i}"]=pd.DataFrame({"date":dates,"open":o,"high":h,"low":l,"close":c,"mkt":idx})
    return out
def job(a):
    kind,seed=a
    p=bt.verify_panel(panel(kind,seed),boot_reps=500,seed=seed)
    return p.assign(world=kind,seed=seed)
if __name__=="__main__":
    jobs=[("rw",s) for s in range(8)]+[("crash",100+s) for s in range(4)]
    with Pool(4) as pool: res=pool.map(job,jobs)
    d=pd.concat(res); d.to_csv("calib_panel.csv",index=False)
    print(pd.crosstab([d.world,d["규칙군"]],d["판정"]).to_string())
