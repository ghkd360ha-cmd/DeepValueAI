import numpy as np, pandas as pd
def make(kind="rw", years=12, vol=0.35, seed=0, mu=0.06):
    rng=np.random.default_rng(seed); n=years*252; sd=vol/np.sqrt(252)
    if kind=="rw":
        r=rng.normal(mu/252-0.5*sd*sd, sd, n)
    else: # 2-state Markov regime: bull persistent, bear persistent
        pb, pr, bm = (1/250, 1/90, -0.45) if kind=="regime" else (1/500, 1/200, -0.60)
        st=0; r=np.empty(n)
        for i in range(n):
            if st==0 and rng.random()<pb: st=1
            elif st==1 and rng.random()<pr: st=0
            m = 0.20/252 if st==0 else bm/252
            s = sd*(0.8 if st==0 else 1.6)
            r[i]=rng.normal(m,s)
    c=50000*np.exp(np.cumsum(r)); pc=np.r_[c[0],c[:-1]]
    o=pc*np.exp(rng.normal(0,sd*0.3,n))
    h=np.maximum(o,c)*np.exp(np.abs(rng.normal(0,sd*0.5,n))); l=np.minimum(o,c)*np.exp(-np.abs(rng.normal(0,sd*0.5,n)))
    return pd.DataFrame({"date":pd.bdate_range("2012-01-02",periods=n),"open":o,"high":h,"low":l,"close":c})
