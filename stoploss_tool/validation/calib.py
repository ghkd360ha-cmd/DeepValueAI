"""단일 종목 검증기의 오탐률·검정력 측정. 프로그램 폴더에서: python validation/calib.py rw 0 20"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import collections, pandas as pd
from synth import make
import backtest as bt
kind=sys.argv[1]; S0,S1=int(sys.argv[2]),int(sys.argv[3])
cnt=collections.defaultdict(collections.Counter); rows=[]
for seed in range(S0,S1):
    res=bt.verify_symbol(make(kind,seed=100+seed),boot_reps=200,null_reps=30,seed=seed)
    for _,r in res["table"].iterrows():
        cnt[r["규칙군"]][r["판정"]]+=1
        rows.append({"seed":seed,"rule":r["규칙군"],"verdict":r["판정"],"dSharpe":r["Sharpe(전략)"]-r["Sharpe(B&H)"],"dMDD":r["MDD(전략)"]-r["MDD(B&H)"],"dCAGR":r["CAGR(전략)"]-r["CAGR(B&H)"]})
    print(seed, flush=True)
pd.DataFrame(rows).to_csv(f"calib2_{kind}_{S0}.csv",index=False)
for k,v in cnt.items(): print(k, dict(v))
