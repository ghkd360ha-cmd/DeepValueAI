import sys, pandas as pd, numpy as np
sys.path.insert(0,"/home/user/DeepValueAI/stoploss_tool")
import backtest as bt
from multiprocessing import Pool
kospi=pd.read_csv("/tmp/claude-0/-home-user/64f55478-68d4-548a-87ba-ef0b08e1a8bf/scratchpad/real2/kospi.csv")
data={k:bt.attach_market(v,kospi) for k,v in bt.load_multi_csv("universe_bars.csv").items()}
meta=pd.read_csv("universe_meta.csv",dtype={"code":str}); dead={f"{r.code}_{r.name}" for r in meta.itertuples() if r.status=="상장폐지"}
def fam(name):
    return bt.verify_panel(data,grid={name:bt.FULL_GRID[name]},boot_reps=1000,seed=7,n_tests=len(bt.FULL_GRID))
def dead_only(name):
    rows=[]
    for s in dead:
        if s not in data: continue
        try:
            df=bt.prepare_bars(data[s]); st=max(r.lookback for r in bt.FULL_GRID[name])
            wf=bt.walk_forward(df,bt.FULL_GRID[name],start=st)
        except ValueError: continue
        rows.append({"종목":s,"전략 누적":float(np.prod(1+wf["strat"])-1),"보유 누적":float(np.prod(1+wf["base"])-1)})
    d=pd.DataFrame(rows); 
    return {"규칙군":name,"폐지종목 수(표본외 존재)":len(d),"전략 평균 누적수익":d["전략 누적"].mean() if len(d) else None,"보유 평균 누적수익":d["보유 누적"].mean() if len(d) else None}
if __name__=="__main__":
    names=list(bt.FULL_GRID)
    with Pool(4) as p:
        res=p.map(fam,names); dd=p.map(dead_only,names)
    out=pd.concat(res); out.to_csv("res_surv.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(dd).to_csv("res_dead.csv",index=False,encoding="utf-8-sig")
    print(meta.status.value_counts()); print("done")
