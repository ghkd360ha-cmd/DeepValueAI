"""생존편향 없는 표본: 2014-09-30 기준 상장 보통주(이후 상장폐지 포함)에서 시드 고정 무작위 추출."""
import requests, pandas as pd, re, time, random, sys
H={'User-Agent':'Chrome/78.0.3904.87 Safari/537.36','Referer':'https://data.krx.co.kr/contents/MDC/MDI/outerLoader/index.cmd'}
U='https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd'
CUT=pd.Timestamp("2014-09-30"); N=int(sys.argv[1]) if len(sys.argv)>1 else 200
def naver(code):
    t=requests.get(f"https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count=3000&requestType=0",timeout=20).text
    rows=[r.split("|") for r in re.findall(r'data="([^"]+)"',t)]
    if not rows: return None
    d=pd.DataFrame(rows,columns=["date","open","high","low","close","volume"])
    d["date"]=pd.to_datetime(d.date); 
    for c in ["open","high","low","close","volume"]: d[c]=pd.to_numeric(d[c])
    return d
bad=lambda n: any(k in n for k in ("스팩","리츠","인프라","제1호","제2호"))
listed=pd.json_normalize(requests.post(U,data={'mktsel':'ALL','searchText':'','bld':'dbms/comm/finder/finder_stkisu'},headers=H,timeout=30).json()['block1'])
listed=listed[listed.marketCode.isin(["STK","KSQ"]) & listed.short_code.str.match(r"^\d{5}0$") & ~listed.codeName.map(bad)]
dl=pd.read_csv("delisting_2026-11-30.csv",dtype={'Symbol':str})
dl=dl[(dl.SecuGroup=="주권")&(dl.Kind=="보통주")&dl.Market.isin(["KOSPI","KOSDAQ"])&dl.Symbol.str.match(r"^\d{6}$")&~dl.Name.map(bad)]
dl["ListingDate"]=pd.to_datetime(dl.ListingDate,format="mixed"); dl["DelistingDate"]=pd.to_datetime(dl.DelistingDate,format="mixed")
dl=dl[(dl.ListingDate<=CUT)&(dl.DelistingDate>CUT)]
cand=[(c,n,"상장유지","") for c,n in zip(listed.short_code,listed.codeName)]+[(r.Symbol,r.Name,"상장폐지",f"{r.DelistingDate.date()} {r.Reason}") for r in dl.itertuples()]
random.Random(20261130).shuffle(cand)
print("후보: 상장유지",len(listed),"/ 기간 중 폐지",len(dl),flush=True)
out=[];meta=[]
for code,name,status,why in cand:
    if len(meta)>=N: break
    try: d=naver(code)
    except Exception as e: print("fail",code,e); continue
    time.sleep(0.25)
    if d is None or d.date.min()>CUT: continue          # 기준일 이후 상장 → 표본 아님
    out.append(d.assign(symbol=f"{code}_{name}")); meta.append({"code":code,"name":name,"status":status,"delisting":why,"first":d.date.min().date(),"last":d.date.max().date()})
    if len(meta)%25==0: print(len(meta),flush=True)
pd.concat(out).to_csv("universe_bars.csv",index=False); pd.DataFrame(meta).to_csv("universe_meta.csv",index=False)
m=pd.DataFrame(meta); print(m.status.value_counts())
