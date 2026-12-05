# 市場を織り込むモデルを、判定時のオッズ＋締切の予想で使った場合の回収率（実際の記録の日）
# 使い方: python tools/drift_live.py の後に python tools/drift_live_ev.py '{"kind":"ext2","w":[...]}'（重みは tools/market_model.py の結果）
# 実際の記録の日で、締切前に使える形（判定時のオッズ＋締切の予想）で期待値の買い方を確かめる
import json,gzip,glob,os,sys
import numpy as np
exec(open('tools/drift_live.py').read().split('# 予想:')[0].replace("print(","(lambda *a,**k:None)("))
W=json.loads(sys.argv[1])          # {"kind":"base"/"ext"/"ext2","w":[...]}
pred=np.load('work/drift_gb.npy').reshape(len(R),15)
HAS1=np.array([a==1 for a,b in pairs],float)
def design(lf,lm,kind):
  cols=[lf,lm]
  if kind in('ext','ext2'): cols+=[lm**2,HAS1[None,:]*np.ones_like(lf),HAS1[None,:]*lf]
  if kind=='ext2': cols+=[lf*lm]
  return np.stack(cols,-1)
def softmax(s): s=s-s.max(1,keepdims=True); e=np.exp(s); return e/e.sum(1,keepdims=True)
POOL,ST=200000,2500
adj=lambda o: 0.75*(POOL+ST)/(0.75*POOL/o+ST)
# 結果
pay={}
for day in sorted({r['day'] for r in R}):
  S=json.loads(gzip.decompress(open(f'data/openapi/2026/{day}.json.gz','rb').read()))['programs']['stadiums']
  for j,s in S.items():
    for rr,rc in (s.get('races') or {}).items():
      res=rc.get('result') or {}
      q=(res.get('payouts') or {}).get('quinella') or []
      if q: pay[f'{day}|{int(j)}-{int(rr)}']=({x['combination']:x['amount'] for x in q}, res.get('refunds') or [])
lf=np.log(np.clip(np.vstack([r['pf'] for r in R]),1e-6,1))
lmd=np.log(np.vstack([r['pmd'] for r in R]))
lmp=lmd+pred; lmp=lmp-np.log(np.exp(lmp).sum(1,keepdims=True))
lmf=np.log(np.vstack([r['pmf'] for r in R]))
S_=np.array([(1/r['dq']).sum() for r in R])[:,None]
odds_pred=1/(np.exp(lmp)*S_)
dq=np.vstack([r['dq'] for r in R]); fq=np.vstack([r['fq'] for r in R])
def run(name,lm,odds_for_ev,thr):
  p=softmax(design(lf,lm,W['kind'])@np.array(W['w']))
  ev=p*adj(odds_for_ev)
  best=ev.argmax(1)
  n=h=0;ret=0.0;days={}
  for i,r in enumerate(R):
    if ev[i,best[i]]<thr: continue
    key=f"{r['day']}|{r['k']}"
    if key not in pay: continue
    P,ref=pay[key]; c=QK[best[i]]
    n+=1
    if any(str(b) in c.split('=') for b in ref): ret+=100; continue
    a=P.get(c,0)
    if a: h+=1; ret+=adj(a/100)*100
    days.setdefault(r['day'],[0,0.0]); days[r['day']][0]+=1; days[r['day']][1]+=adj(a/100)*100 if a else 0
  print(f"{name} 期待値{thr}以上: {n}点 {h}的中 回収{ret/max(n,1):.0f}%")
for thr in (1.0,1.1,1.2,1.3):
  run('【現実】判定時オッズ＋締切の予想',lmp,odds_pred,thr)
for thr in (1.0,1.1,1.2,1.3):
  run('【現実・予想なし】判定時オッズそのまま',lmd,dq,thr)
for thr in (1.0,1.1,1.2,1.3):
  run('【後出し】確定オッズ',lmf,fq,thr)
