# 締切直前のオッズの動き（判定時→確定）を実際の記録から調べ、日ごとに外して予想する。出力 work/drift_gb.npy
# 使い方: python tools/drift_live.py
import json,gzip,glob,os
import numpy as np
pairs=[(a,b) for a in range(1,7) for b in range(a+1,7)]; QK=[f'{a}={b}' for a,b in pairs]
R=[]
for f in sorted(glob.glob('docs/live/2026*.json')):
  day=f[-13:-5]
  if day<'20261120': continue
  of=f'data/odds/2026/{day}.json.gz'
  if not os.path.exists(of): continue
  FO=json.loads(gzip.decompress(open(of,'rb').read())); st=json.load(open(f))
  for k,v in st['picks'].items():
    o=st['odds'].get(k) or {}; dq=o.get('q0') or (o.get('q') if not o.get('final') else None)
    fq=(FO.get(k) or {}).get('q')
    if not dq or not fq or not v.get('probs') or not (v.get('d') or {}).get('top'): continue
    if any(x is None or x<=0 for x in dq+fq): continue
    ex=v['probs']; pf=np.array([ex.get(f'{a}-{b}',0)+ex.get(f'{b}-{a}',0) for a,b in pairs])
    dq=np.array(dq,float); fq=np.array(fq,float)
    pmd=(1/dq)/(1/dq).sum(); pmf=(1/fq)/(1/fq).sum()
    R.append(dict(day=day,k=k,pf=pf,pmd=pmd,pmf=pmf,dq=dq,fq=fq))
print('races',len(R),'days',len({r['day'] for r in R}))
lpf=np.log(np.clip(np.vstack([r['pf'] for r in R]),1e-5,1)); lpd=np.log(np.vstack([r['pmd'] for r in R])); lpm=np.log(np.vstack([r['pmf'] for r in R]))
dis=(lpf-lpd).ravel(); dr=(lpm-lpd).ravel()
print('corr(disagree, drift in market logprob)',round(np.corrcoef(dis,dr)[0,1],3))
# OLS: lpm = lpd + c*(lpf-lpd)
c=(dis*dr).sum()/(dis*dis).sum(); print('slope',round(c,3))
for lo,hi in ((-9,-1),(-1,-0.3),(-0.3,0.3),(0.3,0.7),(0.7,1.2),(1.2,9)):
  m=(dis>=lo)&(dis<hi); print(f'不一致{lo}..{hi}: n={m.sum()} 市場確率の動き(対数) 平均{dr[m].mean():.3f}')
# 予想: 締切の市場（対数確率）を、判定時の市場・予想から当てる。日ごとに外して確かめる
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
days=np.array([r['day'] for r in R]); D=np.repeat(days,15)
lpd_r=lpd-np.log(np.exp(lpd).sum(1,keepdims=True))
rank=np.argsort(np.argsort(-lpd,1),1)
has1=np.tile(np.array([a==1 for a,b in pairs],float),(len(R),1))
toprank=np.argsort(np.argsort(-lpf,1),1)
X=np.stack([lpd.ravel(),lpf.ravel(),(lpf-lpd).ravel(),rank.ravel(),toprank.ravel(),has1.ravel()],1)
y=(lpm-lpd).ravel()
pred_lin=np.zeros_like(y); pred_gb=np.zeros_like(y)
for d in sorted(set(days)):
  tr=D!=d; te=D==d
  A=np.c_[X[tr][:,2],X[tr][:,2]**2,X[tr][:,0],np.ones(tr.sum())]; w=np.linalg.lstsq(A,y[tr],rcond=None)[0]
  pred_lin[te]=np.c_[X[te][:,2],X[te][:,2]**2,X[te][:,0],np.ones(te.sum())]@w
  m=HGB(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=50).fit(X[tr],y[tr])
  pred_gb[te]=m.predict(X[te])
def err(p): return np.sqrt(((y-p)**2).mean())
print('締切の市場確率の予想誤差(対数RMSE): 動かないとみなす',round(err(0*y),3),' 直線',round(err(pred_lin),3),' 木',round(err(pred_gb),3))
np.save('work/drift_gb.npy',pred_gb); np.save('work/drift_lin.npy',pred_lin)
