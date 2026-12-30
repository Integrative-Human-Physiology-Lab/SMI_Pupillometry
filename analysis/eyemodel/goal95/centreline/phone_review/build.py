import numpy as np,cv2,json
from scipy.spatial import cKDTree
rng=np.random.default_rng(20261225)
z=np.load("../casters_nasal_20261225_v2.npz");P=z["px_f531"];ob=z["observed"];a=z["angle_to_margin_deg"];c=z["confidence"]
if a.ndim>1:a=np.nanmedian(a,1)
I=np.nan_to_num(np.load("../../../montecarlo_v2/step4/ens2_s2_perlash/closed.npz")["f531_obs"])
def res(q,n=60):
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.linspace(0,s[-1],n);return np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])],s[-1]
R={}
for i in range(len(P)):
    q=P[i][ob[i]&np.isfinite(P[i]).all(1)]
    if len(q)>=2: R[i]=res(q)
allp=np.vstack([r[0] for r in R.values()]);T=cKDTree(allp)
side=[i for i in R if a[i]<35]; first=[i for i in side if c[i]==2]; second=[i for i in side if c[i]!=2]
norm=[i for i in R if a[i]>=35 and c[i]==2 and R[i][1]>30]; norm=list(rng.choice(norm,min(10,len(norm)),replace=False))
dec=[];pool=[i for i in R if 14<R[i][1]<80];tries=0
while len(dec)<10 and tries<20000:
    tries+=1;i=int(rng.choice(pool));q=R[i][0];m=q.mean(0);th=rng.uniform(-.6,.6);M=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    r=rng.uniform(8,30);f=rng.uniform(0,6.283);p=(q-m)@M.T+m+r*np.array([np.cos(f),np.sin(f)])
    if p[:,0].min()<780 or p[:,0].max()>1250 or p[:,1].min()<5 or p[:,1].max()>I.shape[0]-5: continue
    d=T.query(p)[0]
    if (d<4).mean()>.25: continue
    if any(np.hypot(*(p.mean(0)-k[1].mean(0)))<20 for k in dec): continue
    dec.append((i,p))
S=lambda ids,k:[(k,int(i),R[i][0]) for i in ids]
d=[("decoy",int(i),p) for i,p in dec];n=S(norm,"normal")
def mix(L): return [L[j] for j in rng.permutation(len(L))]
cards=mix(S(first,"side2")+d[:5]+n[:5])+mix(S(second,"side_other")+d[5:]+n[5:])
W,H,s=180,135,4;out=[];key=[]
ids=rng.permutation(900)[:len(cards)]+100
for (k,i,q),cid in zip(cards,ids):
    m=(q.min(0)+q.max(0))/2;x0=int(np.clip(m[0]-W/2,0,I.shape[1]-W));y0=int(np.clip(m[1]-H/2,0,I.shape[0]-H))
    g=I[y0:y0+H,x0:x0+W];cx,cy=m-[x0,y0]
    lo,hi=np.percentile(g,[.5,93]);g=np.clip((g-lo)/(hi-lo)*235,0,255).astype(np.uint8)
    cv2.imwrite(f"site/c/{cid}.jpg",cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),[1,88])
    out.append(dict(id=int(cid),p=[[round(float(v),1) for v in (u-[x0,y0]+.5)*s] for u in q[::3]]+[[round(float(v),1) for v in (q[-1]-[x0,y0]+.5)*s]]))
    key.append(dict(id=int(cid),kind=k,strand=i,f531=q.round(2).tolist()))
json.dump(key,open("key.json","w"))
html=open("page.html",encoding="utf8").read().replace("/*CARDS*/[]",json.dumps(out,separators=(",",":")))
open("site/index.html","w",encoding="utf8").write(html);print(len(cards),len(first),len(second),len(norm),len(dec),tries)
