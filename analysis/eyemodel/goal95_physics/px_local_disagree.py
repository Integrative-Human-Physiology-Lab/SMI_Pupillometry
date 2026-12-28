import sys;sys.path.insert(0,".")
from px_local_start import *
S=[]; t=TH+np.pi/360
for s,e in EYES_:
    tag=s.split("_")[0]+e[0];F=list(np.load(DAT+f"local_test5_{tag}.npy",allow_pickle=True));o,K,n=summary(tag,F);m=np.nanmedian(n);A_=np.load(DAT+f"local_cache_{tag}.npy",mmap_mode="r");g=np.load(DAT+f"local_cache_{tag}_g.npy");B=[(abs(x-m),i) for i,x in enumerate(n) if np.isfinite(x) and abs(x-m)>5];rg=np.random.default_rng(1)
    acc=sum(f["ok"] for f in F)/len(F);print(tag,"all frames",len(F),"accepted %.0f %%"%(100*acc),"scored",len(K),"disagree >5 px",len(B))
    for k in rg.permutation(len(B))[:3]:
        f=K[B[k][1]];a=cv2.cvtColor(u8((A_[f["i"]].astype(np.float32)-8)*1.9),cv2.COLOR_GRAY2BGR);q=f["new"];c=q["c"];h=int(max(q["R"]*1.45,110))
        for j in np.flatnonzero(np.isfinite(q["v"])):cv2.circle(a,(int(c[0]+q["v"][j]*np.cos(t[j])),int(c[1]+q["v"][j]*np.sin(t[j]))),2,(0,230,0),-1)
        a=cv2.copyMakeBorder(a,600,600,600,600,cv2.BORDER_CONSTANT)[int(c[1])-h+600:int(c[1])+h+600,int(c[0])-h+600:int(c[0])+h+600];a=cv2.resize(a,(300,300),interpolation=cv2.INTER_AREA);cv2.putText(a,"%s %d diff %.0f"%(tag,g[f["i"]],B[k][0]),(4,15),0,.45,(0,255,255),1);S.append(a)
while len(S)%7:S.append(S[0]*0)
cv2.imwrite(OUT+"tmp/local_disagree.png",np.vstack([np.hstack(S[k:k+7]) for k in range(0,len(S),7)]))
