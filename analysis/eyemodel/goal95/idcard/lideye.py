"""how far does the lid follow the eye? (Valentin). lid = eye opening signal of BLINKS (full px, upper lid travel), eye = pupil centre (calib). BN_070622 LEFT, open-eye frames away from blinks."""
import numpy as np,json
A="C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/";z=[np.load(A+n) for n in("calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz","calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz")]
p=np.concatenate([q["pupil"] for q in z]).astype(float);bl=np.concatenate([q["blink"] for q in z])>0;s=np.load("D:/Komisaruk_Lab/Iris Study/BLINKS/signals/BN_070622_LEFT_V0215_20780207_165810.npz");L=-np.nanmedian(s["y_u"][:,1:4],1).astype(float);print("lid rows 1/50/99 %",np.nanpercentile(-L,[1,50,99]).round(1),"open rows",s["y_open"].round(1))
L=-L;sc=4. if np.nanpercentile(L,99)<300 else 1.;L*=sc
bad=bl|~np.isfinite(L)|~np.isfinite(p[:,:4]).all(1)|(p[:,3]<.9);ok=np.convolve(bad,np.ones(9),"same")==0;print("usable",ok.sum(),"eye up-down 5-95 %% %.0f px, lid %.0f px"%(np.ptp(np.percentile(p[ok,1],[5,95])),np.ptp(np.percentile(L[ok],[5,95]))))
R={};cs=np.r_[0,np.cumsum(~ok)]
for d in(6,15,30,60):
    a=np.arange(0,len(L)-d-1);a=a[cs[a+d+1]-cs[a]==0];dy=p[a+d,1]-p[a,1];db=L[a+d]-L[a];m=np.abs(dy)>15;a,dy,db=a[m],dy[m],db[m];tr=(a//1800)%2==0
    if tr.sum()<50 or (~tr).sum()<50:print("over",d,"frames: too few eye moves",m.sum());continue
    w=np.ones(tr.sum())
    for _ in range(30):k=(w*dy[tr]*db[tr]).sum()/(w*dy[tr]**2).sum();w=1/np.maximum(1,np.abs(db[tr]-k*dy[tr])/8)
    e=db[~tr];q=k*dy[~tr];sh=np.random.default_rng(0).permutation(len(q));print("over %d frames (%.1f s): lid moves %.2f px per px of eye | unseen minutes, %d moves: lid change left over %.1f px with the eye, %.1f without, %.1f shuffled; correlation %.2f"%(d,d/30,k,len(e),np.median(np.abs(e-q)),np.median(np.abs(e)),np.median(np.abs(e-q[sh])),np.corrcoef(e,q)[0,1]));R[d]=float(k)
json.dump(R,open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/idcard/lideye.json","w"))
