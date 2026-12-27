# Moments with the lid high and the eye turning left / right (Valentin's trick 14c), from the pupil position of the whole recording (px; ~12 px per degree, includes the small shift of eye/goggle).
# glint_mid_full is NOT used: it hops between different lamp reflections. Clip 4 (held out) and its surroundings are left out.
import numpy as np,json
from scipy.ndimage import median_filter as mf
R="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/";F=np.load(R+"fullrec/frames.npz");L=np.load(R+"closure/lid_over_pupil.npz");B=np.load(R+"closure/closure_frames.npz")
p=F["pupil_full"].astype(float);n=len(p);b=B["border_q4"].astype(float)*4;ok=L["valid"]&~L["closed"]&~L["trunc"]&np.isfinite(p).all(1);ok[63200:63800]=False
if __name__=="__main__":
    print("usable %d of %d"%(ok.sum(),n),"| pupil x pct 1/5/50/95/99",np.percentile(p[ok,0],[1,5,50,95,99]).round(),"| y",np.percentile(p[ok,1],[1,5,50,95,99]).round());W=[]
    for a in range(0,n-120,10):
        s=slice(a,a+120);o=ok[s]
        if o.mean()<.85:continue
        x=mf(p[s,0][o],7);y=mf(p[s,1][o],7);lo,hi=np.percentile(x,[10,90]);v=np.ptp(np.percentile(y,[10,90]));bb=np.nanmedian(b[s][o]);W.append((hi-lo,a,lo,hi,v,bb,np.ptp(np.nanpercentile(b[s][o],[10,90]))))
    W=[w for w in W if w[6]<80];W.sort(key=lambda w:-w[0]/(1+w[4]/60));K=[]
    for w in W:
        if all(abs(w[1]-k[1])>200 for k in K):K.append(w)
        if len(K)>=16:break
    for d,a,lo,hi,v,bb,bs in K:print(" %d-%d | left-right %.0f px = about %.0f deg (x %.0f..%.0f) | up-down %.0f px | lid row %.0f, moves %.0f"%(a,a+120,d,d/12,lo,hi,v,bb,bs))
    json.dump([[int(k[1]),*map(float,(k[0],k[2],k[3],k[4],k[5],k[6]))] for k in K],open("detect/gaze_clips.json","w"))
