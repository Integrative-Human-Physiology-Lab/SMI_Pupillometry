# SIZE-MATCHED, circle only. when the lid moves within a moment, does the pupil edge near it move? centre, size and oval of each frame taken off with the lower part (40 deg and more away); control = the same on mirrored lower zones
import pickle,numpy as np
from collections import defaultdict
C=defaultdict(list);[C[k].append((f,o)) for k,f,o,_ in pickle.load(open("detect/edge_lid.pkl","rb")) if o is not None]
BZ=[(15,35),(35,55),(55,80),(80,120)];rng=np.random.default_rng(0)
def zone(a0,w=15):return lambda D:abs((D-a0+180)%360-180)<=w
for nm,a0 in(("upper right (nose, shadow side)",-40),("upper left (temple)",220),("control right",10),("control left",170),("control bottom",90)):
    R=[];W=defaultdict(int)
    for k,q in C.items():
        if len(q)<15:continue
        t=q[0][1]["t"];D=np.degrees(t);z=zone(a0)(D);far=~zone(a0,35)(D)&(np.sin(t)>-.35);A=np.c_[np.ones(len(t)),np.cos(t),np.sin(t)];y=[];h=[];g_=[]
        up=zone(-40)(D)|zone(220)(D)
        for f,o in q:
            v=o["v"];g=np.isfinite(v)&far
            if g.sum()<110 or (np.isfinite(v)&z).sum()<12:continue
            p=np.linalg.lstsq(A[g],v[g],rcond=None)[0];r=v-A@p;y.append(np.nanmedian(r[z]));x_=o["c"][0]+v*np.cos(t);y_=o["c"][1]+v*np.sin(t);w=np.isfinite(v);L=np.polyfit(x_[w],(y_-o["gap"])[w],2);a1=np.radians(a0 if a0 in(-40,220) else -90);R0=np.nanmedian(v);lid=o["c"][1]+R0*np.sin(a1)-np.polyval(L,o["c"][0]+R0*np.cos(a1));h.append(lid);g_.append(p[0])
        y,h,g_=np.array(y),np.array(h),np.array(g_);ok=np.isfinite(y)&np.isfinite(h);y,h,g_=y[ok],h[ok],g_[ok]
        W['n']+=1;W['few frames']+=len(y)<12;W['lid still']+=len(y)>=12 and h.std()<2
        if len(y)<12 or h.std()<2:continue
        y=y-np.median(y);B_=np.c_[np.ones(len(h)),h-h.mean(),g_-g_.mean()];co=np.linalg.lstsq(B_,y,rcond=None)[0];y=y-co[2]*(g_-g_.mean());i=np.argsort(h);n=len(h)//3;lo,hi=i[:n],i[-n:];R.append((np.polyfit(h,y,1)[0],np.median(y[lo])-np.median(y[hi]),h[lo].mean(),h[hi].mean(),y.std()))
    R=np.array(R);print(dict(W))
    if len(R)<5:print(nm,"moments",len(R));continue
    B=[np.median(rng.choice(R[:,1],len(R))) for _ in range(2000)];print("%-32s %d moments, lid %.0f px -> %.0f px above the edge: edge moves %+.2f px (95%% %+.2f..%+.2f), same sign %d, usual size %.2f, scatter in a moment %.2f"%(nm,len(R),np.median(R[:,3]),np.median(R[:,2]),np.median(R[:,1]),*np.percentile(B,[2.5,97.5]),(np.sign(R[:,1])==np.sign(np.median(R[:,1]))).sum(),np.median(abs(R[:,1])),np.median(R[:,4])))
    c=R[R[:,2]<60]
    if len(c)>3:print("      lid closer than 60 px: %d moments, moves %+.2f, usual size %.2f"%(len(c),np.median(c[:,1]),np.median(abs(c[:,1]))))
