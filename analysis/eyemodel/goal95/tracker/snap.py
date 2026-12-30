"""second pass after the tracker: each lash's own small offset (sideways, turn) from the found lines matched to it, smoothed over time (Gaussian, TAU frames, shrunk to 0).
test 1: leave the frame out, predict its found line. test 2: frames where NO line was found for the lash: is the picture darker at the corrected place? control for both: offsets taken from another lash of the same blink."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle,cv2,json
from scipy.ndimage import map_coordinates as MC
IM={}
def im(f):
    if f not in IM:IM[f]=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1)
    return IM[f]
def dk0(f,q):          # darkness exactly at the line, no search
    q=rt.res(np.asarray(q,float),24);d=rt.dirs(q);n=np.c_[-d[:,1],d[:,0]];w=np.arange(-7,8);P=q[:,None]+w[None,:,None]*n[:,None];v=MC(im(f),[P[...,1],P[...,0]],order=1,mode="nearest").mean(0);return min(v[:3].mean(),v[-3:].mean())-v[6:9].mean()
def resid(t):
    o={}
    for f,k in t["seen"].items():
        if f in t["h"] and k<len(S.C[f]):e,th,_=rt3.pair(np.asarray(t["h"][f]),rt.res(np.asarray(S.C[f][k]["pts"],float),NP));o[f]=(e,th)
    return o
def smooth(o,f,F,tau,leave=True):
    i=F.index(f);w=[];v=[]
    for g,x in o.items():
        if leave and g==f:continue
        d=abs(F.index(g)-i)
        if d<=3*tau+1:w.append(np.exp(-d*d/(2*tau*tau)));v.append(x)
    if not w:return np.zeros(2)
    w=np.array(w);return (w[:,None]*np.array(v)).sum(0)/(w.sum()+.3)
def fixed(t,F,tau):   # the corrected places, used by later steps
    o=resid(t);return {f:rt3.shift(np.asarray(h),*smooth(o,f,F,tau,False)) for f,h in t["h"].items()}
if __name__=="__main__":
    TT=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"))["TT"];cs=sorted(TT);rng=np.random.default_rng(2);A={tau:[] for tau in(.7,1.5,3,6)};B=[]
    for c in cs:
        F=list(rt.FF[c]);ts=TT[c];O=[resid(t) for t in ts]
        for j,(t,o) in enumerate(zip(ts,O)):
            for f,(e,th) in o.items():
                for tau in A:s=smooth(o,f,F,tau);x=smooth(O[(j+7)%len(ts)],f,F,tau);A[tau].append((c,abs(e),abs(e-s[0]),abs(e-x[0]),abs(th),abs(th-s[1]),abs(e)<20))
    print("sideways miss, px (map place has seen the frame, the correction has not)")
    for tau,a in A.items():
        a=np.array(a);u=np.array([[np.median(a[a[:,0]==c,k]) for k in(1,2,3)] for c in cs]);m=lambda k:np.percentile(a[:,k],[50,75,90]).round(1);print("tau %.1f | map"%tau,m(1),"corrected",m(2),"other lash's correction",m(3),"| turn, deg %.1f -> %.1f"%tuple(np.degrees([np.median(a[:,4]),np.median(a[:,5])])),"| better in %d of %d blinks"%((u[:,1]<u[:,0]).sum(),len(cs)))
    even=[c for i,c in enumerate(cs) if i%2==0];tau=min(A,key=lambda t:np.mean([r[2] for r in A[t] if r[0] in even]));a=np.array([r for r in A[tau] if r[0] not in even]);print("tau %.1f chosen on blinks %s; on the others: map"%(tau,[c+1 for c in even]),np.percentile(a[:,1],[50,75,90]).round(2),"corrected",np.percentile(a[:,2],[50,75,90]).round(2))
    for c in cs:
        F=list(rt.FF[c]);ts=TT[c];O=[resid(t) for t in ts]
        for j,(t,o) in enumerate(zip(ts,O)):
            for f in t["h"]:
                if f in t["seen"] or not any(abs(F.index(f)-F.index(g))<=2 for g in o):continue
                h=np.asarray(t["h"][f]);s=smooth(o,f,F,tau);x=smooth(O[(j+7)%len(ts)],f,F,tau)
                if abs(s[0])>1:B.append((c,dk0(f,h),dk0(f,rt3.shift(h,*s)),dk0(f,rt3.shift(h,-s[0],0)),dk0(f,rt3.shift(h,*x))))
    B=np.array(B);u=np.array([B[B[:,0]==c,1:].mean(0) for c in cs if (B[:,0]==c).any()]);print("no line found in the frame, correction over 1 px (%d cases): darkness map %.2f, corrected %.2f, corrected the wrong way %.2f, other lash's %.2f | corrected darker than map in %d of %d blinks"%(len(B),*B[:,1:].mean(0),(u[:,1]>u[:,0]).sum(),len(u)))
    json.dump(dict(tau=tau),open(S.K.G95+"tracker/snap.json","w"));print("SNAPDONE")
