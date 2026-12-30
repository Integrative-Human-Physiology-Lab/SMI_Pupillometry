import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from kt5 import *
import boost2 as Bo
o=json.load(open("live.json"));f=o["frame"] if o["clip"]==5 else 42711;k=(o.get("cast") or {}).get("knobs") or {};T5=json.load(open("detect/trident5.json"));X=json.load(open("detect/long5.json"));print("frame",f-42699,"lamp",k.get("lamp"),"knobs",{a:k[a] for a in k if a[0]=="L" or a=="T"})
def sh(f,n,E,long=True,lamp=None):
    q=np.array(T5[str(f)][n]);m=len(q)-1
    if long and n in X[str(f)]:q=np.vstack([q,X[str(f)][n]])
    s=np.arange(len(q))/m;h=np.maximum(0,E["h0"]+(E["h1"]-E["h0"])*s+4*s*(1-s)*E["hm"]);return q,h,cast(q,h,E["up"],lamp or k["lamp"])
r=Bo.make(f);M=cv2.GaussianBlur(np.where(r["b"],1,r["g"]).astype(np.float32),(0,0),2);s_=cv2.imread(f"v/shadowboost/{f}.png");g=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(np.minimum(cv2.imread(f"f/{f}.png",0),190)),8);I=[g,s_]
C_={"18":(80,255,80),"?":(255,200,60),"19":(80,255,255)}
for n in("18","?","19"):
    if "L"+n not in k:continue
    q,h,c=sh(f,n,k["L"+n]);ok=np.isfinite(c).all(1);c=c[ok];i=np.round(c-[900,0]).astype(int);inb=(i[:,0]>=0)&(i[:,0]<787)&(i[:,1]>=0)&(i[:,1]<1080);cov=np.array([r["b"][b,a] if z else True for (a,b),z in zip(i,inb)]);print(n,"lash height root %.1f, traced tip %.1f, long tip %.1f mm"%(h[0],k["L"+n]["h1"],h[-1]),"| shadow from",(c[0]-[900,0]).round(),"to",(c[-1]-[900,0]).round(),"| offset lash->shadow at tip",(c[-1]-q[ok][-1]).round(),"| under lashes or lid %.0f %%"%(100*cov.mean()))
    for w in I:
        cv2.polylines(w,[np.round((q-[900,0])*16).astype(np.int32)],False,(217,122,255),1,16,4);cv2.polylines(w,[np.round((c-[900,0])*16).astype(np.int32)],False,C_[n],2,16,4)
# right lash with the root fixed at 1.36: which tip height puts its shadow on something dark? (clear pixels only), frames 12-23
print("right lash, root 1.36, darkness % of the clear part (and how much is clear), frames 12-23");
B_={}
for ff in range(42711,42723):r=Bo.make(ff);B_[ff]=(cv2.GaussianBlur(np.where(r["b"],1,r["g"]).astype(np.float32),(0,0),2),r["b"])
for up in(-4,-1,2):
    for h1 in(1.4,2,2.5,3,3.5,4,5,6):
        v=[];cl=[]
        for ff,(M,bd) in B_.items():
            _,_,c=sh(ff,"19",dict(h0=1.36,h1=h1,hm=0,up=up),lamp="near");i=np.round(c[np.isfinite(c).all(1)]-[900,0]).astype(int);i=i[(i[:,0]>=0)&(i[:,0]<787)&(i[:,1]>=0)&(i[:,1]<1080)];b_=bd[i[:,1],i[:,0]];cl.append((~b_).mean());v+=(1-M[i[:,1],i[:,0]])[~b_].tolist()
        print("lamp %+d tip %.1f: %.1f (%.0f)"%(up,h1,100*np.mean(v) if v else np.nan,100*np.mean(cl)),end=" | ")
    print()
cv2.imwrite("nets/chk.png",np.hstack([cv2.resize(w[380:900,180:787],None,fx=1.4,fy=1.4,interpolation=2) for w in I]))
