# geometry only: streak spot + light + lash height -> where the lash point is seen, and how fast its shadow moves against the lid. Kept: lash point seen on the detected lash band of that frame, speed inside the measured range
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from layer import *
import layer
def rx(P,a,C):a=np.radians(a);q=P-C;c,s=np.cos(a),np.sin(a);return np.stack([q[:,0],c*q[:,1]-s*q[:,2],s*q[:,1]+c*q[:,2]],-1)+C
def caster(S,L,h,C):   # point on the line streak -> light at height h
    v=L-S;v/=np.linalg.norm(v,axis=1)[:,None];q=S-C;b=(q*v).sum(1);return S+v*(-b+np.sqrt(b*b-(q*q).sum(1)+(12+h)**2))[:,None]
ini() if __name__=="__main__" else None;LG=G["L"];__name__=="__main__" and print("lamps",{k:np.round(v,1).tolist() for k,v in LG.items()})
HS=np.arange(1,10.1,.5);CASE={"clip 1":(50033,1.1,1.45),"clip 2":(42617,1.1,1.8),"clip 5":(42712,1.1,1.3)}
def ev(f,L,h):
    d=layer.Dt[f];C=d["ball"];dk=(d["D"].astype(float)>3)&d["ok"];y,x=np.nonzero(dk);k=np.hypot(x*2-np.median(x)*2,0)<9e9;P=np.c_[x,y][k][::7]*2.;S=lift(P,np.zeros(len(P)),C);X=caster(S,L,h,C);u=proj(X);b=np.zeros((1080,787),np.uint8);xy=np.clip(d["xy"].astype(int),0,[786,1079]);b[xy[:,1],xy[:,0]]=1;b=cv2.dilate(b,np.ones((13,13)));i=np.round(u).astype(int);g=(i[:,0]>=0)&(i[:,0]<787)&(i[:,1]>=0)&(i[:,1]<1080);on=np.zeros(len(u),bool);on[g]=b[i[g,1],i[g,0]]>0
    lid=d["xy"][::40];LP=lift(lid,np.maximum(1.36+.6*d["d"][::40],.1),C);ml=np.median(proj(rx(LP,-1,C))-proj(LP),0);s2=cast(rx(X,-1,C),L,C);ms=np.nanmedian((s2-P)[on],0) if on.sum()>20 else [np.nan]*2;return on.mean(),ms[1]/ml[1] if ml[1] else np.nan
for nm,L in ([] if __name__!='__main__' else list(LG.items()))+[("free az %d el %d"%(a,e),None) for e in(0,20,40) for a in(-60,-30,0,30,60) if __name__=='__main__']:
    if L is None:a,e=int(nm.split()[2]),int(nm.split()[4]);L=light(a,e,60)
    L=np.asarray(L,float);o=[]
    for c,(f,lo,hi) in CASE.items():
        R=[(h,*ev(f,L,h)) for h in HS];ok=[h for h,w,s in R if w>.3 and lo<=s<=hi];m=max(R,key=lambda r:r[1]);o.append("%s: heights %s (best on-lash %.0f%% at %.1f mm, speed %.2f)"%(c,"%.1f-%.1f"%(min(ok),max(ok)) if ok else "none",100*m[1],m[0],m[2]))
    print("%-18s"%nm," | ".join(o))
