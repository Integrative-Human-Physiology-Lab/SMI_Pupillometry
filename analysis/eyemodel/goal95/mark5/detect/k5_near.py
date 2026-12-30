# (1) fine tune within a small range round Valentin's saved setting (frame 22); (2) can another lamp throw the SAME shadow? sliders free, distance to his shadow in px
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from k5_band import *
H=np.array([2.4,6,-1.2,.4,-1.]);f=42721;P0=[q for q in th(f,H,"near")]
def sc2(g,k,lamp,dx=0):
    A=O[g];m=mp(g,th(g,k,lamp,dx));b=BAND&A["ok"];x=(m-cv2.GaussianBlur(m*A["w"],(0,0),14)/A["W"])[b];y=(A["d"]-cv2.GaussianBlur(A["d"]*A["w"],(0,0),14)/A["W"])[b];x=x-x.mean();y=y-y.mean();return float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()+1e-9))
def same(k,lamp):
    d=[np.hypot(*(a-b).T) for a,b in zip(th(f,k,lamp),P0)];d=np.concatenate(d);return float(np.nanmean(np.where(np.isfinite(d),d,200.)))
def climb(fn,k,st,lo,hi,n,seed):
    r=np.random.default_rng(seed);v=fn(k)
    for i in range(n):
        q=np.clip(k+st*r.normal(size=5)*(r.random(5)<.6),lo,hi);w=fn(q)
        if w>v:v,k=w,q
        if i%200==199:st=st*.6
    return v,k
def j1(a):s,dx=a;R=np.array([.8,.8,.8,.8,3.]);return (dx,)+climb(lambda k:np.mean([sc2(g,k,"near",dx) for g in(42721,)]),H.copy() if s==0 else np.clip(H+R*np.random.default_rng(s).uniform(-1,1,5),LO,HI),R/3,np.maximum(LO,H-R),np.minimum(HI,H+R),800,s)
def j2(a):l,s=a;r=np.random.default_rng(s);k=max((LO+(HI-LO)*r.random(5) for _ in range(600)),key=lambda k:-same(k,l));return (l,)+climb(lambda k:-same(k,l),k,np.array([1,1,1,1,4.]),LO,HI,1600,s)
if __name__=="__main__":
    with Pool(6) as P:A=P.map(j1,[(s,0) for s in range(6)]+[(s,dx) for dx in(30,-30,60,-60) for s in range(3)]);B=P.map(j2,[(l,s) for l in("near","far","temporal") for s in range(6)])
    print("his setting: "," ".join("%d:%.2f"%(g-42699,sc2(g,H,"near")) for g in FR))
    for dx in(0,30,-30,60,-60):
        v=max((a for a in A if a[0]==dx),key=lambda a:a[1]);print("fine tuned, clump moved %+d: %.2f"%(dx,v[1]),np.round(v[2],1).tolist(),"others"," ".join("%d:%.2f"%(g-42699,sc2(g,v[2],"near",dx)) for g in FR))
    best=np.round(max((a for a in A if a[0]==0),key=lambda a:a[1])[2],1);FA={}
    for l in("near","far","temporal"):
        v=max((b for b in B if b[0]==l),key=lambda b:b[1]);FA[l]=v[2];print("same shadow with lamp %-8s: %.1f px off on average"%(l,-v[1]),np.round(v[2],1).tolist(),"score %.2f"%sc2(f,v[2],l))
    json.dump(dict(best=best.tolist(),same={l:np.round(k,2).tolist() for l,k in FA.items()}),open("detect/k5_near.json","w"))
    g=cv2.imread("f/42721.png",0)[:,:787].astype(float);z=2;x0,y0,x1,y1=60,400,480,720;c=cv2.resize(cv2.cvtColor(np.clip((g-8)*1.7,0,255).astype(np.uint8),8)[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=2);T=[]
    for n,l,k in(("frame 22",None,None),("your saved setting, lamp near","near",H),("fine-tuned, lamp near","near",best),("same shadow tried with lamp far","far",FA["far"])):
        e=c.copy()
        if l:
            for q in th(f,k,l):q=q[np.isfinite(q).all(1)];cv2.polylines(e,[np.round((q-[900+x0,y0])*z).astype(np.int32)],False,(255,220,60),1,16)
        cv2.putText(e,n,(8,24),0,.7,(0,0,0),4,16);cv2.putText(e,n,(8,24),0,.7,(80,255,255),2,16);T.append(e)
    cv2.imwrite("nets/k_shadow_clip5_frame22.png",np.vstack([np.hstack(T[:2]),np.hstack(T[2:])]))
