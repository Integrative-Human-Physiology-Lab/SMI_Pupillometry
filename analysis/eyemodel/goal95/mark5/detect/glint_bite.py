# nasal lamp's glint: brightness per frame, and whether a lash covers it in the picture. dim + not covered = lash (or lid) on the lamp's path
import json,numpy as np,cv2,pickle,os;from multiprocessing import Pool
ZP=np.load("../../../fullrec/frames.npz",allow_pickle=True)["pupil_full"]
def one(a):
    src,grp,f=a;cv2.setNumThreads(1);I=cv2.imread(f"{src}/f/{f}.png" if src!="." else f"f/{f}.png",0);p=ZP[f]
    if I is None or not np.isfinite(p[0]):return None
    x0,y0=p[0]-900,p[1];m=np.zeros(I.shape,np.uint8);yy,xx=np.mgrid[:I.shape[0],:I.shape[1]];m[(xx<x0+330)&(xx>x0+20)&(abs(yy-y0)<200)]=1;t=((I>150)&(m>0)).astype(np.uint8);k,L,s,c=cv2.connectedComponentsWithStats(t);o=[(s[j,4],*c[j],s[j,2],s[j,3]) for j in range(1,k) if 25<s[j,4]<3000]
    n=cv2.imread(f"{src}/net/{f}.png" if src!="." else f"v/lashnet2/{f}.png",0);return src,grp,f,x0,y0,[(float(q[0]),float(q[1]),float(q[2]),float(I[max(0,int(q[2])-14):int(q[2])+15,max(0,int(q[1])-14):int(q[1])+15].astype(float).clip(60).sum()-60*29*29),float(n[max(0,int(q[2])-14):int(q[2])+15,max(0,int(q[1])-14):int(q[1])+15].max()) if n is not None else -1) for q in o]
if __name__=="__main__":
    J=[(".",c,f) for c,f in json.load(open("frames.json"))]+[(d,d+str(k),f) for d in("new","new2") for k,f in json.load(open(d+"/frames.json"))]
    with Pool(2) as p:R=[r for r in p.map(one,J,chunksize=32) if r]
    G={}
    for r in R:G.setdefault((r[0],r[1]),[]).append(r)
    ev=[];tot=0
    for g,q in G.items():
        rel=[(b[1]-r[3],b[2]-r[4]) for r in q for b in r[5]]
        if len(rel)<8:continue
        rel=np.array(rel);d=(np.hypot(rel[:,None,0]-rel[None,:,0],rel[:,None,1]-rel[None,:,1])<25).sum(1);c=np.median(rel[np.hypot(*(rel-rel[d.argmax()]).T)<25],0);T=[]
        for r in q:
            b=[x for x in r[5] if np.hypot(x[1]-r[3]-c[0],x[2]-r[4]-c[1])<40];b=max(b,key=lambda x:x[3]) if b else None;T.append((r[2],b[3] if b else 0.,b[4] if b else np.nan,b[1] if b else r[3]+c[0],b[2] if b else r[4]+c[1]))
        T=np.array(T);ref=np.percentile(T[:,1],80);T[:,1]/=max(ref,1);tot+=len(T);ev.append((g,c,T))
    A=np.concatenate([t for *_,t in ev]);print(len(ev),"groups,",tot,"frames | glint missing %.1f%%"%(100*(A[:,1]==0).mean()));v=A[A[:,1]>0]
    for lo,hi in((0,.3),(.3,.6),(.6,.8),(.8,1.2),(1.2,9)):w=v[(v[:,1]>=lo)&(v[:,1]<hi)];print("brightness %.1f-%.1f: %d frames, lash seen on it in the picture %d, clear %d"%(lo,hi,len(w),(w[:,2]>60).sum(),(w[:,2]<=60).sum()))
    for g,c,t in ev:
        d=(t[:,1]>0)&(t[:,1]<.75)&~(t[:,2]>60);m=t[:,1]==0
        if d.sum()>=2:print(g,"glint at %.0f,%.0f from pupil"%tuple(c),"dim but clear:",[(int(x[0]),round(x[1],2)) for x in t[d]][:8],"missing",int(m.sum()))
    pickle.dump(ev,open("detect/glint_bite.pkl","wb"))
