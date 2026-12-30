# K strands and trident lines for every frame of clip 2. Carried lines are put on the picture: small offset at the root and at the tip that makes the line darkest against both sides. ok = darker than both sides there.
import sys,json,numpy as np,cv2;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from lash5 import prof,centre,rs
R=json.load(open("detect/allframes.json"));S=json.load(open("detect/strands.json"));B=json.load(open("toolbox/test_before.json"));D=json.load(open("detect/trident_long.json"));L5=json.load(open("detect/lash5.json"))
c=lambda q:np.array(q,float)-[900,0];GG={}
def g_(f):
    if f not in GG:GG[f]=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1.2)
    return GG[f]
OFF=np.arange(-10,10.1,1);DD=np.arange(-16,16.1,.5)
def cmap(f,q):        # contrast (%) at every offset along the line: darker than both sides 5 px away
    v,n=prof(g_(f),q,DD);i=lambda o:np.round((OFF+o+16)/.5).astype(int);m=v[:,i(0)];return (np.minimum(v[:,i(5)],v[:,i(-5)])-m)/np.maximum(m,20)*100,n
def snap(f,q,mx=5,pen=.25):
    q=rs(q,max(int(np.hypot(*np.diff(q,axis=0).T).sum()/4),8));C,n=cmap(f,q);u=np.linspace(0,1,len(q));C=np.clip(C,-6,14);best=None;k=np.arange(len(q))
    for a in np.arange(-mx,mx+.1,1):
        for b in np.arange(-mx,mx+.1,1):
            o=a*(1-u)+b*u;s=C[k,np.round(o+10).astype(int)].mean()-pen*(abs(a)+abs(b))/2-.15*abs(a-b)
            if best is None or s>best[0]:best=(s,o,C[k,np.round(o+10).astype(int)].mean())
    return q+best[1][:,None]*n,float(best[2]),float(C[:,10].mean())
def aff(P,Q):         # similarity from the strands of one frame to the next
    p=np.vstack([rs(x,12) for x in P]);q=np.vstack([rs(x,12) for x in Q]);M=cv2.estimateAffinePartial2D(p.astype(np.float32),q.astype(np.float32),method=cv2.LMEDS)[0];return lambda z:z@M[:,:2].T+M[:,2]
def cut(l,r):return np.vstack([l,r[(np.hypot(*(r-l[-1]).T)>2)]]) if len(r) else l
out={};car={}
for f,r in R.items():
    if r["g"]:car[f]=[c(q) for q in r["g"]]
car["42648"]=[(rs(a,20)+rs(b,20))/2 for a,b in zip(car["42647"],car["42649"])]
for f in S:car[f]=[c(q["p"]) for q in S[f]["g"]]
T={f:{"18":c(B[f]["68"]),"?":c(D[f]["?"]),"19":c(D[f]["19"])} for f in S}
for f in map(str,range(42636,42650)):
    t=R[f]["t"];T[f]={k:c(t[k]) for k in("18","?","19")}|{k+"d":c(t[k+"d"]) for k in("18","?","19")}
rep={}
for f in map(str,list(range(42612,42627))+list(range(42636,42651))):
    old=f in S;g=[];q_=[];o0=[]
    for i,p in enumerate(car[f]):
        if i==7 and f in L5:p=c(L5[f]);C,_=cmap(f,rs(p,40));g.append(p);q_.append(float(np.clip(C[:,10],-6,14).mean()));o0.append(q_[-1]);continue
        if old:C,_=cmap(f,rs(p,20));g.append(p);q_.append(float(np.clip(C[:,10],-6,14).mean()));o0.append(q_[-1])
        else:z,a,b=snap(f,p);g.append(z);q_.append(a);o0.append(b)
    out[f]=dict(g=g,q=q_);rep[f]=[float(np.mean(o0)),float(np.mean(q_))]
    if f not in T:
        prev=str(int(f)-1);m=aff(car[prev],car[f]);T[f]={}
        for k,p in T[prev].items():
            z,a,b=snap(f,m(p),6);T[f][k]=z;rep[f]+=[k,round(b,1),round(a,1)]
    if f=="42626" :pass
if __name__=="__main__":
    for f in out:print(int(f)-42608,"K contrast carried %.1f fitted %.1f"%tuple(rep[f][:2]),"strands not seen:",[i+1 for i,x in enumerate(out[f]["q"]) if x<1.5],rep[f][2:])
    json.dump({f:dict(g=[(rs(q,20)+[900,0]).round(1).tolist() for q in o["g"]],q=[round(x,1) for x in o["q"]],T={k:(rs(q,30)+[900,0]).round(1).tolist() for k,q in T[f].items()}) for f,o in out.items()},open("detect/strands_all.json","w"))
    W=[]
    for f in("42620","42622","42624","42626","42636","42638","42644","42648","42650"):
        a=cv2.createCLAHE(3,(8,8)).apply(np.minimum(cv2.imread(f"f/{f}.png",0),170));y=int(np.mean([q[:,1].mean() for q in out[f]["g"]]));x0,x1,y0,y1=390,787,y-130,y+200;a=cv2.resize(cv2.cvtColor(a,8)[y0:y1,x0:x1],None,fx=2.1,fy=2.1,interpolation=2);b=a.copy()
        for i,q in enumerate(out[f]["g"]):cv2.polylines(b,[((q-[x0,y0])*2.1*16).astype(int)],False,(80,225,255) if out[f]["q"][i]>=1.5 else (60,110,150),1,16,4)
        for k,q in T[f].items():cv2.polylines(b,[((q-[x0,y0])*2.1*16).astype(int)],False,(217,122,255),1,16,4)
        cv2.putText(b,str(int(f)-42608),(8,34),0,1.1,(255,255,255),2);W.append(np.hstack([a,b]))
    cv2.imwrite("nets/chk.png",np.vstack([np.hstack(W[i:i+3]) for i in(0,3,6)]))
