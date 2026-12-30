# #135: one lash set and one clump list per tracked stretch of a clip, never per frame. All frames are lined up on the stretch's common picture (page tracking); lines and every version (path / end) are found there on the even frames, dropped if the odd frames do not show them; the same set is carried back to every frame.
import sys,json,os,re,glob,pickle;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,lash_all as L
from clumps2 import ov
V=L.V;G=V.G;y,x=np.mgrid[0:1080,0:787].astype(np.float32);SH=.10
def back(q,f):u,v=V.field(2*L.IX[f],(q[None,:,0]+900).astype(np.float32),q[None,:,1].astype(np.float32));return np.c_[u[0]-900,v[0]]   # common picture -> frame
def fwd(q,f):u,v=V.field(2*L.IX[f]+1,(q[None,:,0]+900).astype(np.float32),q[None,:,1].astype(np.float32));return np.c_[u[0]-900,v[0]]
def stretches():
    o=[]
    for c in range(5):
        S={}
        for q,f in V.L:
            if q==c and G["state"][L.IX[f]]:S.setdefault(int(G["state"][L.IX[f]]),[]).append(f)
        o+=[(c,s,I) for s,I in S.items()]
    return o
def mean(I):
    o=[0,0,0,0]
    for f in I:
        u,v=V.field(2*L.IX[f],x+900,y);u=(u-900).astype(np.float32);v=v.astype(np.float32);ok=((u>2)&(u<784)&(v>2)&(v<1077)).astype(np.float32)
        for k,n in enumerate((f"f/{f}.png",f"v/ucs/{f}.png",f"v/lashnet2/{f}.png")):
            a=L.rd(n);a=np.minimum(a,200) if k==0 else a;o[k]=o[k]+cv2.remap(a,u,v,1,borderMode=1)*ok
        o[3]=o[3]+ok
    n=np.maximum(o[3],1);return [o[k]/n for k in range(3)]+[o[3]/len(I)]
def lids(I):
    P=[]
    for f in I[::2]:a,b=L.lidband(f);P.append([fwd(np.c_[np.arange(0,787,6.),q[::6]],f) for q in(a,b)])
    g=np.arange(787);h=lambda k:np.nanmedian([np.interp(g,p[k][np.argsort(p[k][:,0]),0],p[k][np.argsort(p[k][:,0]),1]) for p in P],0);return h(0),h(1)
def evid(T):                 # line evidence (picture ridge + both networks) of the frames NOT used to find the lines
    A,U,N,w=T;b=cv2.GaussianBlur(A,(0,0),14);F=np.clip(A/np.maximum(b,15)*100,0,150).astype(np.float32);m=(w>.5)&(A<150);n=lambda a:L.nrm(L.ridge(a.astype(np.float32)),m);return cv2.GaussianBlur((n(F)+n(150-np.clip(U,0,255)*150/255)+n(150-np.clip(N*1.2,0,255)*150/255))/3*m,(0,0),1.).astype(np.float32)
def val(E,q,k):p=q[-k:].astype(np.float32);return float(np.mean(cv2.remap(E,p[None,:,0],p[None,:,1],1)[0]))
def build(I):
    A,U,N,w=mean(I[::2]);T=mean(I[1::2] or I);up,lo=lids(I);gap=np.median((lo-up)[350:]);lo=lo-25 if gap>110 else np.maximum(lo-25,up+330);zone=(y>up[None]-45)&(y<lo[None])&(w>.5)
    z=(((U>40)|(N>40))&zone).astype(np.uint8);k,Lb,S,_=cv2.connectedComponentsWithStats(cv2.dilate(z,np.ones((15,15))));ok=np.zeros(k,bool);ok[1:]=S[1:,4]>3000;band=(cv2.dilate(ok[Lb].astype(np.uint8),np.ones((25,25)))>0)&zone;m=band&(A<150)&~(cv2.dilate((A>190).astype(np.uint8),np.ones((7,7)))>0)
    b=cv2.GaussianBlur(A,(0,0),14);F=np.clip(A/np.maximum(b,15)*100,0,150).astype(np.float32);E=(L.nrm(L.ridge(F),m)+L.nrm(L.ridge(150-np.clip(U,0,255)*150/255),m)+L.nrm(L.ridge(150-np.clip(N*1.2,0,255)*150/255),m))/3;E=np.where(m,E,0).astype(np.float32)
    P,c=L.pieces(E);EV=evid(T);O=[]
    for root,p in L.walk(P):
        q=L.line(P,p)
        if len(q)<18:continue
        l=P[p[-1][0]][2];k=val(EV,q,max(int(l/2),6));O.append(dict(root=root[0],q=q,c=k,ok=k>.30))
    R={}
    for o in O:
        if o["ok"]:R.setdefault(o["root"],[]).append(o)
    H=[dict(q=max(v,key=lambda o:len(o["q"]))["q"],all=[o["q"] for o in v]) for v in R.values()];return A,up,H,len(O)
def group(H):
    n=len(H);lab=list(range(n))
    for i in range(n):
        for j in range(i):
            if ov(H[i]["q"],H[j]["q"])>SH:a,b=lab[i],lab[j];lab=[b if t==a else t for t in lab]
    return lab
def near(q,P,d=8):P=np.vstack(P);return float((np.hypot(q[:,None,0]-P[None,:,0],q[:,None,1]-P[None,:,1]).min(1)<d).mean())
if __name__=="__main__":
    B={};M=json.load(open("marks.json"));print({k:(v.get("name"),[int(f)-42699 for f in v["keys"]][:6]) for k,v in M.items() if isinstance(v,dict) and v.get("kind")=="lash" and "keys" in v});T=[]
    for c,s,I in stretches():
        A,up,H,n=build(I);lab=group(H);B[c,s]=dict(frames=I,H=H,lab=lab);k=[len(h["all"]) for h in H];u=[l for l in set(lab) if lab.count(l)>1];print("clip",c+1,"stretch",I[0],I[-1],"| lashes",len(H),"versions kept",sum(k),"of",n,"combinations 10^%.0f"%np.log10(k).sum(),"| clumps",len(u),"sizes",sorted([lab.count(l) for l in u]),flush=True)
        if c in(1,4):
            d=cv2.cvtColor(np.clip((A-8)*1.7,0,255).astype(np.uint8),8);d=cv2.resize(d,None,fx=1.6,fy=1.6,interpolation=2);e=d.copy();u.sort(key=lambda l:min(h["q"][:,0].mean() for h,t in zip(H,lab) if t==l))
            for i,(h,l) in enumerate(zip(H,lab)):
                col=(170,170,170) if l not in u else tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(u.index(l)*47)%180,220,255]]]),cv2.COLOR_HSV2BGR)[0,0])
                for q in h["all"]:cv2.polylines(e,[np.round(q*1.6*16).astype(np.int32)],False,col,2,16,4)
            y0=int(np.median(up[200:600])*1.6-110);T.append(np.hstack([d,e])[max(y0,0):max(y0,0)+560])
    pickle.dump(B,open("detect/clipset.pkl","wb"));cv2.imwrite("nets/chk.png",np.vstack([t[:560] for t in T]))
