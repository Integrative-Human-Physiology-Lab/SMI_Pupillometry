"""our WhiskEras version (strand_trace.py) on the LOW LID frames. added from the original: contrast raise and enlargement before line finding; ours: several widths.
the short stretch of low frames is laid on one frame by one affine map each. variants are chosen ONLY by how well lines come back in another blink against the same lines moved sideways. Valentin's blind marks are never read here.
run from mark5: python detect/low_strands.py"""
import sys,json,pickle,os,numpy as np,cv2
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))));import lashdata as LD
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect");sys.path.insert(0,LD.CODE+"blend")
import strand_trace as S
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
FR=json.load(open("frames.json"));Fs={c:[f for k,f in FR if k==c] for c in range(5)};T=np.load("../../blend/top.npz");TOP={int(f):t for f,t in zip(T["f"],T["top"])}
ST={"main":(2,(46,47,48,49,50,51,52),49),"other":(1,(20,21),20),"third":(0,(28,29,30,31,32),30)}
VAR={"as it was":dict(w=(2.2,),cl=0,up=1),"contrast":dict(w=(2.2,),cl=2.,up=1),"widths":dict(w=(1.6,2.6,4.),cl=0,up=1),"contrast+widths":dict(w=(1.6,2.6,4.),cl=2.,up=1),"contrast+widths+enlarged":dict(w=(1.6,2.6,4.),cl=2.,up=2)}
R0=S.ridges
def img(f):return cv2.imread(f"f/{f}.png",0)
def rid(I,o):
    J=I.astype(np.float32)
    if o["cl"]:J=cv2.createCLAHE(o["cl"],(8,8)).apply(np.clip(J,0,255).astype(np.uint8)).astype(np.float32)
    u=o["up"];J=cv2.resize(J,None,fx=u,fy=u,interpolation=cv2.INTER_CUBIC) if u>1 else J;P=d=s=None
    for w in o["w"]:
        p,e,t=R0(J,w*u,.35);p=(p+.5)/u-.5
        if P is None:P,d,s=p,e,t;continue
        if not len(p) or not len(P):continue
        q,j=cKDTree(P).query(p);k=(q>3)|(np.abs((e*d[j]).sum(1))<.8);P,d,s=np.r_[P,p[k]],np.r_[d,e[k]],np.r_[s,t[k]]
    return P,d,s
def geo(name):
    from inventory import align
    c,I,r=ST[name];F=[Fs[c][i] for i in I];ref=Fs[c][r];lid=cv2.GaussianBlur(TOP[ref][:787].astype(np.float32)[None],(0,0),8)[0];m=np.array([400.,850.]);C=[];cc=[]
    for f in F:
        W,q=(np.float32([[1,0,0],[0,1,0]]),1.) if f==ref else align(f,ref);A=W[:,:2].astype(float);C.append(np.vstack([A.T,(A@m+W[:,2])[None]]));cc.append(float(q))
    return dict(F=F,t0=F.index(ref),lid=lid,m=m,C=C,cc=cc,ref=ref)
def job(a):
    name,v,G=a;o=VAR[v];S.ridges=lambda I,*_:rid(I,o);fs=S.frame_strands;k=[i for i,q in enumerate(G["cc"]) if q>.6];g={**G,"C":[G["C"][i] for i in k]};im=[img(G["F"][i]) for i in k]
    A=[fs(I,g,t,5,782) for t,I in enumerate(im)];return name,v,S.bridge(S.consensus(A),g,im),len(k)
def tang(x):t=np.gradient(x,axis=0);return t/np.maximum(np.hypot(*t.T),1e-6)[:,None]
def sup(x,P,t=4.):
    if not P:return 0.
    Q=np.concatenate(P);D=np.concatenate([tang(p) for p in P]);d,j=cKDTree(Q).query(x);return ((d<t)&(np.abs((tang(x)*D[j]).sum(1))>np.cos(np.radians(20)))).mean()
if __name__=="__main__":
    from inventory import align,inv
    with ProcessPoolExecutor(8) as ex:
        G=dict(zip(ST,ex.map(geo,ST)))
        for n in G:print(n,"frame",G[n]["ref"],"fit of the neighbours",np.round(G[n]["cc"],2).tolist())
        O={}
        for n,v,s,k in ex.map(job,[(n,v,G[n]) for n in ST for v in VAR]):O[n,v]=[c for c,_ in s];print(f"{n:6s} {v:26s} frames {k} lines {len(s)}",flush=True)
        r=G["main"]["ref"];MP={n:ex.submit(align,G[n]["ref"],r).result() for n in("other","third")}
    y=G["main"]["lid"];b=np.polyfit(np.arange(787),y,1)[0];t=np.array([1.,b])/np.hypot(1,b)
    for n in MP:print(n,"laid on main, fit %.2f"%MP[n][1])
    for v in VAR:
        a=O["main",v]
        for n in MP:
            P=[inv(MP[n][0],c) for c in O[n,v]];h=[sup(c,P) for c in a];w=[len(c) for c in a];k=[[sup(c+t*d,P) for c in a] for d in(-26,-18,-10,10,18,26)]
            print(f"{v:26s} comes back in {n}: {np.average(h,weights=w):.2f} of the length | moved sideways mean {np.mean([np.average(q,weights=w) for q in k]):.2f}, best {max(np.average(q,weights=w) for q in k):.2f}")
    pickle.dump(dict(G=G,O=O,MP=MP),open("nets/low_strands.pkl","wb"));print("LOWDONE")
