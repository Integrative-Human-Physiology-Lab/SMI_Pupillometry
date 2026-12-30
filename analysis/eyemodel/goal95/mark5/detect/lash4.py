# lash3 + the simple rule (thin or very dark) for the thick clumps, without the iris border, glints and loose pieces below the lashes
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,views as V
import lash3 as A
from sd_label2 import parts,lines,FR
from sd_final import P_
def img(f):return np.ascontiguousarray(cv2.imread(f"f/{f}.png",0)[:,:787])
def lash(f,g=None,given=True,rule=True,iris=True,mem=True):
    g=img(f) if g is None else g;m=A.lash(f,given=given,loose=False,mem=mem)
    if rule:
        r=parts(g)["lash"].copy()
        if iris:
            p=np.nanmedian(P_[max(f-1,0):f+2],0)-np.array([900,0])
            if np.isfinite(p).all():
                y,x=np.mgrid[0:1080,0:787];d=np.hypot(x-p[0],y-p[1]);near=cv2.dilate(m.astype(np.uint8),np.ones((25,25)))>0;r&=~((d<410)&~near)
        m|=r
    m&=~(cv2.dilate((g>225).astype(np.uint8),np.ones((9,9)))>0)|(cv2.blur(g,(41,41))>150)
    k,L,S,_=cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if k<2:return m
    b=1+int(S[1:,4].argmax());big=L==b;low=np.where(big.any(0),1079-big[::-1].argmax(0),-1);ok=np.zeros(k,bool);ok[b]=True
    for q in range(1,k):
        if q==b or S[q,4]<80:continue
        l=low[S[q,0]:S[q,0]+S[q,2]];l=l[l>=0];ok[q]=len(l)==0 or S[q,1]+S[q,3]*.5<np.median(l)
    return ok[L]
if __name__=="__main__":
    import json
    H=A.HV;c2=[int(f) for f in H];K={}
    for f in c2:
        c=np.zeros((1080,787),np.uint8)
        for l in H[str(f)].values():
            for p in l:cv2.polylines(c,[np.round(np.array(p)[:,:2]-[900,0]).astype(np.int32)],False,1,1)
        K[f]=c>0
    c5=[f for f in FR if lines(f) is not None]
    old={f:np.load(f"detect/maps/sb_{f}.npz")["lash"] for f in c2+c5};box=np.zeros((1080,787),bool);box[480:720,100:260]=1
    for t,kw in(("networks, one frame",dict(given=False,rule=False,mem=False)),("+ memory",dict(given=False,rule=False)),("+ simple rule",dict(given=False,iris=False)),("+ no iris border",dict(given=False)),("+ K/T and traced given",dict())):
        a=[lash(f,**kw)[K[f]].mean() for f in c2];M={f:lash(f,**kw) for f in c5};b=[M[f][lines(f)].mean() for f in c5];s=[(M[f]&box&~(cv2.dilate(lines(f).astype(np.uint8),np.ones((13,13)))>0)).sum() for f in c5]
        print("%-24s clip 2 K/T found %.0f %% (worst %.0f) | clip 5 traced found %.0f %% (worst %.0f) | green px in K's shadow box %.0f"%(t,100*np.mean(a),100*min(a),100*np.mean(b),100*min(b),np.mean(s)),flush=True)
    a=[old[f][K[f]].mean() for f in c2];print("page view now (traced given in clip 5): clip 2 K/T %.0f %% (worst %.0f)"%(100*np.mean(a),100*min(a)),"| box %.0f"%np.mean([(old[f]&box&~(cv2.dilate(lines(f).astype(np.uint8),np.ones((13,13)))>0)).sum() for f in c5]))
    T=[]
    for f in(50010,42613,42620,42623,42640,42975,42709,42721):
        g=img(f);q=cv2.cvtColor(np.clip((g.astype(float)-8)*1.7,0,255).astype(np.uint8),8);h=[q]
        for m,t in((np.load(f"detect/maps/sb_{f}.npz")["lash"],"page now"),(lash(f),"new")):o=q.astype(float);o[m]=o[m]*.55+np.array([60,220,60])*.45;o=o.astype(np.uint8);cv2.putText(o,f"{t} {f}",(8,790),0,.8,(80,255,255),2);h.append(o)
        T.append(np.hstack(h)[330:800])
    cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(T),None,fx=.6,fy=.6,interpolation=3))
