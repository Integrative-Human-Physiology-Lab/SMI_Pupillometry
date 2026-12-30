# lash mask v3: Lash network + Curve network, each averaged over the neighbour frames after following the lashes (page's own tracking field), + traced lashes, + all K / T versions (clip 2), + very dark clumps on the white; loose pieces that hang on no lash are dropped
import sys,json,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,views as V
from sd_final import P_
from sd_label2 import lines
HV=json.load(open("detect/hairs.json"));IX={f:i for i,(c,f) in enumerate(V.L)};CL={f:c for c,f in V.L};y_,x_=np.mgrid[0:1080,0:787].astype(np.float32);NC={}
def net(f):
    if f not in NC:r=lambda v:cv2.imread(f"v/{v}/{f}.png",0)[:,:787].astype(np.float32);NC[f]=np.maximum(np.minimum(r("lashnet")/60,2),np.minimum(r("ucs")/60,2))
    return NC[f]
def follow(f,h):            # frame h's networks seen at frame f's lash positions
    i,j=IX[f],IX[h]
    if not(V.G["state"][i] and V.G["state"][j]):return None
    hx,hy=V.field(2*i+1,x_+900,y_);u,v=V.field(2*j,hx,hy);return cv2.remap(net(h),(u-900).astype(np.float32),v.astype(np.float32),1,borderValue=0)
def versions(f):
    c=np.zeros((1080,787),np.uint8)
    for k,L in HV.get(str(f),{}).items():
        for p in L:cv2.polylines(c,[np.round(np.array(p)[:,:2]-[900,0]).astype(np.int32)],False,1,9)
    return c>0
def lash(f,mem=True,given=True,loose=True,parts=None):
    n=[net(f)*2];w=2.
    if mem:
        for d in(-3,-2,-1,1,2,3):
            if CL.get(f+d)==CL[f]:
                q=follow(f,f+d)
                if q is not None:a=1/(1+.3*abs(d));n.append(q*a);w+=a
    s=np.sum(n,0)/w;m=(s>.8)|((net(f)>1)&(s>.45))
    if given:
        m|=versions(f);t=lines(f)
        if t is not None:m|=cv2.dilate(t.astype(np.uint8),np.ones((9,9)))>0
    m=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(2,(5,5)))
    if loose:
        k,L,S,_=cv2.connectedComponentsWithStats(m)
        if k>1:
            b=1+int(S[1:,4].argmax());big=L==b;xs=np.arange(787);top=np.where(big.any(0),1080-big[::-1].argmax(0),0);ok=np.zeros(k,bool);ok[b]=True           # lowest point of the lash mass per column
            for q in range(1,k):
                if q==b or S[q,4]<60:continue
                X=slice(S[q,0],S[q,0]+S[q,2]);lo=top[X];yc=S[q,1]+S[q,3]*.5
                ok[q]=(not lo.any()) or yc<np.median(lo[lo>0])          # beside the mass, or not below it
            m=ok[L]
    return m>0
if __name__=="__main__":
    F2=[f for f in map(int,HV)];T=[];R=[]
    for f in F2:
        c=np.zeros((1080,787),np.uint8)
        for L in HV[str(f)].values():
            for p in L:cv2.polylines(c,[np.round(np.array(p)[:,:2]-[900,0]).astype(np.int32)],False,1,1)
        c=c>0;a=lash(f,mem=False,given=False,loose=False);b=lash(f,given=False);e=lash(f);R.append((a[c].mean(),b[c].mean(),e[c].mean(),a[380:900].mean(),b[380:900].mean()))
        if f in(42613,42620,42623,42640):
            g=cv2.cvtColor(np.clip((cv2.imread(f"f/{f}.png",0)[:,:787].astype(float)-8)*1.7,0,255).astype(np.uint8),8);h=[g]
            for m,t in((a,"networks, this frame only"),(e,"new")):o=g.astype(float);o[m]=o[m]*.55+np.array([60,220,60])*.45;o=o.astype(np.uint8);cv2.putText(o,t,(8,745),0,.8,(80,255,255),2);h.append(o)
            T.append(np.hstack(h)[330:760])
    R=100*np.array(R);print("K/T lines found, versions NOT given: this frame only %.0f %% (worst %.0f), with memory %.0f %% (worst %.0f); given: %.0f %%"%(R[:,0].mean(),R[:,0].min(),R[:,1].mean(),R[:,1].min(),R[:,2].mean()),"| green area %.1f -> %.1f %% of the picture band"%(R[:,3].mean(),R[:,4].mean()));cv2.imwrite("nets/chk.png",np.vstack(T))
    a5=[]
    for f in range(42709,42724):
        c=lines(f)
        if c is not None:a5.append((lash(f,mem=False,given=False,loose=False)[c].mean(),lash(f,given=False)[c].mean()))
    print("clip 5 traced lashes, not given: this frame only %.0f %%, with memory %.0f %%"%tuple(100*np.mean(a5,0)))
