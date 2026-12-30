"""whole lash = all pieces found on it over the frames of one blink, laid on the tracked line (keep all versions, time decides). a part stays when >= MINF frames support it.
test in ANOTHER blink: the longer lash is laid on the same lash there (sideways + turn only) and the ADDED part must be dark; against the added part pushed 14 px aside and against a straight extension of equal length."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle,cv2,json
from scipy.ndimage import map_coordinates as MC,gaussian_filter1d as g1
from scipy.spatial import cKDTree
T_=S.K.G95+"tracker/";I=pickle.load(open(T_+"inventory.pkl","rb"));TT={c:{t["id"]:t for t in L} for c,L in I["TT"].items()};G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));E=json.load(open(T_+"eye_labels.json"));bad=set(E["eyeball"]+E["lid_edge"]);IM={};MINF=4
def im(f):
    if f not in IM:IM[f]=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1)
    return IM[f]
def even(q,s=3.):q=np.asarray(q,float);L=np.hypot(*np.diff(q,axis=0).T).sum();q=rt.res(q,max(4,int(L/s)+1));return q if q[-1,1]>=q[0,1] else q[::-1]
def dk(f,q,push=0):
    d=rt.dirs(q);n=np.c_[-d[:,1],d[:,0]];w=np.arange(-12,13)+push;P=q[:,None]+w[None,:,None]*n[:,None];v=MC(im(f),[P[...,1],P[...,0]],order=1,mode="nearest").mean(0);return max(min(v[k-6:k-3].mean(),v[k+4:k+7].mean())-v[k-1:k+2].mean() for k in range(8,17))
def turn(q,a,o):R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]);return (q-o)@R.T+o
def lay(q,t):          # shift + small turn that puts line q on line t (nearest points, trimmed)
    T=cKDTree(t);o=q.mean(0);best=None
    for a in np.arange(-.3,.31,.05):
        r=turn(q,a,o)
        for _ in range(6):d,k=T.query(r);m=d<=np.quantile(d,.7);r=r+(t[k[m]]-r[m]).mean(0)
        e=np.sort(T.query(r)[0])[:int(.7*len(r))+1].mean()
        if best is None or e<best[0]:best=(e,a,(r-turn(q,a,o))[0])
    e,a,s=best;return e,lambda p:turn(p,a,o)+s
def pool(c,t):
    F=[f for f in t["seen"] if f in t["h"]]
    if len(F)<MINF:return None
    ref=min(F,key=lambda f:S.H[f]);b=even(t["h"][ref]);P=[]
    for f in F:
        h=even(t["h"][f]);K=cKDTree(h)
        for x in S.C[f]:
            p=even(x["pts"]);d,k=K.query(p);m=d<5
            if m.sum()<5 or np.median(np.abs((rt.dirs(p)[m]*rt.dirs(h)[k[m]]).sum(1)))<.93:continue
            e,mv=lay(p[m],h[k[m].min():k[m].max()+1] if k[m].max()-k[m].min()>3 else h);P.append((f,mv(p)-h.mean(0)+b.mean(0)))
    if not P:return None
    def grow(l,s):          # step 3 px past the end while enough frames have a piece there in that direction
        l=list(l if s>0 else l[::-1])
        for _ in range(60):
            e=np.array(l[-1]);u=np.array(l[-1])-np.array(l[max(0,len(l)-6)]);u/=np.hypot(*u)+1e-9;Z={}
            for f,p in P:
                d=np.hypot(*(p-(e+3*u)).T);i=d.argmin()
                if d[i]<3.5 and abs(rt.dirs(p)[i]@u)>.9:Z[f]=p[i]
            if len(Z)<max(MINF,.3*len(F)):break
            l.append(e+3*(lambda w:w/(np.hypot(*w)+1e-9))(np.median(list(Z.values()),0)-e))
        return np.array(l if s>0 else l[::-1])
    a=grow(grow(b,1),-1);nb=len(grow(b,-1))-len(b);return ref,b,a,nb,len(a)-len(b)-nb
R=[];LEN=[];O=[]
for gi,g in enumerate(G):
    if gi+1 in bad:continue
    for c,k in g.items():
        z=pool(c,TT[c][k])
        if z is None:continue
        ref,b,a,n0,n1=z;LEN.append((3*len(b),3*len(a)))
        if n0+n1<5:continue
        if len(O)<24 and (not O or O[-1][0]!=gi):O.append((gi,ref,b,a))
        for c2,k2 in g.items():
            if c2==c:continue
            t2=TT[c2][k2];F2=[f for f in t2["seen"] if f in t2["h"]]
            if not F2:continue
            f2=min(F2,key=lambda f:abs(S.H[f]-S.H[ref]))
            if abs(S.H[f2]-S.H[ref])>40:continue
            e,mv=lay(b,even(t2["h"][f2]))
            if e>4:continue
            q=mv(a)
            for part,end in((q[:n0+1],0),(q[len(q)-n1-1:],1)):
                if len(part)<6:continue
                l=mv(b);u=(l[0]-l[5]) if end==0 else (l[-1]-l[-6]);u/=np.hypot(*u)+1e-9;st=(l[0] if end==0 else l[-1])+u*np.arange(len(part))[:,None]*3
                R.append((gi+1,c,c2,dk(f2,part),(dk(f2,part,14)+dk(f2,part,-14))/2,dk(f2,st),dk(f2,l)))
L=np.array(LEN);print("length px: first piece %.0f, pooled %.0f (medians); grew by 15 px or more: %.2f of %d"%(*np.median(L,0),(L[:,1]-L[:,0]>=15).mean(),len(L)))
R=np.array(R);print("tested in other blinks:",len(R),"parts of",len(set(R[:,0])),"lashes");U=np.array([R[R[:,0]==x,3:].mean(0) for x in sorted(set(R[:,0]))])
print("darkness, mean per lash: added part %.1f | pushed aside %.1f | straight extension %.1f | the known part %.1f"%tuple(U.mean(0)));print("lashes where added part is darker than pushed aside %.2f, than straight extension %.2f (%d lashes)"%((U[:,0]>U[:,1]).mean(),(U[:,0]>U[:,2]).mean(),len(U)))
r=np.random.default_rng(1)
for n,k in(("pushed aside",1),("straight",2)):d=U[:,0]-U[:,k];s=np.array([(d*r.choice([-1,1],len(d))).mean() for _ in range(10000)]);print("added minus %s %.2f, sign-flip p %.4f"%(n,d.mean(),(abs(s)>=abs(d.mean())).mean()))
o=[]
for gi,f,b,a in O:
    m=a.mean(0).round().astype(int);W=75;p=cv2.copyMakeBorder(cv2.imread(f"f/{f}.png",0),W,W,W,W,cv2.BORDER_REPLICATE)[max(0,m[1]):m[1]+150,max(0,m[0]):m[0]+150].astype(np.float32)
    if p.shape!=(150,150):continue
    lo,hi=np.percentile(p,[1,97]);p=cv2.cvtColor(cv2.resize(np.uint8(np.clip((p-lo)/(hi-lo+1e-6),0,1)*255),(225,225),interpolation=cv2.INTER_CUBIC),8);q=p.copy()
    for l,col in((a,(80,80,255)),(b,(0,220,255))):cv2.polylines(q,[np.int32((l-m+W+.5)*1.5)],False,col,1,cv2.LINE_AA)
    for w in(4,2):cv2.putText(p,str(gi+1),(4,22),0,.7,(0,0,0) if w==4 else (90,255,90),w)
    o.append(cv2.copyMakeBorder(np.hstack([p,q]),2,2,2,6,cv2.BORDER_CONSTANT,value=(60,60,60)))
if o:o+=[np.zeros_like(o[0])]*(-len(o)%4);cv2.imwrite(T_+"pool.png",np.vstack([np.hstack(o[r:r+4]) for r in range(0,len(o),4)]))
print("POOLDONE")
