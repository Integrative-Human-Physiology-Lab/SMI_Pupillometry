"""arcs that stay at the same place ON THE LASH (Valentin: "are you keeping the same pixel distance ... in all phases of the blink?"). 
rectified frame: u = length along the followed lash line (from x=60), v = distance square to it (minus = above). lash mass = lash network + mix map. reach at lid height z and place u: the v below which 15, 40, 65, 88 % of the lash mass lies. smooth in z and u, learnt from the OTHER clips.
test: rows of detail along the arcs, fixed px against share of the reach; calm frames of different lid height (no motion blur), and next frames in fast steps. sideways shift allowed +-25 px, same for all. control: other row mirrored"""
import json,numpy as np,cv2;from move import M,TOP
from concurrent.futures import ProcessPoolExecutor
B="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/blend/";FR=json.load(open(M+"frames.json"));CLIP={f:c for c,f in FR};U=np.arange(0,620);V=np.arange(-70,200);SH=(.15,.40,.65,.88);FIX=(15,35,60,85);SEG=[(0,210),(210,400),(400,620)]
Zh={f:float(TOP[f][:787].mean()) for f in CLIP}
def grid(f):
    y=cv2.GaussianBlur(TOP[f][:787][None],(0,0),8)[0];x=np.arange(787.);s=np.r_[0,np.cumsum(np.hypot(1,np.diff(y)))];s-=np.interp(60,x,s);px=np.interp(U,s,x,right=np.nan);py=np.interp(U,s,y,right=np.nan);t=np.gradient(y);h=np.hypot(1,t);tx=np.interp(px,x,1/h);ty=np.interp(px,x,t/h);a=px[None]-ty[None]*V[:,None];b=py[None]+tx[None]*V[:,None];ok=np.isfinite(a)&(a>0)&(a<786)&(b>3)&(b<1062);return np.nan_to_num(a).astype(np.float32),np.nan_to_num(b).astype(np.float32),ok
def rect(f):
    a,b,ok=grid(f);I=np.log(np.minimum(cv2.imread(f"{M}f/{f}.png",0),190).astype(np.float32)+12);I=cv2.GaussianBlur(I,(0,0),1.2)-cv2.GaussianBlur(I,(0,0),14);L=cv2.imread(f"{M}v/lashnet/{f}.png",0).astype(np.float32)/255
    if L.shape!=(1080,960):L=cv2.resize(L,(960,1080))
    m=np.load(f"{B}maps/{f}.npy").max(0).astype(np.float32);m=1/(1+np.exp(-(m-.5)));m=cv2.warpAffine(m,np.float32([[1/.6,0,.33],[0,1/.6,.33]]),(960,1080));R=lambda q:np.where(ok,cv2.remap(q,a,b,1),np.nan);D=R(I);W=R(np.where(L>.12,L,0)+np.where(m>.6,m,0));q=[]
    for u0,u1 in SEG:
        w=np.nansum(W[:,u0:u1],1);c=np.cumsum(w);share=ok[:,u0:u1].mean();q.append([np.interp(s,c/c[-1],V) if c[-1]>150 and share>.8 else np.nan for s in SH])
    return f,D.astype(np.float16),np.array(q)
def model(Q,train):       # per place and share: smooth curve in lid height, local mean (sd 35 px)
    F=[f for f in Q if CLIP[f] in train];z=np.array([Zh[f] for f in F]);q=np.array([Q[f] for f in F])
    def at(f):
        w=np.exp(-((z-Zh[f])/35)**2/2);o=np.zeros((3,4))
        for i in range(3):
            for k in range(4):g=np.isfinite(q[:,i,k]);o[i,k]=(w[g]*q[g,i,k]).sum()/w[g].sum() if g.any() and w[g].sum()>1e-6 else np.nan
        return o
    return at
def row(D,d):             # d: distance for every u
    v=np.clip(d-V[0],2,len(V)-3);o=[]
    for e in(-2,0,2):w=v+e;i=w.astype(int);r=w-i;o.append(D[i,U]*(1-r)+D[i+1,U]*r)
    return np.mean(o,0).astype(np.float32)
def co(a,b,R=25):
    best=np.nan;N=len(a)
    for s in range(-R,R+1):
        u,v=a[max(0,s):N+min(0,s)],b[max(0,-s):N-max(0,s)];m=np.isfinite(u)&np.isfinite(v)
        if m.sum()>250:
            c=np.corrcoef(u[m],v[m])[0,1];best=c if not c<=best else best
    return best
def dist(o,k):return np.interp(U,[(a+b)/2 for a,b in SEG],o[:,k])
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex:
        X=list(ex.map(rect,[f for _,f in FR if __import__("os").path.exists(f"{B}maps/{f}.npy")],chunksize=4));D={f:d.astype(np.float32) for f,d,_ in X};Q={f:q for f,_,q in X};print("frames",len(D))
        A=model(Q,{0,1,2,3,4});zs=sorted(Zh.values());print("distance from the lash line (px) at 15 / 40 / 65 / 88 % of the lashes, by lid height:")
        for t in(.03,.2,.4,.6,.8,.97):f=min(Zh,key=lambda g:abs(Zh[g]-np.quantile(zs,t)));o=A(f);print("  lid at y %4d (%s): left %s | middle %s | right %s"%(Zh[f],"open" if t<.3 else "shut" if t>.75 else "between",*[np.round(r).tolist() for r in o]))
        rows={};
        for c in range(5):
            at=model(Q,set(range(5))-{c})
            for f in [f for f in D if CLIP[f]==c]:o=at(f);rows[f]=([row(D[f],np.full(len(U),float(d))) for d in FIX],[row(D[f],dist(o,k)) for k in range(4)])
        FS=[f for _,f in FR if f in D];still={f for f in FS if all(abs(Zh[f]-Zh[g])<12 for g in(f-1,f+1) if g in Zh)};rng=np.random.default_rng(0);P=[(a,b) for a in still for b in still if a<b];P=[P[i] for i in rng.permutation(len(P))[:2500]];N=[(f,f+1) for f in FS if f+1 in D and CLIP[f+1]==CLIP[f]];J=lambda p:abs(Zh[p[0]]-Zh[p[1]]);res=[]
        G=[("calm frames, lid 0-10 px apart",[p for p in P if J(p)<10]),("calm frames, 10-40 px apart",[p for p in P if 10<=J(p)<40]),("calm frames, 40-90 px apart",[p for p in P if 40<=J(p)<90]),("calm frames, 90+ px apart",[p for p in P if J(p)>=90]),("next frame, fast 20-60 px",[p for p in N if 20<=J(p)<60]),("next frame, fast 60+ px",[p for p in N if J(p)>=60])]
        for nm,L in G:
            L=L[:250]
            if not L:continue
            jobs=[(rows[a][w][k],rows[b][w][k][::s]) for w in(0,1) for k in range(4) for s in(1,-1) for a,b in L];r=np.array(list(ex.map(co,*zip(*jobs),chunksize=40))).reshape(2,4,2,len(L));m=np.nanmean(r,3);print("%-32s pairs %3d | fixed px, arc 1-4 %s | same share of the lash %s | mirrored %.2f %.2f"%(nm,len(L),np.round(m[0,:,0],2).tolist(),np.round(m[1,:,0],2).tolist(),m[0,:,1].mean(),m[1,:,1].mean()),flush=True)
    np.save("arcs_reach.npy",{f:A(f) for f in Zh},allow_pickle=True)
    S=[];F1=[f for c,f in FR if c==1]
    for i in(0,3,8,15,19,22,26,34):
        f=F1[i];a,b,ok=grid(f);p=cv2.cvtColor(np.clip(cv2.imread(f"{M}f/{f}.png",0)[:,:787]*1.7,0,255).astype(np.uint8),8);cv2.polylines(p,[np.c_[np.arange(787),TOP[f][:787]].round().astype(np.int32)],False,(255,0,255),2);o=A(f)
        for k,cc in enumerate(((90,190,255),(120,225,120),(255,180,90),(210,150,255))):
            v=np.clip(np.round(dist(o,k)-V[0]).astype(int),0,len(V)-1);g=ok[v,U];cv2.polylines(p,[np.c_[a[v,U],b[v,U]][g].round().astype(np.int32)],False,cc,3,cv2.LINE_AA)
        y=int(np.clip(TOP[f][:787].min()-110,0,600));p=p[y:y+480];cv2.putText(p,f"frame {i}",(12,40),0,1.2,(255,255,255),3);S.append(cv2.resize(p,(470,287),interpolation=cv2.INTER_AREA))
    cv2.imwrite("arcs_fixed.png",np.vstack([np.hstack(S[:4]),np.hstack(S[4:])]));print("ARCSDONE")
