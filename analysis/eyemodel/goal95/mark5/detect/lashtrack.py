# follow ONE lash by its own picture, frame to frame: shift, turn, stretch, bend. Knows when it can no longer see it (match, back-check, contrast), tested against Valentin's drawings in other frames
from visible import *;from scipy.optimize import least_squares
_S={}
def pc(f):
    if f not in _S:l,g=logim(im(f));_S[f]=((cv2.GaussianBlur(l,(0,0),1.5)-cv2.GaussianBlur(l,(0,0),20)).astype(np.float32),(~(cv2.dilate(g.astype(np.uint8),np.ones((9,9)))>0)).astype(np.float32))
    return _S[f]
sm=lambda a,p:cv2.remap(a,p[...,0].astype(np.float32),p[...,1].astype(np.float32),1)
O=np.arange(-12,13,3.)
def band(q):d=np.gradient(q,axis=0);d=np.stack([np.convolve(np.pad(d[:,i],2,mode="edge"),np.ones(5)/5,"valid") for i in(0,1)],1);n=np.c_[-d[:,1],d[:,0]]/np.hypot(*d.T)[:,None];return q[None]+O[:,None,None]*n[None]
def move(q,x):
    c=q.mean(0);t=np.linspace(-1,1,len(q))[:,None];a=np.deg2rad(x[2]);R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])*(1+x[3]/100);return (q-c)@R.T+c+x[:2]+np.c_[x[4]*(t*t-1/3),x[5]*(t*t-1/3)]
def step(q,f,h,lid=None):
    A=sm(pc(f)[0],band(q));wa=sm(pc(f)[1],band(q));I0=carryP(q,f,h)-q;g0=I0.mean(0);best=None
    def r(x):B_=band(move(q,x));d=(sm(pc(h)[0],B_)-A)*wa*sm(pc(h)[1],B_)*12;return np.r_[d.ravel(),x[2]/6,x[3]/6,x[4]/6,x[5]/6]
    for s in((0,0),tuple(g0),(g0[0],g0[1]-10),(g0[0],g0[1]+10),(g0[0]-8,g0[1]),(g0[0]+8,g0[1])):
        z=least_squares(r,[s[0],s[1],0,0,0,0],diff_step=1e-2,max_nfev=30,loss="soft_l1")
        if best is None or z.cost<best.cost:best=z
    n=move(q,best.x);B_=sm(pc(h)[0],band(n));return n,float(np.corrcoef(A.ravel(),B_.ravel())[0,1])
def seen(q,f):B_=sm(pc(f)[0],band(q));k=len(O)//2;return (B_[[0,1,-2,-1]].mean(0)-B_[k-1:k+2].min(0))      # how much darker than its sides, per point
def track(q,f0,to):
    out={f0:(q,1.,0.)};d=1 if to>f0 else -1;f=f0
    while f!=to:
        n,r=step(q,f,f+d);b,_=step(n,f+d,f);e=float(np.hypot(*(b-q).T).mean());f+=d;q=n;out[f]=(q,r,e)
    return out
gap=lambda a,b:float(np.hypot(*(rs(a,60)[:,None]-rs(b,200)[None]).transpose(2,0,1)).min(1).mean()/2+np.hypot(*(rs(b,60)[:,None]-rs(a,200)[None]).transpose(2,0,1)).min(1).mean()/2)
if __name__=="__main__":
    L5=[v for v in m.values() if v.get("name")=="Lash 5"][0];K={int(k):rs(snap(int(k),rs(np.array(v)-[900,0],25),7)[0] if 0 else np.array(v)-[900,0],24) for k,v in L5["keys"].items()} if 0 else {int(k):rs(np.array(v)-[900,0],24) for k,v in L5["keys"].items()}
    print("same lash, carried by the old motion vs followed by its own picture; distance to Valentin's drawing (px)")
    for a in K:
        T=track(K[a],a,42700);T.update(track(K[a],a,42724))
        for b in K:
            if a!=b:print("  from %d to %d: old %.1f  new %.1f"%(a,b,gap(carryP(K[a],a,b),K[b]),gap(T[b][0],K[b])))
        if a==42711:TT=T
    for f in sorted(TT):q,r,e=TT[f];s=seen(q,f)*100;print(f-42699,"match %.2f back %.1f | darker than sides %%: root %.0f middle %.0f tip %.0f"%(r,e,s[:8].mean(),s[8:16].mean(),s[16:].mean()))
    R=[]
    for f in(42700,42703,42706,42709,42711,42720):
        a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);p=TT[f][0];C=p.mean(0);x0,y0=max(int(C[0])-90,0),int(C[1])-90;z=3.4;b=cv2.resize(a[y0:y0+180,x0:x0+190],None,fx=z,fy=z,interpolation=2);e=b.copy();k=lambda p:((p-[x0,y0]+.5)*z).astype(np.int32);s=seen(p,f)
        if f in K:cv2.polylines(e,[k(K[f])],0,(94,224,94),2,16)
        for i in range(len(p)-1):cv2.line(e,tuple(int(v) for v in k(p)[i]),tuple(int(v) for v in k(p)[i+1]),(255,120,255) if s[i]>.06 else (90,90,255),2 if s[i]>.06 else 1,16)
        cv2.putText(b,"frame %d"%(f-42699),(8,26),0,.8,(255,255,255),2);R.append(np.hstack([b,e]))
    w=min(r.shape[1] for r in R);R=[r[:,:w] for r in R];cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[i:i+2]) for i in(0,2,4)]))
