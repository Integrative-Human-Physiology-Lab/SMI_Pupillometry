import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from c2score import *
FIT=[42614,42616,42618,42619];TS=[42621,42622,42623,42624,42625];HL=[42613,42615,42617];C_={}
def ctx(f):
    if f not in C_:
        G=flat(f,1.5,14);P=np.zeros((1080,960),np.uint8)
        for p,_ in clump(f):cv2.polylines(P,[p.astype(np.int32)],0,1,13)
        ok=(P==0)&(cv2.dilate((im(f)>190).astype(np.uint8),np.ones((9,9)))==0);yy=np.arange(1080)[:,None];lid=np.interp(np.arange(960),*np.array(sorted([(p[:,0].min(),p[:,1].min()) for p,_ in clump(f)])).T);C_[f]=(G,ok&(yy>lid[None]+8),clump(f))
    return C_[f]
def val(f,q,lamp,mir=False,off=(0,0)):
    G,ok,K=ctx(f);c=dict(top=q[0],bottom=q[1],bulge=q[2],tilt=q[3]);v=[]
    for P,uv in K:
        uv=np.c_[1-uv[:,0],uv[:,1]] if mir else uv
        if mir:
            a=np.concatenate([p for p,_ in K])[:,0];P=np.c_[a.min()+a.max()-P[:,0],P[:,1]]
        s=castH(P,gh(uv,c),q[4],lamp);s=s[np.isfinite(s).all(1)]
        if len(s)<3:continue
        s=rs(s,24)+off;x=s[:,0].round().astype(int);y=s[:,1].round().astype(int);m=(x>2)&(x<785)&(y>2)&(y<1077);x,y=x[m],y[m];v+=np.clip(-100*G[y,x],-4,4)[ok[y,x]].tolist()
    return np.mean(v)*min(1,len(v)/200) if v else -1
def beats(f,q,lamp,**k):a=val(f,q,lamp,**k);b=[val(f,q,lamp,off=(dx,dy),**k) for dx in range(-40,41,8) for dy in range(-24,41,8) if abs(dx)+abs(dy)>8];return a,100*np.mean(np.array(b)<a)
def row(n,q,lamp,**k):print("%-26s"%n,*["%s %.2f beats %.0f%%"%(t,*np.mean([beats(f,q,lamp,**k) for f in F],0)) for t,F in(("fit",FIT),("near frames",HL),("frames 13-17",TS))],"|",np.round(q,1).tolist(),flush=True)
q0=[st[k] for k in("top","bottom","bulge","tilt","up")];row("Valentin's setting",q0,"far")
for lamp,ub in(("far",(-10,45)),("near",(-5,15))):
    for mir in(False,True):
        for seed in((0,1) if not mir else (0,)):
            r=DE(lambda q:-np.mean([val(f,q,lamp,mir) for f in FIT]),[(0,4),(1,8),(-2,2),(-2,2),ub],maxiter=35,popsize=10,seed=seed,polish=False);row(("mirrored clump " if mir else "refined ")+lamp,r.x,lamp,mir=mir)
