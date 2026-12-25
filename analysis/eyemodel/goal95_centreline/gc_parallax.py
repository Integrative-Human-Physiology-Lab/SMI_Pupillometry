"""Is lash depth visible at all between lid heights? 2D test, no pose model: dense flow T -> stack (after the coarse section shifts); normal displacement of every traced lash point
= smooth function of image position + k * (position along the lash root->tip). If the lid ROTATES about the globe, tips move more than roots: k ~ 6 mm * theta * 65 px/mm.
Forward-backward consistent points only."""
from gc_metric import *
z=np.load(OUT+"mstack.npz"); S=z["S"]; m=json.loads(str(z["meta"])); sh=json.load(open(OUT+"mreg0.json")); T=np.load(OUT+"stack_T.npz")["mean"]; R=np.load(OUT+"strands3d_T.npz"); ok,al=traces("T"); by={c["id"]:c for c in al}; xc=[210,610,965,1225]; yy,xx=np.mgrid[0:600,0:DA.W].astype(np.float32)
def pr(a): l=np.log(np.clip(a,8,None)); l=l-cv2.GaussianBlur(l,(0,0),15); return np.clip(128+110*l,0,255).astype(np.uint8)
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); dis.setFinestScale(0); dis.setPatchSize(12)
PT=[];
for i,t in enumerate(R["trace_id"]):
    c=by[int(t)]
    if c["med"]<8 or c["len"]<30 or R["hidden_share"][i]>.6: continue
    P=c["P"]; q=R["px"][i]; D=np.linalg.norm(P[:,None]-q[None],axis=2).argmin(1)/23.; h=np.linalg.norm(R["P3"][i],axis=1); H=np.interp(D*23,np.arange(24),h)-13.36; n=np.stack([-c["t"][:,1],c["t"][:,0]],1); PT.append(np.c_[P,n,D,H][::3])
PT=np.concatenate(PT); print("points",len(PT))
for i in sorted(range(len(m)),key=lambda i:np.median([x[2] for x in sh[i]])):
    q=sh[i]
    if min(x[0] for x in q[1:])<.4: continue
    dx=np.interp(xx[0],xc,[x[1] for x in q]).astype(np.float32); dy=np.interp(xx[0],xc,[x[2] for x in q]).astype(np.float32); mx,my=xx+dx,yy+dy; A=pr(cv2.remap(S[i],mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)); B=pr(T); f=dis.calc(B,A,None); g=dis.calc(A,B,None); fb=np.hypot(*(f+np.stack([cv2.remap(g[...,k],xx+f[...,0],yy+f[...,1],1) for k in (0,1)],-1)).transpose(2,0,1))
    s=lambda a:cv2.remap(a.astype(np.float32),PT[None,:,0].astype(np.float32),PT[None,:,1].astype(np.float32),1)[0]; good=(s(fb)<1)&(PT[:,1]+np.interp(PT[:,0],xc,[x[2] for x in q])>5); tot=np.stack([s(f[...,0])+np.interp(PT[:,0],xx[0],dx),s(f[...,1])+np.interp(PT[:,0],xx[0],dy)],1); v=(tot*PT[:,2:4]).sum(1)[good]; n=PT[good,2:4]; x,y=PT[good,0]/700-1,PT[good,1]/300-1; b=np.stack([x*0+1,x,y,x*x,x*y,y*y,x**3,x*x*y],1); H=PT[good,5]/5
    F0=np.c_[b*n[:,:1],b*n[:,1:]]; F1=np.c_[F0,H*n[:,0],H*n[:,1]]
    def rob(F):
        w=np.ones(len(v))
        for _ in range(25): c=np.linalg.lstsq(F*w[:,None],v*w,rcond=None)[0]; r=v-F@c; w=1/np.sqrt(1+(r/1.)**2)
        return c,np.median(abs(r))
    c0,r0=rob(F0); c1,r1=rob(F1); med=np.median([x[2] for x in q]); print(m[i]["g0"],"dy",med,"good",round(good.mean(),2),"smooth-only resid",round(r0,2),"+height",round(r1,2),"extra motion per 5 mm height dx,dy px",c1[-2:].round(1),"globe-rotation predicts dy",round(5/13.36*med*1.0,1),flush=True)
