"""Does the open lid ROTATE the lashes or carry them as one sheet? (1) the SAME registration (coarse section NCC + DIS flow) on synthetic motions of known 3D (msyn.npz): is parallax recovered or
absorbed? (2) rigid lid-motion models fitted to the measured displacements of the lashes of each real stack: the pose is fitted on half of the lashes and scored on the other half (both ways);
shared parameters (axis position, per-lash height scale) are fitted on TRAIN time blocks only and scored on HELD-OUT blocks.
usage: gc_motion.py flow | fit"""
from gc_metric import *; from scipy.optimize import least_squares
import mc2_scene as SC
CAM=SC.Scene().cam; T=np.load(OUT+"stack_T.npz")["mean"]; yy,xx=np.mgrid[0:600,0:DA.W].astype(np.float32); xc=[210,610,965,1225]; X=[(0,420),(420,800),(800,1130),(1050,1400)]
hp=lambda a:(lambda l:l-cv2.GaussianBlur(l,(0,0),12))(cv2.GaussianBlur(np.log(np.clip(a,8,None)),(0,0),2.)).astype(np.float32)
pr=lambda a:(lambda l:np.clip(128+110*(l-cv2.GaussianBlur(l,(0,0),15)),0,255).astype(np.uint8))(np.log(np.clip(a,8,None)))
b0=np.load(DA.LM+"fullrec/f531_border.npy"); Yg=np.arange(600)[:,None]; band=((Yg>b0[None]-190)&(Yg<b0[None]+10)); Th=hp(T); dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); dis.setFinestScale(0); dis.setPatchSize(12)
def coarse(I):
    A=np.pad(hp(I),((250,200),(80,80)),mode="edge"); r=[]
    for x0,x1 in X:
        ys=np.where(band[:,x0:x1].any(1))[0]; y0,y1=max(0,ys[0]),ys[-1]; mk=band[y0:y1,x0:x1].astype(np.float32); R=np.nan_to_num(cv2.matchTemplate(A[250+y0-200:250+y1+min(200,A.shape[0]-250-y1)],Th[y0:y1,x0:x1],cv2.TM_CCORR_NORMED,mask=mk)[:,x0+80-70:x0+80+71],posinf=0,neginf=0); _,v,_,p=cv2.minMaxLoc(R); r.append((v,p[0]-70,p[1]-200))
    return r
def flow(I,Tr=T):
    q=coarse(I); dx,dy=[np.interp(xx[0],xc,[c[k] for c in q]).astype(np.float32) for k in (1,2)]; A=pr(cv2.remap(I.astype(np.float32),xx+dx,yy+dy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)); B=pr(Tr); f=dis.calc(B,A,None); g=dis.calc(A,B,None); fb=np.hypot(f[...,0]+cv2.remap(g[...,0],xx+f[...,0],yy+f[...,1],1),f[...,1]+cv2.remap(g[...,1],xx+f[...,0],yy+f[...,1],1)); return q,f[...,0]+dx,f[...,1]+dy,fb
import gc_metric as GM; GM.OUT=OUT+"linker1/"; R=np.load(OUT+"linker1/strands3d_T.npz"); by={c["id"]:c for c in traces("T")[1]}; GM.OUT=OUT; PT=[]   # frozen copy: the traces used to build the synthetic scene
for i,t in enumerate(R["trace_id"]):
    c=by[int(t)]; q=R["px"][i]
    if c["med"]<8 or c["len"]<30 or R["hidden_share"][i]*np.linalg.norm(np.diff(q,axis=0),axis=1).sum()>60: continue
    d,k=seg_dist(c["P"],q); u=(k+.5)/23.; n=np.stack([-c["t"][:,1],c["t"][:,0]],1); P3=np.stack([np.interp(u*23,np.arange(24),R["P3"][i][:,j]) for j in range(3)],1); PT.append(np.c_[c["P"],n,P3,np.full(len(u),i),u][::3])
PT=np.concatenate(PT); lash=PT[:,7].astype(int)
s_=lambda a:cv2.remap(a.astype(np.float32),PT[None,:,0].astype(np.float32),PT[None,:,1].astype(np.float32),1)[0]
def meas(I): q,fx,fy,fb=flow(I); v=(np.stack([s_(fx),s_(fy)],1)*PT[:,2:4]).sum(1); return q,v,(s_(fb)<1)&(PT[:,1]+np.array([np.median([c[2] for c in q])])>8)
if __name__=="__main__" and sys.argv[1]=="flow":
    z=np.load(OUT+"msyn.npz"); F0=np.pad(z["I"][0],((0,25),(0,0)),mode="edge"); T_real=T; res={}
    def poly(n,P): x,y=P[:,0]/700-1,P[:,1]/300-1; b=np.stack([x*0+1,x,y,x*x,x*y,y*y,x**3,x*x*y],1); return np.c_[b*n[:,:1],b*n[:,1:]]
    def rob(F,v):
        w=np.ones(len(v))
        for _ in range(25): c=np.linalg.lstsq(F*w[:,None],v*w,rcond=None)[0]; r=v-F@c; w=1/np.sqrt(1+r**2)
        return c,np.median(abs(r))
    H=np.linalg.norm(PT[:,4:7],axis=1)-13.36; print("points",len(PT),"lashes",len(np.unique(lash)),"height mm",np.percentile(H,[10,50,90]).round(1)); out=dict(names=[],v=[],ok=[],q=[])
    global_T=T
    for k in range(1,len(z["I"])):
        I=np.pad(z["I"][k],((0,125),(0,0)),mode="edge"); _T,_Th=T,Th
        globals().update(T=F0,Th=hp(F0)); q,fx,fy,fb=flow(I,F0); globals().update(T=_T,Th=_Th)
        v=(np.stack([s_(fx),s_(fy)],1)*PT[:,2:4]).sum(1); D=z["D"][k]; tr=np.array([[np.interp(u*23,np.arange(24),D[i][:,j]) for j in (0,1)] for i,u in zip(lash,PT[:,8])]); tv=(tr*PT[:,2:4]).sum(1); ok=(s_(fb)<1)&(PT[:,1]+np.median([c[2] for c in q])>8); n=PT[ok,2:4]; F=poly(n,PT[ok]); G=np.c_[F,(H[ok]/5)[:,None]*n]
        ct,_=rob(G,tv[ok]); cm,_=rob(G,v[ok]); _,r0=rob(F,v[ok]); _,rt=rob(F,tv[ok]); e=v[ok]-tv[ok]; out["names"].append(str(z["names"][k])); out["v"].append(v); out["ok"].append(ok); print(z["names"][k],"good",round(ok.mean(),2),"flow error px med/p90",np.median(abs(e)).round(2),np.percentile(abs(e),90).round(2),"| true disp: smooth-only resid",round(rt,2),"| measured: smooth-only resid",round(r0,2),"| height coefficient dy per 5 mm TRUE",ct[-1].round(1),"MEASURED",cm[-1].round(1),flush=True)
    np.savez(OUT+"motion_syn.npz",**{k:np.array(v) for k,v in out.items() if k!="q"},PT=PT)
    M=np.load(OUT+"mstack.npz"); m=json.loads(str(M["meta"])); V=[];O_=[];I_=[]
    for i,r in enumerate(m):
        q,v,ok=meas(M["S"][i][:700]); good=[c for c in q if c[0]>=.3]
        if len(good)<2 or np.ptp([c[2] for c in good])>40: continue
        V.append(v); O_.append(ok); I_.append((r["g0"],r["held"],np.median([c[2] for c in good]),np.median([c[1] for c in good])))
    for t in ("H1","H2"): q,v,ok=meas(np.pad(np.load(OUT+f"stack_{t}.npz")["mean"],((0,100),(0,0)),mode="edge")); V.append(v); O_.append(ok); I_.append((48690 if t=="H1" else 48720,1,0,0))
    np.savez(OUT+"motion_real.npz",V=np.array(V),ok=np.array(O_),info=np.array(I_,float),PT=PT); print("real stacks",len(V),"flow noise at f531 pose (H1,H2) med px",[np.median(abs(V[k][O_[k]])).round(2) for k in (-2,-1)])
