"""Step 4a: every T-stack centreline -> ONE 3D strand in rig mm (Unity / shadow-caster ready), port of the closed job's idea (strand = image curve x height above the lid):
P(s) = C + ray(u(s)) z(s), so the projection at f531 IS the fitted centreline; the root part is a Hermite extension from the traced end to the root line
(lid margin, rootline.npz), flagged hidden. z(s) = cubic: z(0) = the root line's own depth; length 7.3 +- 1 mm, total turn 0.36 +- 0.15 rad beyond what
the image forces, no point behind the lid sphere (R 13.36 mm). SINGLE POSE: the depth is a PRIOR, not a measurement. usage: gc_3d.py [trace tag=T] [out]"""
from gc_metric import *
import torch, mc2_scene as SC, gc_link as LK
F=SC.Scene().cam; CAM=np.asarray(F.pos,float); NP=24
def rays(q): sx=SC.W-1-q[...,0]; sy=SC.H-q[...,1]; return F.fwd+((sx-SC.W/2)/F.F)[...,None]*F.rt+((sy-SC.H/2)/F.F)[...,None]*F.up      # z-depth parameterised: P = C + ray*z
def root(P,RLp,maxd=45.):
    """(root-first curve, hidden px, cost) with the cheaper end extended to the root line; None if neither end reaches it"""
    best=None
    for w in (0,1):
        Q=P if w==0 else P[::-1]; a=Q[0]; ta=LK.end_t(Q,0); d=np.linalg.norm(RLp-a,axis=1); v=(RLp-a)/np.maximum(d,1e-6)[:,None]; turn=np.degrees(np.arccos(np.clip(v@ta,-1,1))); cost=d*(1+(turn/45)**2*np.clip(d/15,0,1)); k=int(cost.argmin())
        if d[k]<=maxd and (best is None or cost[k]<best[0]): best=(cost[k],Q,k,d[k],ta)
    if best is None: return None
    c,Q,k,d,ta=best
    if d<2: return Q,0,c,k
    n=max(2,int(d)); u=np.linspace(0,1,n+1)[1:,None]; a=Q[0]; b=RLp[k]; h=(1+2*u)*(1-u)**2*a+u*(1-u)**2*d*ta+u*u*(3-2*u)*b-u*u*(u-1)*0*ta; return resample(np.r_[h[::-1],Q]),len(resample(np.r_[h[::-1],a[None]])),c,k
def lift(curves,z0,hidden,its=600,Lt=7.3,Tt=.36):
    n=len(curves); U=np.stack([np.stack([np.interp(np.linspace(0,1,NP),np.linspace(0,1,len(c)),c[:,k]) for k in (0,1)],1) for c in curves]); D=torch.tensor(rays(U),dtype=torch.float64); C=torch.tensor(CAM); t=torch.linspace(0,1,NP,dtype=torch.float64); B=torch.stack([t,t**2,t**3],1); z0=torch.tensor(np.asarray(z0),dtype=torch.float64)
    q=torch.zeros(n,3,dtype=torch.float64); q[:,0]=-5.; q.requires_grad_(True); op=torch.optim.Adam([q],lr=.05)
    def geo(q): z=z0[:,None]+q@B.T; return C+D*z[...,None],z
    for i in range(its):
        P,z=geo(q); d=P[:,1:]-P[:,:-1]; l=d.norm(dim=-1); L=l.sum(1); e=d/l[...,None].clamp(min=1e-9); turn=torch.acos((e[:,1:]*e[:,:-1]).sum(-1).clamp(-1+1e-7,1-1e-7)).sum(1); below=torch.relu(13.36-P.norm(dim=-1)).pow(2).sum(1)
        J=((L-Lt)/1.)**2/2+torch.relu(turn-Tt).pow(2)/.15**2/2+50*below+.5*torch.relu(56-z).pow(2).sum(1); op.zero_grad(); J.sum().backward(); op.step()
    with torch.no_grad(): P,z=geo(q)
    return P.numpy(),z.numpy(),L.detach().numpy(),turn.detach().numpy(),U
if __name__=="__main__":
    t=sys.argv[1] if len(sys.argv)>1 else "T"; o=sys.argv[2] if len(sys.argv)>2 else "strands3d_T"; ok,al=traces(t); f=pickle.load(open(OUT+f"trace_{t}.pkl","rb")); A=np.load(OUT+"alpha_mean.npy"); R=np.load(OUT+"rootline.npz")
    keep=[];rj=dict(hugger=0,weak=0,skin=0,unrooted=0)
    for c in al:
        a=np.median(cv2.remap(A,c["P"][None,:,0].astype(np.float32),c["P"][None,:,1].astype(np.float32),1))
        if c["hug"]: rj["hugger"]+=1; continue
        if c["med"]<2 or c["len"]<14: rj["weak"]+=1; continue
        if a<.15: rj["skin"]+=1; continue
        r=root(c["P"],R["px"])
        if r is None:                                          # neither end within 45 px of the root line: NO invented extension; kept as an observed piece, root unresolved
            rj["unrooted"]+=1; Q=c["P"]; d=[np.linalg.norm(R["px"]-Q[e],axis=1).min() for e in (0,-1)]; Q=Q if d[0]<=d[1] else Q[::-1]; r=(Q,0,99.,int(np.linalg.norm(R["px"]-Q[0],axis=1).argmin())); c["rooted"]=False
        keep.append((c,)+r)
    ro=np.array([k[0].get("rooted",True) for k in keep]); zr0=np.array([R["z"][k[4]] for k in keep])-np.where(ro,0,1.5); L0=np.where(ro,7.3,4.4)      # an UNROOTED piece is part of a lash: its own length (~0.6 +- 0.2 of 7.3 mm) and start depth (0-3 mm in front of the root line) are unknown
    P,z,L,tn,U=lift([k[1] for k in keep],zr0,[k[2] for k in keep],Lt=torch.tensor(L0)); hid=np.array([k[2]/len(k[1]) for k in keep]); pr=lambda n,x:print(n,np.percentile(x,[10,50,90]).round(2))
    print("traced",len(al),"3D strands",len(keep),"rejected",rj); pr("length mm",L); pr("turn rad",tn); pr("depth tip mm",z[:,-1]); pr("hidden root share",hid); pr("hidden px",[k[2] for k in keep])
    rs=np.random.default_rng(0); SM=[]                      # DEPTH UNCERTAINTY: prior ensemble (length 7.3 +- 1.0 mm, turn 0.36 +- 0.09 rad, root depth +- 0.3 mm); the image curve is the same in every sample
    for _ in range(16): SM.append(lift([k[1] for k in keep],np.where(ro,zr0+rs.normal(0,.3,len(keep)),zr0+1.5-rs.uniform(0,3,len(keep))),None,300,torch.tensor(np.where(ro,rs.normal(7.3,1.,len(keep)),rs.normal(4.4,1.5,len(keep))).clip(1.5,10.5)),torch.tensor(rs.normal(.36,.09,len(keep)).clip(.1)))[0])
    SM=np.array(SM,np.float32); zs=((SM-CAM)@F.fwd).std(0); pr("depth sd at tip mm",zs[:,-1])
    q,_=F.proj(P); w=[np.interp(np.linspace(0,1,NP),np.linspace(k[2]/len(k[1]),1,k[0]["len"]) if (k[1][-1]==k[0]["P"][-1]).all() else np.linspace(k[2]/len(k[1]),1,k[0]["len"]),(k[0]["w"] if (k[1][-1]==k[0]["P"][-1]).all() else k[0]["w"][::-1])) for k in keep]
    aa=[f["a"][k[0]["id"]] for k in keep]; aa=[np.interp(np.linspace(0,1,NP),np.linspace(k[2]/len(k[1]),1,len(a)),(a if (k[1][-1]==k[0]["P"][-1]).all() else a[::-1])) for k,a in zip(keep,aa)]
    np.savez(OUT+o+".npz",P3=P.astype(np.float32),px=q.astype(np.float32),rho_pv=np.array(aa,np.float32),R=(np.array(w)*z/F.F/2).astype(np.float32),hidden_share=hid,trace_id=[k[0]["id"] for k in keep],pair=[k[0]["pair"] for k in keep],clump=[k[0]["clump"] for k in keep],length_mm=L,P3_samples=SM.transpose(1,0,2,3),depth_sd_mm=zs.astype(np.float32),contrast=[k[0]["med"] for k in keep],rooted=[k[0].get("rooted",True) for k in keep],turn=tn,l_m=float(((8-14)/241)) if 0 else 1e-4,note="rig mm, eye frame = globe centre; root first; hidden_share = extended (untraced) root part; clump = unit wider than one lash; pair = possible lash + own shadow (partner trace id)")
