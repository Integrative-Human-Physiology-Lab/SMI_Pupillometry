"""Lid-motion models on the measured lash displacements (motion_real.npz). Every model has ONE number per pose for the lid motion + the same lid-bend nuisance (dx: 1, x, x2; dy: x, x2; no
term in y, so it cannot imitate height parallax). Pose numbers are fitted on odd lashes and scored on even lashes and vice versa. Shared axis parameters and per-lash height scales g
(z = z_root + g (z_prior - z_root)) come from TRAIN blocks only; HELD-OUT blocks score them. Heights: prior (g = 1), one global g, free g per lash (fitted for EACH model = its best case)."""
from gc_common import *; import mc2_scene as SC, sys
from scipy.optimize import minimize
z=np.load(OUT+(sys.argv[1] if len(sys.argv)>1 else "motion_real.npz")); V,OK=z["V"] if "V" in z.files else z["v"],z["ok"]; PT=z["PT"]; cam=SC.Scene().cam; P=PT[:,4:7]; n=PT[:,2:4]; li=PT[:,7].astype(int); u=PT[:,8]; ids=np.unique(li)
if "info" in z.files: I=z["info"]; keep=np.array([(abs(i[2])<=110)&(i[0]>=12200)&(ok.mean()>.3)&(abs(i[2])>=10) for i,ok in zip(I,OK)]); dy=I[:,2]; blk=(I[:,0]//9000).astype(int); HB=int(os.environ["HELDBLK"]); keep&=(blk%2==0); held=blk==HB      # even 5-min blocks only (odd = reserved for the raters); one whole block held out
else: keep=np.array([a.mean()>.15 for a in OK]); held=np.zeros(len(V),bool); dy=np.array([float(s.replace("rot","").replace("trans","")) for s in z["names"]])
if len(sys.argv)>2: keep&=np.array([s.startswith(sys.argv[2]) for s in z["names"]]); held[::2]=True
R=np.load(OUT+"linker1/strands3d_T.npz")["P3"].astype(float); root=R[:,0]; zr=((root-cam.pos)@cam.fwd)[li]; zp=(P-cam.pos)@cam.fwd; ray=(P-cam.pos)/zp[:,None]; x=PT[:,0]/700-1; N=np.stack([n[:,0],x*n[:,0],x*x*n[:,0],x*n[:,1],x*x*n[:,1]],1); par=np.array([list(ids).index(i)%2 for i in li])
idx=np.searchsorted(ids,li); pj=lambda Q:cam.proj(Q)[0]
def pts(g): return cam.pos+ray*(zr+(g[idx] if np.ndim(g) else g)*(zp-zr))[:,None]
def rotax(Q,c,d,a): d=d/np.linalg.norm(d); v=Q-c; return c+v*np.cos(a)+np.cross(d,v)*np.sin(a)+np.outer(v@d,d)*(1-np.cos(a))
def move(m,Q,s,a):
    if m=="sheet": return None
    if m=="trans": return Q+np.array([0,a*13.4,0])
    if m=="globe": return rotax(Q,np.zeros(3),np.array([1.,0,0]),a)
    if m=="arc": return rotax(Q,np.array([0,s[0]*10,s[1]*10]),np.array([1.,0,0]),a)
    if m=="canthal": return rotax(Q,np.array([0,s[0]*10,s[1]*10]),np.array([1.,s[2],s[3]]),a)
S0=dict(sheet=[],trans=[],globe=[],arc=[0.,1.],canthal=[0.,1.,0.,0.])
def dn(m,Q,q0,s,a): return a*100*n[:,1] if m=="sheet" else ((pj(move(m,Q,s,a))-q0)*n).sum(1)
def pose(m,Q,q0,s,v,w0):
    a=0.; it=0; w=w0.astype(float)
    for it in range(9):
        f=dn(m,Q,q0,s,a); J=(dn(m,Q,q0,s,a+1e-3)-f)/1e-3; A=np.c_[J,N]; r0=v-f; W=w if it else w0.astype(float); c=np.linalg.lstsq(A*W[:,None],r0*W,rcond=None)[0]; st=np.clip(c[0],-.15,.15); a+=st; r=v-dn(m,Q,q0,s,a)-N@c[1:]; w=w0/np.sqrt(1+(r/1.)**2)
    return a,c[1:],r
def cv(m,g,s,ks):
    """cross-validated |residual| (px, median per pose) and pooled"""
    Q=pts(g); q0=pj(Q); out=[]; al=[]
    for k in ks:
        r=np.full(len(li),np.nan)
        for h in (0,1): a,c,e=pose(m,Q,q0,s,V[k],OK[k]&(par==h)); t=OK[k]&(par!=h); r[t]=e[t]
        out.append(np.nanmedian(abs(r))); al.append(a)
    return np.array(out),np.array(al)
tr=np.where(keep&~held)[0]; he=np.where(keep&held)[0]; print("points",len(li),"lashes",len(ids),"train poses",len(tr),"held-out",len(he),"lid shift px",sorted(dy[keep].round()))
G=np.arange(-.6,2.21,.2)
def fit(m,mode):
    s=np.array(S0[m]); g=1. if mode!="free" else np.ones(len(ids))
    for rd in range(3 if (len(s) or mode!="prior") else 1):
        if len(s): s=minimize(lambda q:cv(m,g,q,tr[::2])[0].mean()+1e-3*(q**2).sum(),s,method="Nelder-Mead",options=dict(maxfev=60 if len(s)==2 else 110,initial_simplex=np.r_[[s],s+np.eye(len(s))*[1.]*1])).x
        if mode=="global": e=[cv(m,h,s,tr)[0].mean() for h in G]; g=float(G[int(np.argmin(e))])
        if mode=="free":
            Q=pts(g); q0=pj(Q); ps=[pose(m,Q,q0,s,V[k],OK[k]) for k in tr]; C=np.zeros((len(ids),len(G)))
            for j,h in enumerate(G):
                Qh=pts(h); qh=pj(Qh)
                for k,(a,c,_) in zip(tr,ps): r=V[k]-dn(m,Qh,qh,s,a)-N@c; L=np.sqrt(1+r**2)-1; np.add.at(C[:,j],idx[OK[k]],L[OK[k]])
            C+=2*((G-1)/.5)**2; g=G[C.argmin(1)]
        if m=="sheet": break
    return s,g
O={}
for mode in ("prior","global","free"):
    for m in ("sheet","trans","globe","arc","canthal"):
        if m=="sheet" and mode!="prior": continue
        s,g=fit(m,mode); et,_=cv(m,g,s,tr); eh,al=cv(m,g,s,he); big=abs(dy[he])>=30; O[f"{m}|{mode}"]=dict(train=float(et.mean()),held=float(eh.mean()),held_big=float(eh[big].mean()) if big.any() else None,shared=np.round(s,3).tolist(),g=np.percentile(g,[10,50,90]).round(2).tolist() if np.ndim(g) else g,per_pose_held=eh.round(3).tolist()); print(f"{mode:7s}{m:8s} CV median residual px: train {et.mean():.2f} held-out {eh.mean():.2f} (|lid shift| >= 30: {O[f'{m}|{mode}']['held_big']}) shared (cm) {np.round(s,2)} height scale {O[f'{m}|{mode}']['g']} beats sheet on {int((eh<np.array(O['sheet|prior']['per_pose_held'])).sum())}/{len(he)} held poses",flush=True)
json.dump(O,open(OUT+"motionfit_"+("_".join(sys.argv[1:]).replace(".npz","") or "real_even_held"+os.environ.get("HELDBLK",""))+".json","w"),indent=1)
