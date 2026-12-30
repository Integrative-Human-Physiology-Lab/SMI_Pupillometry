"""time added to the blend: maps of neighbouring frames are laid on this frame by the picture's own movement (dense flow, as in carry_dense: flow on the fine-detail picture) and averaged. each neighbour counts only where the moved picture agrees with this one.
usage: intime.py "set name". compares: this frame only | +-1,2 | +-1..4 | +-1..8 ; control: neighbours laid on 8 px beside (must not help)"""
from blend import *;from tracer import one;import pickle,time;from concurrent.futures import ProcessPoolExecutor
hp=lambda a:np.clip((np.minimum(cv2.GaussianBlur(a,(0,0),1),190)-cv2.GaussianBlur(np.minimum(a,190),(0,0),10))*4+128,0,255).astype(np.uint8)
RD=lambda f:cv2.imread(f"{M}f/{f}.png",0).astype(np.float32)
def flow(b,a):          # where each spot of frame b lies in frame a (px, full size)
    d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);d.setFinestScale(1);return d.calc(hp(RD(b)),hp(RD(a)),None)
def compose(F1,F2):     # b->m, m->a : b->a
    y,x=np.mgrid[0:F1.shape[0],0:F1.shape[1]].astype(np.float32);return F1+cv2.remap(F2,x+F1[...,0],y+F1[...,1],1,borderMode=cv2.BORDER_REPLICATE)
def small(F):return cv2.resize(F,None,fx=Z,fy=Z,interpolation=cv2.INTER_AREA)[:HH,:WW]*Z
def lay(L,F,push=0.):   # 12 x H x W map of the other frame on this one, directions turned with the local turn of the field
    y,x=np.mgrid[0:HH,0:WW].astype(np.float32);return np.stack([cv2.remap(q,x+F[...,0]+push,y+F[...,1],1,borderMode=cv2.BORDER_CONSTANT,borderValue=-6) for q in L])
def agree(b,a,F):       # 0..1: local match of the moved fine-detail picture
    y,x=np.mgrid[0:1080,0:960].astype(np.float32);A=cv2.remap(hp(RD(a)).astype(np.float32),x+F[...,0],y+F[...,1],1)-128;B=hp(RD(b)).astype(np.float32)-128;g=lambda q:cv2.GaussianBlur(q,(0,0),9);c=g(A*B)/np.sqrt(g(A*A)*g(B*B)+25);return cv2.resize(np.clip(c,0,1),None,fx=Z,fy=Z,interpolation=cv2.INTER_AREA)[:HH,:WW]
def chain(f,R,have):    # flows f -> f+d, step by step through neighbours
    o={}
    for s in(1,-1):
        F=None
        for d in range(1,R+1):
            a,m=f+s*d,f+s*(d-1)
            if a not in have:break
            q=flow(m,a);F=q if F is None else compose(F,q);o[s*d]=F
    return o
if __name__=="__main__":
    nm=sys.argv[1];K=SETS[nm];R=8;have={f for _,f in json.load(open(M+"frames.json"))};clip={f:c for c,f in json.load(open(M+"frames.json"))};mc2_gpu.acquire("lash blend in time");T_=traced();rng=np.random.default_rng(0);S={f:samples(T_[f],rng) for f in FULL};XS={};t0=time.time();OFF=(-.5,.5,1.5,2.5,3.5);EX=ProcessPoolExecutor(8);J=[];os.makedirs("maps",exist_ok=True)
    for f in FULL:
        s=torch.tensor(S[f][:,:3]).round().long().to(dev);XS[f]=torch.cat([feats(f,k)[s[:,2],:,s[:,1],s[:,0]].float() for k in K],1)
    for c in sorted(set(CLIP.values())):
        tr=[f for f in FULL if CLIP[f]!=c];nets=train(torch.cat([XS[f] for f in tr]),torch.tensor(np.concatenate([S[f][:,3] for f in tr]),device=dev).float(),torch.tensor(np.concatenate([S[f][:,4] for f in tr]),device=dev).float());torch.save([n.state_dict() for n in nets],f"mix_without_clip{c}.pt");C={}
        for f in [f for f in FULL if CLIP[f]==c]:
            fl=chain(f,R,{g for g in have if clip[g]==c})
            for g in [f]+[f+d for d in fl]:
                if g not in C:C[g]=np.clip(run(nets,g,K).astype(np.float32),-8,8);np.save(f"maps/{g}.npy",C[g].astype(np.float16))
            A={d:agree(f,f+d,F) for d,F in fl.items()};print(f,"neighbours",len(fl),"agreement",{d:round(float(np.median(A[d][:,:470])),2) for d in sorted(A)},"%.0f s"%(time.time()-t0),flush=True)
            for tag,r,push in(("this frame only",0,0),("with 1-2 before and after",2,0),("with 1-4",4,0),("with 1-8",8,0),("control: 1-4 laid 8 px beside",4,8*Z)):
                n=C[f].copy();w=np.ones((HH,WW),np.float32)
                for d,F in fl.items():
                    if abs(d)>r:continue
                    a=np.clip((A[d]-.5)/.3,0,1);n+=a*lay(C[f+d],small(F),push);w+=a
                J+=[((tag,f,o),EX.submit(one,((n/w).astype(np.float32),o,T_[f]))) for o in OFF]
    r={k:q.result() for k,q in J};pickle.dump(r,open("intime.pkl","wb"))
    for tag in dict.fromkeys(k[0] for k in r):
        t=lambda o:np.mean([r[tag,f,o][0] for f in FULL],0);b=max(OFF,key=lambda o:2*t(o)[0]*t(o)[1]/(t(o)[0]+t(o)[1]+1e-9));a=t(b);print("%-32s at %+.1f covered %.2f right %.2f both %.2f | whole %.2f | outside %.0f px | lines %.0f | per frame both %s"%(tag,b,a[0],a[1],2*a[0]*a[1]/(a[0]+a[1]),*a[2:],np.round([2*x[0]*x[1]/(x[0]+x[1]+1e-9) for x in [r[tag,f,b][0] for f in FULL]],2)),flush=True)
    EX.shutdown();mc2_gpu.release();print("TIMEDONE")
