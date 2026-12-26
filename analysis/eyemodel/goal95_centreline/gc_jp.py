"""JOINT TRACE OF ONE PASSAGE (PREREG_joint_passage.json). usage: gc_jp.py tiles | single <frame> | run <tag> <frames,> <start tag> <sweeps>.  start tag: F = lines followed from the start frame, <frame> = independent trace of that frame
-> joint_<tag>.pkl: lashes x frames, raw crop px"""
import os; os.environ.setdefault("BEND","40")
from gc_pfollow import *
import gc_bezj as BJ
PN=os.environ.get("PASS","56291"); R=pickle.load(open(OUT+"pass_skin.pkl","rb"))[PN]; REFF=R["ref"]; MID=R["mid"]; FR=[f for f in range(R["a"],R["b"]+1) if f!=MID]; PHI=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/lid_phi.npy")
def path(a,b): s=[f for f in (range(a,b+1) if b>=a else range(a,b-1,-1)) if f!=MID or f in (a,b)]; return s
def go(P,a,b):
    P=np.asarray(P,float); s=path(a,b)
    for x,y in zip(s[:-1],s[1:]): P=carry(P,x,y,R)
    return P
pr_=R["pol"][REFF]; X0,Y00=(np.floor(pr_.min(0)).astype(int)-12).clip(0); X1,Y1=(np.ceil(pr_.max(0)).astype(int)+12); X1=min(X1,620); W_,H__=X1-X0,Y1-Y00; O_=np.array([X0,Y00],float)
def tiles():
    gx,gy=np.meshgrid(X0+np.arange(W_),Y00+np.arange(H__)); G=np.stack([gx,gy],-1).reshape(-1,2).astype(float); w=np.zeros(F[REFF].shape,np.uint8); cv2.fillPoly(w,[np.round(pr_).astype(np.int32)],1); w=w[Y00:Y1,X0:X1]
    for f in FR:
        q=go(G,REFF,f).reshape(H__,W_,2).astype(np.float32); I=cv2.remap(F[f],q[...,0],q[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); m=cv2.remap(mask(F[f]).astype(np.float32),q[...,0],q[...,1],cv2.INTER_LINEAR,borderValue=0)>.9; np.savez_compressed(OUT+f"stack_KJ{f}.npz",mean=I.astype(np.float32),mask=m&(w>0))
    print("tiles",FR,(W_,H__),{k:(round(v[2],2),round(v[3],2)) for k,v in R["T"].items()})
def prec(fr):
    p=np.array([PHI[f] for f in FR]); p=(np.array([PHI[f] for f in fr])-p.mean())/p.std(); C=.7**2*np.eye(len(fr))+3.**2*np.outer(p,p)+100.**2; return np.linalg.inv(C)
def rawfit(C,par,fr,its=300):
    """C: n x K x 4 x 2 in tile px of the reference pose -> joint fit in the raw frames, tied as in the model"""
    n,K=C.shape[:2]; Cs=[];off=np.zeros((n,K,4,2)); B=[]; hs=[]
    for f in fr: p=R["pol"][f]; lo=(np.floor(p.min(0)).astype(int)-14).clip(0); hi=np.minimum(np.ceil(p.max(0)).astype(int)+14,[620,600]); B.append((lo,hi))
    w=max((hi-lo)[0] for lo,hi in B); h=max((hi-lo)[1] for lo,hi in B)+16; I=np.full((h*K,w),100.,np.float32); M=np.zeros_like(I); out=np.zeros((n,K,4,2)); org=[]
    for k,(f,(lo,hi)) in enumerate(zip(fr,B)):
        a=F[f][lo[1]:hi[1],lo[0]:hi[0]]; I[k*h:k*h+a.shape[0],:a.shape[1]]=a; q=np.zeros(F[f].shape,np.uint8); cv2.fillPoly(q,[np.round(R["pol"][f]).astype(np.int32)],1); m=(mask(F[f])&(cv2.dilate(q,np.ones((15,15)))>0))[lo[1]:hi[1],lo[0]:hi[0]]; M[k*h:k*h+a.shape[0],:a.shape[1]]=m; org.append(lo-np.array([0,k*h]))
        for i in range(n): c=BZ.bez_of(go(resample(bz(C[i,k],200))+O_,REFF,f)-org[k]); out[i,k]=c; off[i,k]=c-C[i,k]
    f_=BJ.fitb(torch.as_tensor(I,device="cuda"),torch.as_tensor(M,device="cuda"),out.reshape(-1,4,2),par,None,its=its,KB=14,bgw=2.,couple=(K,off,prec(fr)))
    return dict(frames=fr,C=f_["C"].reshape(n,K,4,2)+np.array(org,float)[None,:,None],par={q:v.reshape((n,K)+v.shape[1:]) for q,v in f_["par"].items()},con=np.array([np.median(c) for c in f_["con"]]).reshape(n,K),move=float(np.median(np.abs(f_["C"]-out.reshape(-1,4,2)))))
def run(tag,fr,st,sweeps):
    import gc_bezsearch as BS,gc_shared as GS
    BS.BZ=BJ; GS.BZ=BJ; GS.TIE=prec(fr); t=time.time()
    if st=="F": L=pickle.load(open(OUT+f"follow_{PN}.pkl","rb"))["P"]
    else: L=[go(p,int(st),REFF) for p in load(int(st))[0]]
    L=[resample(p) for p in L]; cs=[BS.cub(p-O_)[0] for p in L if len(p)>=12]; torch.cuda.reset_peak_memory_stats(); GS.run([f"J{f}" for f in fr],sweeps,"J"+tag,start=cs); D=[pickle.load(open(OUT+f"trace_KJ{tag}_J{f}.pkl","rb")) for f in fr]; C=np.stack([d["C"] for d in D],1); par={q:np.stack([d["par"][q] for d in D],1).reshape((-1,)+D[0]["par"][q].shape[1:]) for q in D[0]["par"]}
    r=rawfit(C,par,fr); r.update(tag=tag,start=st); pickle.dump(r,open(OUT+f"joint_{tag}.pkl","wb")); print(tag,"frames",fr,"start",st,len(cs),"-> lashes",len(C),"raw fit moved",round(r["move"],2),"peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),f"{time.time()-t:.0f}s",flush=True)
if __name__=="__main__":
    a=sys.argv[1:]
    if a[0]=="tiles": tiles()
    elif a[0]=="single":
        for f in map(int,a[1:]):
            w=np.zeros(F[f].shape,np.uint8); cv2.fillPoly(w,[np.round(R["pol"][f]).astype(np.int32)],1); np.savez_compressed(OUT+f"stack_KP{f}.npz",mean=F[f][140:580],mask=(mask(F[f])&(w>0))[140:580])
            import gc_shared as GS; GS.run([f"P{f}"],11,f"P{f}")
    elif a[0]=="restart":
        import gc_bezsearch as BS,gc_shared as GS; GS.run([f"P{REFF}"],11,f"Q{REFF}",start=[BS.cub(resample(go(p,int(a[1]),REFF))-[0,Y0])[0] for p in load(int(a[1]))[0]])
    else:
        for i in range(1,len(a),4): run(a[i],[int(x) for x in a[i+1].split(",")],a[i+2],int(a[i+3])); mc2_gpu.between()
