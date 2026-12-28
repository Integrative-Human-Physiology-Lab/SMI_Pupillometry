# GPU: do the tracked lashes' shadows add to (glued pattern + lid shadow) on unseen blocks? against ~300 wrong sets (turned, mirrored, wrong frames), by height scale, by lamp angle. PLANT=x adds the shadow with .5 mm height error, a 3 mm lamp and a random row
import sys,os,time,pickle;sys.path.insert(0,"detect")
import fan_gpu as G,numpy as np,torch;E,FS,LN=G.E,G.FS,G.LN;PL=float(os.environ.get("PLANT","0"));SETS=[[0,1,2,3],[0,1,2,3,4,5,6]]
def run(c):
    t0=time.time()
    if PL:G.AMP=PL;G.SEED=c
    z=G.setup(c);n=z.n;tr=[torch.as_tensor(x,dtype=torch.float32,device="cuda") for x in z.tracked]
    R=[torch.as_tensor(r.T,dtype=torch.float32,device="cuda") for r in z.RM];T=[torch.as_tensor(t,dtype=torch.float32,device="cuda") for t in z.TM]
    def stack(X,lamps):return [torch.stack([z.pick(10*G.gdog(G.glog(X@R[i]+T[i],L)),i) for L in lamps],1) for i in range(n)]
    def gain(S,k=3):r,_=z.score(S,[[0,1,2,3],[0,1,2,3]+list(range(4,4+k))]);return 1e4*(r[:,1]-r[:,0])
    LP=[FS.LAMPS[l] for l in LN];S=stack(tr[0],LP);real=gain(S);ang=[a for a in np.arange(-24,24.1,.5) if abs(a)>=3];W={}
    for a in ang:W["turn",a]=gain(stack(torch.as_tensor(FS.turn(z.tracked[0],a,False),dtype=torch.float32,device="cuda"),LP))
    for a in np.arange(-24,24.1,.5):W["mir",a]=gain(stack(torch.as_tensor(FS.turn(z.tracked[0],a,True),dtype=torch.float32,device="cuda"),LP))
    # wrong frames: another frame's shadow picture shifted in time
    M=[torch.stack([10*G.gdog(G.glog(tr[0]@R[i]+T[i],L)) for L in LP],-1) for i in range(n)]
    for sh in range(3,n-2):W["time",sh]=gain([M[(i+sh)%n].reshape(-1,3)[z.ok[i]] for i in range(n)])
    H={};A={}
    for h in(0,.25,.5,.75,1,1.25,1.5,2,3):
        q=[]
        for i in range(n):f=(z.tracked[0]@z.RM[i].T+z.TM[i]);g=f.reshape(-1,3);Y=E.lift(E.cam(g),h*(np.linalg.norm(g,axis=1)-12)).reshape(f.shape);q.append(torch.stack([z.pick(10*G.gdog(G.glog(Y,L)),i) for L in LP],1))
        H[h]=gain(q)
    L0=LP[0]-E.POS;x,y,w=L0@E.RT,L0@E.UP,L0@E.FW
    for a in range(-170,181,10):t=np.deg2rad(a);A[a]=gain(stack(tr[0],[E.POS+(x*np.cos(t)-y*np.sin(t))*E.RT+(x*np.sin(t)+y*np.cos(t))*E.UP+w*E.FW]),1)
    print("clip %d, %d frames, %d lashes, %.0f s%s | gain x1e4 real %+.1f, blocks %s"%(c+1,n,z.tracked[0].shape[0],time.time()-t0," PLANTED %.1f"%PL if PL else "",real.mean(),real.round(1)))
    for k in("turn","mir","time"):v=np.array([q.mean() for (a,_),q in W.items() if a==k]);print("   %-5s %3d wrong sets: median %+.1f, 95%% %+.1f, best %+.1f | share as good as real %.3f"%(k,len(v),np.median(v),np.percentile(v,95),v.max(),(v>=real.mean()).mean()))
    print("   height x"," ".join("%s:%+.1f"%(h,v.mean()) for h,v in H.items()));print("   near lamp turned (deg)"," ".join("%d:%+.1f"%(a,v.mean()) for a,v in A.items()),flush=True);return c,real,W,H,A
if __name__=="__main__":Z=[run(int(c)-1) for c in os.environ.get("CLIPS","1,2,3,5").split(",")];pickle.dump(Z,open("detect/fan_gpu_test%s.pkl"%(PL or ""),"wb"))
