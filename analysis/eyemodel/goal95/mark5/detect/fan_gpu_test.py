# GPU: do the tracked lashes' shadows add to (glued pattern + lid shadow) on unseen blocks? real and wrong sets treated ALIKE (mean of the same solutions). ~230 wrong sets: turned, mirrored, wrong frames; by height scale; by lamp angle. PLANT=x adds the shadow with .5 mm height error, a 3 mm lamp and a random row
import sys,os,time,pickle;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import fan_gpu as G,numpy as np,torch;E,FS,LN=G.E,G.FS,G.LN;PL=float(os.environ.get("PLANT","0"))
def run(c):
    t0=time.time();G.AMP,G.SEED=PL,c;z=G.setup(c);f=G.Fast(z);n=z.n;LP=[FS.LAMPS[l] for l in LN];M=lambda fn,lamps=LP:sum(f.draw(fn(X),lamps) for X in z.tracked)/len(z.tracked)
    S=M(f.world);real=f.gain(S);W={}
    for m in(False,True):
        for a in np.arange(-24,24.1,.5):
            if m or abs(a)>=3:W["mirror" if m else "turn",a]=f.gain(M(lambda X:f.world(FS.turn(X,a,m))))
    for sh in range(3,n-2):W["time",sh]=f.gain(torch.roll(S,-sh,0))
    def scale(X,h):Y=f.world(X).cpu().numpy();q=Y.reshape(-1,3).astype(float);return torch.as_tensor(E.lift(E.cam(q),h*(np.linalg.norm(q,axis=1)-12)).reshape(Y.shape),dtype=torch.float32,device="cuda")
    H={h:f.gain(M(lambda X:scale(X,h))) for h in(0,.25,.5,.75,1,1.25,1.5,2,3)};A={};L0=LP[0]-E.POS;x,y,w=L0@E.RT,L0@E.UP,L0@E.FW
    for a in range(-170,181,10):t=np.deg2rad(a);A[a]=f.gain(M(f.world,[E.POS+(x*np.cos(t)-y*np.sin(t))*E.RT+(x*np.sin(t)+y*np.cos(t))*E.UP+w*E.FW]))
    print("clip %d, %d frames, %d lashes, %d solutions, %.0f s%s | gain x1e4 real %+.1f, blocks %s"%(c+1,n,z.tracked[0].shape[0],len(z.tracked),time.time()-t0," PLANTED %.1f"%PL if PL else "",real.mean(),real.round(1)))
    for k in("turn","mirror","time"):v=np.array([q.mean() for (a,_),q in W.items() if a==k]);print("   %-6s %3d wrong sets: median %+.1f, 95%% %+.1f, best %+.1f | share as good as real %.3f"%(k,len(v),np.median(v),np.percentile(v,95),v.max(),(v>=real.mean()).mean()))
    print("   height x"," ".join("%s:%+.1f"%(h,v.mean()) for h,v in H.items()));print("   near lamp turned (deg)"," ".join("%d:%+.1f"%(a,v.mean()) for a,v in A.items()),flush=True);return c,real,W,H,A
if __name__=="__main__":Z=[run(int(c)-1) for c in os.environ.get("CLIPS","1,2,3,5").split(",")];pickle.dump(Z,open("detect/fan_gpu_test%s.pkl"%(PL or ""),"wb"))
