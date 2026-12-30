# hundreds of possibilities (Valentin 2026-12-27). Random mixes of: each trident lash stops at K or runs on (start length 30-150 px, start turn, start bend), each in front of or behind K; K's second hair ends / joins / slides / straight on / absent.
# Stage 1: short fit on frames 31, 34, 37. Stage 2: best 14 by the FITTED frames only -> full fit -> unseen frames. The traced piece below K and the lash lengths before the blink are never used; both are checked at the end.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
import io,contextlib,time
from run_long import *
Q=("18","?","19")
class Mix(Long):
    def __init__(s,h):
        super().__init__("behind",70.);s.h=h;s.k67=h["k"]
        if h["k"]=="no":s.names=["K","18","?","19"]
        nk=len(s.names)-3;s.nk=nk;g=lambda x:torch.tensor(x,device=dev,dtype=torch.float32).requires_grad_();s.near=[-1]*(nk+3)
        s.z=g([[68.5]*2]*nk+[[67. if f else 70.]*2 for f in h["front"]]);s.w=g([[ln(.09)]*3]*(nk+3));s.rho=g([1.5]*(nk+3));s.L=g([float(x) for x in h["L"]]);s.a=g(h["a"]);s.b=g(h["b"])
    def lines(s,F):
        P0,N0=Tree.lines(s,F);P=[P0[i] for i in range(s.nk)]
        for i,q in enumerate(Q):
            v=torch.linspace(0,1,E_+1,device=dev)[1:];L=s.L[i] if s.h["run"][i] else torch.tensor(F["d"+q]+2.,device=dev);h=F["h"+q];th=F["t"+q]+s.a[i]+s.b[i]*v*L/60;P.append(torch.cat([h,h[-1]+torch.cumsum(torch.stack([torch.cos(th),torch.sin(th)],-1)*L/E_,0)]))
        P=torch.stack(P);t=torch.cat([P[:,1:2]-P[:,:1],P[:,2:]-P[:,:-2],P[:,-1:]-P[:,-2:-1]],1).detach();t=t/t.norm(dim=-1,keepdim=True).clamp(min=1e-6);return P,torch.stack([-t[...,1],t[...,0]],-1)
    def reg(s):return Tree.reg(s)+2.*(s.a**2).mean()+.6*(s.b**2).mean()+.3*(torch.relu(s.w[s.nk:,2]-s.w[s.nk:,1])**2).mean()
    def clamp(s):
        Tree.clamp(s)
        with torch.no_grad():
            s.L.clamp_(4,150);s.z[:s.nk].clamp_(64.,72.);lo,hi=float(s.z[:s.nk].min()),float(s.z[:s.nk].max())
            for i,f in enumerate(s.h["front"]):s.z[s.nk+i].clamp_(max=lo-.4) if f else s.z[s.nk+i].clamp_(min=hi+.4,max=72.9)
def short(M,it=110):
    pf=[new(len(M.names)) for _ in TR];op=torch.optim.Adam(M.par()+[dict(params=[o for o,_ in pf],lr=.1),dict(params=[b for _,b in pf],lr=.07)])
    for i in range(it):
        op.zero_grad();t=M.reg()
        for f,(o,b) in zip(TR,pf):t=t+obj(M.render(FR[f],o,b),FR[f])+.02*(o**2).sum()/12+reg(o*0,b)
        t.backward();op.step();M.clamp()
    return float(t.detach()),float(np.mean([L1(M.render(FR[f],o,b).detach(),FR[f],"mc") for f,(o,b) in zip(TR,pf)]))
def draw(r):
    run=[bool(x) for x in r.random(3)<.72];return dict(run=run,front=[bool(x) for x in r.random(3)<.5],L=r.uniform(30,150,3).round().tolist(),a=r.normal(0,.08,3).round(3).tolist(),b=r.normal(-.05,.15,3).round(3).tolist(),k=str(r.choice(["ends","joins","slides","straight on","no"],p=[.23,.23,.23,.23,.08])))
if __name__=="__main__":
    n=int(sys.argv[1]);r=np.random.default_rng(5);H=[];t0=time.time()
    for i in range(n):
        h=draw(r);M=Mix(h);c,m=short(M);H.append(dict(h=h,cost=c,cross=m,L=M.L.tolist(),a=M.a.tolist(),b=M.b.tolist()))
        if i%20==0:json.dump(H,open("detect/many1.json","w"));print(i,"best %.3f, %.0f s"%(min(x["cost"] for x in H),time.time()-t0),flush=True)
    json.dump(H,open("detect/many1.json","w"));S=sorted(H,key=lambda x:x["cost"]);out=[]
    for x in S[:14]:
        h={**x["h"],"L":x["L"],"a":x["a"],"b":x["b"]};M=Mix(h);_,im,tr=run(M,240,160);e=np.array([score(T_(a),FR[f]) for a,f in zip(im,TE)]);d={}
        for i,q in enumerate(Q):d[q]=round(float(np.mean([np.mean([np.hypot(*(rs(M.lines(FR[f])[0][M.nk+i].detach().cpu().numpy(),300)-p).T).min() for p in FR[f]["end"][0].cpu().numpy()]) for f in TE])),1)
        out.append(dict(h=h,fit=tr,test=e.tolist(),L=M.L.tolist(),a=M.a.tolist(),b=M.b.tolist(),z=M.z.tolist(),dist=d,rho=torch.sigmoid(M.rho).tolist(),w=M.w.exp().tolist()));np.save("detect/many_%d.npy"%(len(out)-1),np.array(im));json.dump(out,open("detect/many2.json","w"))
        print("K2 %-11s"%h["k"]," ".join("%s:%s"%(q,("%s %d"%("front" if f else "behind",l)) if ru else "stops(%s)"%("f" if f else "b")) for q,f,ru,l in zip(Q,h["front"],h["run"],M.L.tolist())),"| fit %.2f unseen %.2f crossing %.2f below %.2f"%(tr,*e.mean(0)),"| to piece",d,flush=True)
