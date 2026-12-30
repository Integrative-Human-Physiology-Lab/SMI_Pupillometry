# K gets the same freedom as the trident (Valentin 2026-12-27: "I don't see K changing like T is"). K's traced tip is used only up to x = 700; past it: as traced / stops there / one free tip / splits into two free tips. Mixed with one hair / 2nd hair ends / joins / straight on, and with the trident long behind or in front.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from run_many import *
XC=700.;HN=26;KN=NP-HN
def at_(p,i):j=i.floor().long().clamp(0,len(p)-2);f=(i-j)[:,None];return p[j]*(1-f)+p[j+1]*f
class KMix(Mix):
    def __init__(s,h):super().__init__(h);g=lambda x:torch.tensor(x,device=dev,dtype=torch.float32).requires_grad_();s.kL=g([70.,60.]);s.ka=g([0.,0.] if h["tip"]!="splits" else [-.15,.25]);s.kb=g([-.1,-.1])
    def par(s):return super().par()+[dict(params=[s.ka,s.kb],lr=.01),dict(params=[s.kL],lr=1.)]
    def lines(s,F):
        P,N=super().lines(F);t=s.h["tip"]
        if t=="as traced":return P,N
        P=list(P.unbind(0))
        for i in range(s.nk):
            if i==1 and t!="splits":
                if s.h["k"] not in("joins","slides"):continue
            p=P[i];c=int((p[:,0]<XC).sum());c=max(c,8);hd=at_(p,torch.linspace(0,c-1.001,HN,device=dev));d=(hd[-1]-hd[-6]).detach();th0=torch.atan2(d[1],d[0]);j=i if t=="splits" else 0;v=torch.linspace(0,1,KN+1,device=dev)[1:]
            L=torch.tensor(3.,device=dev) if t=="stops early" else s.kL[j];th=th0+(0 if t=="stops early" else s.ka[j]+s.kb[j]*v*L/60)*torch.ones(KN,device=dev);P[i]=torch.cat([hd,hd[-1]+torch.cumsum(torch.stack([torch.cos(th),torch.sin(th)],-1)*L/KN,0)])
        P=torch.stack(P);q=torch.cat([P[:,1:2]-P[:,:1],P[:,2:]-P[:,:-2],P[:,-1:]-P[:,-2:-1]],1).detach();q=q/q.norm(dim=-1,keepdim=True).clamp(min=1e-6);return P,torch.stack([-q[...,1],q[...,0]],-1)
    def reg(s):return super().reg()+1.*(s.ka**2).mean()+.4*(s.kb**2).mean()
    def clamp(s):
        super().clamp()
        with torch.no_grad():s.kL.clamp_(4,110)
if __name__=="__main__":
    J={**json.load(open("detect/long.json")),**json.load(open("detect/long2.json"))};T_h={"behind":J["long, behind K (start length 110)"],"front":J["long, in front of K (start length 110)"]}
    for n in(29,30,40,41):FR[n]=frame(n);prep(n)
    out=[];t0=time.time();C=[("joins","one free tip"),("joins","splits"),("no","one free tip"),("ends","one free tip"),("joins","stops early"),("straight on","one free tip"),("no","as traced"),("ends","as traced"),("straight on","as traced"),("no","stops early"),("joins","as traced")]
    for wh in("behind","front"):
        for k,tip in C:
            g=T_h[wh];h=dict(run=[True]*3,front=[wh=="front"]*3,L=g["L"],a=g["a"],b=g["b"],k=k,tip=tip);M=KMix(h);_,im,tr=run(M,220,130);e=np.array([score(T_(a),FR[f]) for a,f in zip(im,TE)])
            with torch.no_grad():X={str(42608+f):{nm:np.round(np.array(p.cpu())[::2]+[900,0],1).tolist() for nm,p in zip(["K","K2"][:M.nk]+[q+"l" for q in Q],M.lines(FR[f])[0])} for f in sorted(FR)}
            out.append(dict(h=h,fit=tr,test=e.tolist(),L=M.L.tolist(),a=M.a.tolist(),b=M.b.tolist(),kL=M.kL.tolist(),z=M.z.tolist(),lines=X));json.dump(out,open("detect/runk.json","w"));print("K %-11s tip %-13s T %-6s"%(k,tip,wh),"fit %.2f unseen %.2f crossing %.2f below %.2f"%(tr,*e.mean(0)),"tip length",M.kL.detach().cpu().numpy().round().tolist(),"| %.0f s"%(time.time()-t0),flush=True)
