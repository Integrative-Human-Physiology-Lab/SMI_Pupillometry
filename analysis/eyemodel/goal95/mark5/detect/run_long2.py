# Valentin 2026-12-27: "the trident is long and behind K". Each trident lash is carried on past its trace as a smooth curve: small turn, bend and length free, the same in all frames (stiff).
# The traced piece below K is NOT given to any version. Versions: stops at K / long, behind K / long, in front of K / long only one of them. K = two joining hairs in all.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
import run_tree as RT
from run_tree import *
E_=26                                                     # points on the carried-on part
def prep(n):
    F=FR[n];o={q:rs(np.array(v)-[900,0],60) for q,v in A[str(42608+n)].items()};k=np.array(K[str(n)])-[900,0]
    for q in("18","?","19"):
        h=o[q];h=h[h[:,0]>X0-12];h=rs(h,60)[:57];s=h[-1]-h[-14];th=np.arctan2(s[1],s[0]);F["h"+q]=T_(rs(h,NP-E_));F["t"+q]=float(th)
        x=h[-1];d=0;p=x.copy()
        while p[1]<np.interp(p[0],k[:,0],k[:,1]) and d<120:p=p+[np.cos(th),np.sin(th)];d+=1
        F["d"+q]=float(d)
    g=F["g"].cpu().numpy();glint=cv2.dilate((cv2.GaussianBlur(g,(0,0),1)>95).astype(np.uint8),np.ones((9,9)))>0;ke=np.interp(xx,k[:,0],k[:,1])
    zone=(xx>690)&(yy>ke-28)&(yy<ke+62)&~glint&(yy<Y0+H-6);F["m"]=T_(((F["m"].cpu().numpy()>0)|zone)&~glint);F["mb"]=T_((xx>700)&(yy>ke+9)&(yy<ke+62)&~glint);F["mc"]=T_(zone&(yy<ke+30))
for n in FR:prep(n)
print("distance from each lash end to K, px:",{n:[FR[n]["d"+q] for q in("18","?","19")] for n in FR},flush=True)
class Long(Tree):
    def __init__(s,mode,L0=70.,only=None):
        super().__init__("joins","none");s.names=["K","67","18","?","19"];s.mode=mode;s.only=only;g=lambda x:torch.tensor(x,device=dev,dtype=torch.float32).requires_grad_()
        s.a=g([0.]*3);s.b=g([-.1]*3);s.L=g([L0]*3);zt=70. if mode!="front" else 67.;zk=67. if mode!="front" else 70.;s.z=g([[zk]*2]*2+[[zt]*2]*3);s.w=g([[ln(.09)]*3]*5);s.rho=g([1.5]*5);s.near=[-1]*5
    def par(s):return super().par()+[dict(params=[s.a,s.b],lr=.01),dict(params=[s.L],lr=1.)]
    def lines(s,F):
        P0,N0=super().lines({**F,"18":F["18"],"?":F["?"],"19":F["19"]});P=[P0[0],P0[1]]
        for i,q in enumerate(("18","?","19")):
            h=F["h"+q];stop=s.mode=="stop" or (s.only is not None and q!=s.only);v=torch.linspace(0,1,E_+1,device=dev)[1:]
            L=torch.tensor(F["d"+q]+2.,device=dev) if stop else s.L[i];th=F["t"+q]+s.a[i]+s.b[i]*v*L/60;st=torch.stack([torch.cos(th),torch.sin(th)],-1)*L/E_;P.append(torch.cat([h,h[-1]+torch.cumsum(st,0)]))
        P=torch.stack(P);t=torch.cat([P[:,1:2]-P[:,:1],P[:,2:]-P[:,:-2],P[:,-1:]-P[:,-2:-1]],1).detach();t=t/t.norm(dim=-1,keepdim=True).clamp(min=1e-6);return P,torch.stack([-t[...,1],t[...,0]],-1)
    def reg(s):return super().reg()+2.*(s.a**2).mean()+.6*(s.b**2).mean()+(.3*torch.relu(s.w[2:,2]-s.w[2:,1])**2).mean()
    def clamp(s):
        super().clamp()
        with torch.no_grad():
            s.L.clamp_(4,150);k=s.z[:2].mean()
            if s.mode=="front":s.z[2:].clamp_(max=float(k)-.4)
            else:s.z[2:].clamp_(min=float(s.z[:2].max())+.4,max=72.9);s.z[:2].clamp_(max=72.)
def score(im,F):return [L1(im,F,m) for m in("m","mc","mb")]
if __name__=="__main__":
    out={};best={};V=[("long, in front of K (start length %d)"%L,"front",L,None) for L in(110,140)]+[("long, behind K (start length 140)","behind",140,None)]+[("only %s long, behind K (start 110)"%q,"behind",110,q) for q in("18","?","19")]
    for nm,mode,L0,only in V:
        torch.manual_seed(0);M=Long(mode,float(L0),only);_,im,tr=run(M);r=np.array([score(T_(a),FR[n]) for a,n in zip(im,TE)])
        print("%-36s fit %.2f unseen: all %.2f, crossing %.2f, below K %.2f"%(nm,tr,*r.mean(0)),"| below K",r[:,2].round(2).tolist(),"| length past trace 18/?/19",M.L.detach().cpu().numpy().round().tolist(),"turn deg",np.degrees(M.a.detach().cpu().numpy()).round(1).tolist(),"bend deg",np.degrees(M.b.detach().cpu().numpy()*M.L.detach().cpu().numpy()/60).round().tolist(),"z",M.z.mean(1).detach().cpu().numpy().round(1).tolist(),flush=True)
        # blind check: how far do the carried-on lashes pass from the traced piece below K (never shown to the fit)?
        d={}
        for i,q in enumerate(("18","?","19")):
            e=[]
            for n in TE:
                P=M.lines(FR[n])[0][2+i].detach().cpu().numpy();p=FR[n]["end"][0].cpu().numpy();e.append(np.mean([np.hypot(*(rs(P,300)-x).T).min() for x in p]))
            d[q]=round(float(np.mean(e)),1)
        print("      distance to the traced piece below K, px:",d,flush=True)
        out[nm]=dict(fit=tr,test=r.tolist(),L=M.L.tolist(),a=M.a.tolist(),b=M.b.tolist(),z=M.z.tolist(),w=M.w.exp().tolist(),rho=torch.sigmoid(M.rho).tolist(),dist=d);np.save("detect/long2_%d.npy"%(len(out)-1),np.array(im));json.dump(out,open("detect/long2.json","w"))
