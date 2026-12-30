# ways to model clump K as something flexible; trident and the piece below K stay single hairs in all of them. Shared shape fitted on frames 31, 34, 37; tested on 32, 33, 35, 36, 38, 39.
# In a test frame every model gets the same freedom (small sideways shift of the traced lines, smooth background); where K's strands sit there is PREDICTED from the fitted frames (in between: interpolated, after: held).
import sys,time;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from sandbox import *
TR=[31,34,37];TE=[32,33,35,36,38,39];FR={n:frame(n) for n in TR+TE};ln=lambda x:float(np.log(x))
MODELS={"one hair":(1,0,0),"one hair, thickness changes along it":(1,1,0),"2 strands, stiff":(2,0,0),"3 strands, stiff":(3,0,0),"2 strands, can split over time":(2,0,1),"3 strands, can split over time":(3,0,1),"3 strands, split + thickness":(3,1,1),"5 strands, can split over time":(5,0,1)}
class Mod:
    def __init__(s,m,side):
        s.k,s.tap,s.mov=m;k=s.k;g=lambda x:torch.tensor(x,device=dev,dtype=torch.float32).requires_grad_();s.side=[side[0]]*k+[side[1]]*4
        d=np.linspace(-1,1,k)*min(3.,1.5*k) if k>1 else np.zeros(1);s.d=g(np.tile(d[None,:,None],(len(TR),1,3)).tolist())       # sideways place of each strand, px, at start / middle / end, per fitted frame
        s.z=g([[73+side[0]*(4 if k>1 else 5.5)]*2]*k+[[73+side[1]*q]*2 for q in(4,4.5,3,4)]);s.w=g([[ln(.09)]*3]*k+[[ln(.09)]*3]*4);s.rho=g([1.5]*(k+4))
    def par(s):return [dict(params=[s.z],lr=.06),dict(params=[s.w,s.rho],lr=.02),dict(params=[s.d],lr=.08)]
    def dd(s,n):
        a=s.d if s.mov else s.d.mean(0,keepdim=True).expand_as(s.d);j=int(np.clip(np.searchsorted(TR,n,"right")-1,0,len(TR)-2));t=float(np.clip((n-TR[j])/(TR[j+1]-TR[j]),0,1));return a[j]*(1-t)+a[j+1]*t
    def render(s,F,o,b):
        k=s.k;L=torch.cat([F["L"][:1].expand(k,-1,-1),F["L"][1:]]);N=torch.cat([F["N"][:1].expand(k,-1,-1),F["N"][1:]]);off=torch.cat([o[:1]+s.dd(F["n"]),o[1:]]);p=L+(off@kn)[...,None]*N;z=s.z[:,:1]*(1-u)+s.z[:,1:]*u
        w=s.w if s.tap else s.w.mean(1,keepdim=True).expand(-1,3);r=torch.exp(w@kn)/2;Tt,_,_=ren.lash_layers(view,lift(p,z),r,torch.sigmoid(s.rho));return R.enc(torch.exp(bgfield(b))*Tt+.004*(1-Tt))
    def reg(s):
        q=.02*((s.w-ln(.08))**2).mean()*15+.01*(s.d**2).mean()
        if s.mov:q=q+.03*((s.d[1:]-s.d[:-1])**2).mean()
        return q+.05*((s.w[:,1:]-s.w[:,:-1])**2).mean()
    def clamp(s):
        with torch.no_grad():
            for j,a in enumerate(s.side):s.z[j].clamp_(*((60.,72.9) if a<0 else (73.1,86.)))
            s.w.clamp_(ln(.03),ln(.35))
def L1(im,F):e=(im-F["g"])*F["m"];return (torch.sqrt(e*e+1)-1).sum()/F["m"].sum(),float(((e**2).sum()/F["m"].sum())**.5)
def run(M,it=260):
    pf=[newframe() for _ in TR];op=torch.optim.Adam(M.par()+[dict(params=[o for o,_ in pf],lr=.08),dict(params=[b for _,b in pf],lr=.04)])
    for i in range(it):
        op.zero_grad();t=M.reg()
        for n,(o,b) in zip(TR,pf):t=t+L1(M.render(FR[n],o,b),FR[n])[0]+reg(o,b)
        t.backward();op.step();M.clamp()
    tr=np.mean([L1(M.render(FR[n],o,b),FR[n])[1] for n,(o,b) in zip(TR,pf)]);e=[];im=[]
    for n in TE:
        o,b=newframe();op=torch.optim.Adam([dict(params=[o],lr=.08),dict(params=[b],lr=.04)])
        for i in range(160):op.zero_grad();t=L1(M.render(FR[n],o,b),FR[n])[0]+reg(o,b);t.backward();op.step()
        x=M.render(FR[n],o,b);e.append(L1(x,FR[n])[1]);im.append(x.detach().cpu().numpy())
    return float(tr),e,im
if __name__=="__main__":
    out={};t0=time.time()
    for nm,m in MODELS.items():
        for side in((-1,-1),(1,-1)):
            torch.manual_seed(0);M=Mod(m,side);tr,e,im=run(M);k=m[0];out[f"{nm}|{side[0]}"]=dict(fit=tr,test=e,d=M.d.tolist(),z=M.z.tolist(),w=M.w.exp().tolist(),rho=torch.sigmoid(M.rho).tolist());np.save("detect/flex_%s_%d.npy"%(nm.replace(" ","_").replace(",",""),side[0]),np.array(im))
            print("%-40s K %s: fit %.2f unseen %.2f"%(nm,"near" if side[0]<0 else "far ",tr,np.mean(e)),np.round(e,2).tolist(),"| spread px frame 31/34/37 at the tip",[round(float(M.d[i,:,2].max()-M.d[i,:,2].min()),1) for i in range(3)],"| %.0f s"%(time.time()-t0),flush=True)
            json.dump(out,open("detect/flex.json","w"))
