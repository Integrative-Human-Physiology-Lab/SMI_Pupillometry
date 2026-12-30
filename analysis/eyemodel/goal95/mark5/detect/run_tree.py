# K as hairs that start apart and join (wisp tree), joining point fixed or sliding in time; and which hair runs on behind K. Same frames as run_flex. All lines are y(x) in crop px.
import sys,time;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
import sandbox as SB
from sandbox import *
X0,Y0,W,H=600,600,176,236;SB.X0,SB.Y0,SB.W,SB.H=X0,Y0,W,H;view=R.View(sc.cam,X0+OFF,Y0,W,H,3);NP=44;u=torch.linspace(0,1,NP,device=dev);kn=torch.stack([(1-2*u).clamp(min=0),1-(2*u-1).abs(),(2*u-1).clamp(min=0)])
bgf=lambda b:torch.nn.functional.interpolate(b[None,None],size=(H,W),mode="bicubic",align_corners=True)[0,0]
Q40={x["line"]:np.array(x["pts"])-[900,0] for x in json.load(open("lines.json"))["lines"] if x["frame"]==42648 and x.get("only")}
from lineup import motion
TR=[31,34,37];TE=[32,33,35,36,38,39];ln=lambda x:float(np.log(x));T_=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32,device=dev)
def carry(n):
    a,b=A["42648"],A[str(42608+n)];M,_=motion(*[np.vstack([rs(d[k]) for k in("18","?","19")])-[900,0] for d in(a,b)]);return {k:q@M[:,:2].T+M[:,2] for k,q in Q40.items()}
def join(h,e):       # hair h carried on smoothly into piece e
    a,b=h[-1],e[0];d=np.hypot(*(b-a));ta=h[-1]-h[-6];ta=ta/np.hypot(*ta)*d;tb=e[5]-e[0];tb=tb/np.hypot(*tb)*d;s=np.linspace(0,1,14)[1:-1,None];br=(2*s**3-3*s**2+1)*a+(s**3-2*s**2+s)*ta+(3*s**2-2*s**3)*b+(s**3-s**2)*tb;return np.vstack([h,br,e])
def cut(q):q=rs(q,300);return rs(q[q[:,0]>X0-12],NP)
yy,xx=np.mgrid[Y0:Y0+H,X0:X0+W].astype(np.float32)
def frame(n):
    c=carry(n);k=np.array(K[str(n)])-[900,0];o={q:rs(np.array(v)-[900,0],60) for q,v in A[str(42608+n)].items()};e=o["end"];F=dict(n=n)
    def on(h,px):t=h[-1]-h[-8];return np.vstack([h,h[-1]+t/np.hypot(*t)*np.linspace(3,px,8)[:,None]])
    B={"K":cut(k),"67":cut(on(c[67],20)),"19":cut(on(o["19"],16)),"end":cut(e),"18":cut(on(o["18"],22)),"?":cut(o["?"]),"18e":cut(join(on(o["18"],12),e)),"?e":cut(join(o["?"],e)),"67e":cut(join(c[67],e))}
    for q,p in B.items():t=np.gradient(p,axis=0);t/=np.hypot(*t.T)[:,None];F[q]=(T_(p),T_(np.c_[-t[:,1],t[:,0]]))
    # gap of hair 67 above K's edge, per px column, for the joining model
    xs=np.arange(X0-12,k[-1,0]);ke=np.interp(xs,k[:,0],k[:,1]);h=on(c[67],200);F["xs"]=T_(xs);F["ke"]=T_(ke);F["gap"]=T_(ke-np.interp(xs,h[:,0],h[:,1]))
    g=load("raw",str(42608+n))[Y0:Y0+H,X0:X0+W];near=lambda P,r:np.min([np.hypot(xx-p[0],yy-p[1]) for q in P for p in rs(q,150)],0)<r
    glint=cv2.dilate((cv2.GaussianBlur(g,(0,0),1)>95).astype(np.uint8),np.ones((9,9)))>0;m=near(B.values(),12)&~glint;F["m"]=T_(m);F["mk"]=T_(near([B["K"]],11)&~glint);F["mc"]=T_(near([join(o["?"][-6:],e[:8]),join(on(o["18"],12)[-6:],e[:8])],10)&~glint);F["g"]=T_(g);return F
FR={n:frame(n) for n in TR+TE};L1=lambda im,F,m:float((((im-F["g"])**2*F[m]).sum()/F[m].sum())**.5)
def interp(a,n):j=int(np.clip(np.searchsorted(TR,n,"right")-1,0,len(TR)-2));t=float(np.clip((n-TR[j])/(TR[j+1]-TR[j]),0,1));return a[j]*(1-t)+a[j+1]*t
class Tree:
    def __init__(s,k67,owner,side=-1):
        s.k67=k67;s.names=["K"]+([] if k67=="no" else ["67"])+["18e" if owner=="18" else "18","?e" if owner=="?" else "?","19"]+(["end"] if owner in("none","free") else []);s.names=[x for x in s.names if not(x=="end" and owner=="none")]
        if owner=="67":s.names[1]="67e"
        g=lambda x:torch.tensor(x,device=dev,dtype=torch.float32).requires_grad_();n=len(s.names);s.near=[side if x in("K","67") else -1 for x in s.names];s.z=g([[73+q*4]*2 for q in s.near]);s.w=g([[ln(.09)]*3]*n);s.rho=g([1.5]*n);s.tau=g([0.]*len(TR));s.lag=g([1.5]*len(TR))
    def par(s):return [dict(params=[s.z],lr=.06),dict(params=[s.w,s.rho],lr=.02),dict(params=[s.tau],lr=.4),dict(params=[s.lag],lr=.05)]
    def lines(s,F):
        P=[];N=[]
        for x in s.names:
            if x=="67" and s.k67 in("joins","slides","ends"):
                ta=s.tau if s.k67=="slides" else s.tau.mean().expand(len(TR));tau=interp(ta,F["n"]);la=interp(s.lag if s.k67=="slides" else s.lag.mean().expand(len(TR)),F["n"])
                X=F["xs"];end=F["xs"][-1]
                if s.k67=="ends":end=torch.minimum(end,X[(F["gap"]<4).nonzero()[0,0] if (F["gap"]<4).any() else -1]+tau+10)
                x_=X[0]+(end-X[0])*u;f=lambda a,q:a[(i:=((q-X[0]).clamp(0,len(X)-1.01)).floor().long())]*(1-((q-X[0]).clamp(0,len(X)-1.01)-i))+a[i+1]*((q-X[0]).clamp(0,len(X)-1.01)-i)
                y=f(F["ke"],x_)-3*torch.nn.functional.softplus(f(F["gap"],x_-tau)/3)-la;p=torch.stack([x_,y],-1);t=torch.cat([p[1:2]-p[:1],p[2:]-p[:-2],p[-1:]-p[-2:-1]]).detach();t=t/t.norm(dim=-1,keepdim=True);P.append(p);N.append(torch.stack([-t[:,1],t[:,0]],-1))
            else:P.append(F[x][0]);N.append(F[x][1])
        return torch.stack(P),torch.stack(N)
    def render(s,F,o,b):
        P,N=s.lines(F);p=P+(o@kn)[...,None]*N;z=s.z[:,:1]*(1-u)+s.z[:,1:]*u;Tt,_,_=ren.lash_layers(view,lift(p,z),torch.exp(s.w@kn)/2,torch.sigmoid(s.rho));return R.enc(torch.exp(bgf(b))*Tt+.004*(1-Tt))
    def reg(s):return .3*((s.w-ln(.08))**2).mean()+.05*((s.w[:,1:]-s.w[:,:-1])**2).mean()+.0005*(s.tau**2).mean()+.002*((s.tau[1:]-s.tau[:-1])**2).mean()+.02*(s.lag**2).mean()
    def clamp(s):
        with torch.no_grad():
            for j,a in enumerate(s.near):s.z[j].clamp_(*((60.,72.9) if a<0 else (73.1,86.)))
            s.w.clamp_(ln(.03),ln(.35))
def new(n):return torch.zeros(n,3,device=dev,requires_grad=True),torch.full((8,6),-2.9,device=dev).requires_grad_()
def obj(im,F):e=(im-F["g"])*F["m"];return (torch.sqrt(e*e+1)-1).sum()/F["m"].sum()
def run(M,it=300,te=200):
    n=len(M.names);pf=[new(n) for _ in TR];op=torch.optim.Adam(M.par()+[dict(params=[o for o,_ in pf],lr=.08),dict(params=[b for _,b in pf],lr=.04)])
    for i in range(it):
        op.zero_grad();t=M.reg()
        for f,(o,b) in zip(TR,pf):t=t+obj(M.render(FR[f],o,b),FR[f])+.02*(o**2).sum()/12+reg(o*0,b)
        t.backward();op.step();M.clamp()
    r=[];im=[]
    for f in TE:
        o,b=new(n);op=torch.optim.Adam([dict(params=[o],lr=.08),dict(params=[b],lr=.04)])
        for i in range(te):op.zero_grad();t=obj(M.render(FR[f],o,b),FR[f])+.02*(o**2).sum()/12+reg(o*0,b);t.backward();op.step()
        x=M.render(FR[f],o,b).detach();r.append([L1(x,FR[f],m) for m in("m","mk","mc")]);im.append(x.cpu().numpy())
    return np.array(r),im,float(np.mean([L1(M.render(FR[f],o,b),FR[f],"m") for f,(o,b) in zip(TR,pf)]))
if __name__=="__main__":
    quick="quick" in sys.argv;out={};t0=time.time();V=[("no","none"),("no","free"),("no","?"),("no","18"),("ends","?"),("joins","?"),("slides","?"),("straight on","?"),("joins","18"),("slides","18"),("joins","free"),("no","free2")]
    for k67,ow in V[:-1]+[("straight on","67")] if not quick else [("slides","?")]:
        M=Tree(k67,ow);r,im,tr=run(M,*((30,20) if quick else (300,200)));nm="hair 67 %s | piece below K: %s"%(k67,ow);print("%-48s fit %.2f unseen: all %.2f, K band %.2f, crossing %.2f"%(nm,tr,*r.mean(0)),"| crossing per frame",r[:,2].round(2).tolist(),"| slide",M.tau.detach().cpu().numpy().round(1).tolist(),"| %.0f s"%(time.time()-t0),flush=True)
        out[nm]=dict(fit=tr,test=r.tolist(),z=M.z.tolist(),w=M.w.exp().tolist(),rho=torch.sigmoid(M.rho).tolist(),names=M.names,tau=M.tau.tolist())
        if not quick:np.save("detect/tree_%s_%s.npy"%(k67.replace(" ",""),ow.replace("?","q")),np.array(im));json.dump(out,open("detect/tree.json","w"))
        else:cv2.imwrite("nets/chk.png",cv2.resize(np.hstack([np.clip((a-35)*2.6,0,255) for a in(FR[32]["g"].cpu().numpy(),im[0],(FR[32]["g"]*FR[32]["m"]).cpu().numpy())]).astype(np.uint8),None,fx=3,fy=3))
