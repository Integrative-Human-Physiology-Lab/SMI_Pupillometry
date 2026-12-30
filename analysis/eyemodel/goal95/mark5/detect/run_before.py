# scores for the possibilities before the blink with the full model's renderer: fit on frames 7, 9, 11, test on 8, 10. Height over the eye held near Valentin's hand-tuned values (T 1.8-4.2 mm, K 1.8-4.2 mm), free by about 1 mm.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
import sandbox as SB
from sandbox import *
P=json.load(open(sys.argv[1] if len(sys.argv)>1 else "detect/poss_before.json"));X0,Y0,W,H=490,520,250,216;view=R.View(sc.cam,X0+OFF,Y0,W,H,3);NP=44;u=torch.linspace(0,1,NP,device=dev);kn=torch.stack([(1-2*u).clamp(min=0),1-(2*u-1).abs(),(2*u-1).clamp(min=0)])
TT=np.array(json.load(open("geom.json"))["T"][1]);TR=["42615","42617","42619"];TE=["42616","42618"];ln=lambda x:float(np.log(x));T_=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32,device=dev);yy,xx=np.mgrid[Y0:Y0+H,X0:X0+W].astype(np.float32)
bgf=lambda b:torch.nn.functional.interpolate(b[None,None],size=(H,W),mode="bicubic",align_corners=True)[0,0]
def zat(p,h):          # camera distance of the point on this line of sight at height h over the eye (first crossing from the camera side)
    zs=np.linspace(55,84,1500);sx=SC.W-1-(p[0]+OFF);sy=SC.H-p[1];d=cam.fwd+(sx-SC.W/2)/cam.F*cam.rt+(sy-SC.H/2)/cam.F*cam.up;g=np.linalg.norm(cam.pos+zs[:,None]*d-TT,axis=1)-12;i=np.argmax(g<h);return zs[i] if (g<h).any() else zs[g.argmin()]
def dn(L,r):          # running minimum over distinct lines: keeping every map at once took tens of GB with 54 pairs
    d=np.full(xx.shape,1e9,np.float32);seen=set()
    for q in L:
        k=np.round(q,1).tobytes()
        if k in seen:continue
        seen.add(k)
        for p in rs(q,140).astype(np.float32):np.minimum(d,np.hypot(xx-p[0],yy-p[1]),out=d)
    return d<r
sb=lambda q:np.array(q)-[900,0]
F0={}
for f in TR+TE:
    al=[sb(q) for p in P for q in p["f"][f].values()];g=load("raw",f)[Y0:Y0+H,X0:X0+W];gl=cv2.dilate((cv2.GaussianBlur(g,(0,0),1)>120).astype(np.uint8),np.ones((9,9)))>0;m=dn(al,11)&~gl;q=sb(P[0]["f"][f]["?"]);k=sb(P[0]["f"][f]["K"])[-1]
    F0[f]=dict(g=T_(g),m=T_(m),mc=T_(m&(np.hypot(xx-k[0],yy-k[1])<32)),mb=T_(m&dn([q[np.hypot(*(q-k).T).argmin()+2:]],11)))
def rms(im,f,m):F=F0[f];return float((((im-F["g"])**2*F[m]).sum()/F[m].sum())**.5)
def one(p,it=260,te=160):
    nm=list(p["f"][TR[0]]);n=len(nm);G={}
    for f in TR+TE:
        L=np.stack([rs(sb(p["f"][f][k]),NP) for k in nm]);t=np.gradient(L,axis=1);t/=np.linalg.norm(t,axis=-1,keepdims=True)+1e-9;y0=L[...,1].min();v=np.clip((L[...,1]-y0)/(L[...,1].max()-y0),0,1);z=np.array([np.interp(np.arange(NP),np.arange(0,NP,6),[zat(L[i,j],1.8+2.4*v[i,j]) for j in range(0,NP,6)]) for i in range(n)]);G[f]=(T_(L),T_(np.stack([-t[...,1],t[...,0]],-1)),T_(z))
    dz=torch.zeros(n,2,device=dev,requires_grad=True);w=torch.full((n,3),ln(.09),device=dev,requires_grad=True);rho=torch.full((n,),1.5,device=dev,requires_grad=True);nf=lambda:(torch.zeros(n,3,device=dev,requires_grad=True),torch.full((8,9),-2.7,device=dev).requires_grad_())
    def ren_(f,o,b):L,N,z=G[f];q=L+(o@kn)[...,None]*N;Tt,_,_=ren.lash_layers(view,lift(q,z+dz[:,:1]*(1-u)+dz[:,1:]*u),torch.exp(w@kn)/2,torch.sigmoid(rho));return R.enc(torch.exp(bgf(b))*Tt+.004*(1-Tt))
    def ob(f,o,b):F=F0[f];e=(ren_(f,o,b)-F["g"])*F["m"];return (torch.sqrt(e*e+1)-1).sum()/F["m"].sum()+.02*(o**2).sum()/12+1.5*((b[1:]-b[:-1])**2).mean()+1.5*((b[:,1:]-b[:,:-1])**2).mean()
    pf=[nf() for _ in TR];op=torch.optim.Adam([dict(params=[dz],lr=.04),dict(params=[w,rho],lr=.02),dict(params=[o for o,_ in pf],lr=.08),dict(params=[b for _,b in pf],lr=.04)])
    for i in range(it):
        op.zero_grad();t=.3*(dz**2).mean()+.3*((w-ln(.08))**2).mean()+.05*((w[:,1:]-w[:,:-1])**2).mean()
        for f,(o,b) in zip(TR,pf):t=t+ob(f,o,b)
        t.backward();op.step()
        with torch.no_grad():w.clamp_(ln(.03),ln(.35))
    dz.requires_grad_(False);w.requires_grad_(False);rho.requires_grad_(False);e=[]
    for f in TE:
        o,b=nf();op=torch.optim.Adam([dict(params=[o],lr=.08),dict(params=[b],lr=.04)])
        for i in range(te):op.zero_grad();t=ob(f,o,b);t.backward();op.step()
        e.append([rms(ren_(f,o,b).detach(),f,m) for m in("m","mc","mb")])
    return np.array(e),dz.cpu().numpy()
if __name__=="__main__":
    out={}
    for p in P:e,d=one(p);out[p["n"]]=[round(float(x),2) for x in e.mean(0)];print(p["n"],"unseen all/meet/below",out[p["n"]],"per frame",e.round(2).tolist(),"depth change mm",np.abs(d).max().round(1),flush=True);json.dump(out,open(sys.argv[2] if len(sys.argv)>2 else "detect/before_scores_new.json","w"))
