# OMEGA, clip 5: every lash = ONE stiff 3D curve (root 1.36 mm above the corrected eyeball) carried by the lid; fitted to the lash detector in all frames and, optionally, to the shadows of lamp 1 in the open frames
import sys,json,pickle,time,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
import numpy as np,cv2,torch
torch.set_num_threads(4);DEV="cpu";CACHE="detect/omega_data.pkl";FA=list(range(42700,42731))
def data():
    if os.path.exists(CACHE):return pickle.load(open(CACHE,"rb"))
    with contextlib.redirect_stdout(io.StringIO()):import kt5_3d as M
    import kboth as B,boost2 as Bo
    B.init();Q=B.kt5.Q;f0=M.f0;P=lambda i:B.PT[f0][B.n[i]:B.n[i+1]]-[900,0]
    def rs(q,m=40):
        q=np.asarray(q,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];g=np.r_[True,np.diff(d)>.01];s=np.linspace(0,d[-1],m);return np.c_[np.interp(s,d[g],q[g,0]),np.interp(s,d[g],q[g,1])]
    def jn(*a):
        o=a[0]
        for b in a[1:]:o=np.vstack([o,b[b[:,1]>o[-1,1]+1]])
        return rs(o)
    T5=json.load(open("detect/trident5.json"))[str(f0)];X=json.load(open("detect/long5.json")).get(str(f0),{});four=json.load(open("detect/four_lashes.json"))
    L={"K left edge":jn(P(10),P(5),P(0),P(4),P(7)),"K far left":jn(P(2),P(12)),"K mid 1":jn(P(1),P(13)),"K mid 2":jn(P(11),P(6)),"K right":jn(P(9),P(8))}
    for n,k in(("trident left","18"),("trident middle","?"),("trident right","19")):L[n]=rs(np.vstack([T5[k]]+([X[k]] if k=="19" and k in X else []))-[900,0])
    for k in four:L["thin "+k]=rs(Q.back(np.array(four[k]),f0))
    o={"f0":f0,"L":L,"E":{},"D":{},"ok":{},"tr":{}}
    for f in FA:
        o["E"][f]=M.ev(f) if f in M.O or True else None
        if f in M.O:o["tr"][f]=[M.O[f0][0]-[900,0],M.O[f][0]-[900,0],M.O[f0][1]-[900,0],M.O[f][1]-[900,0]]
        r=Bo.make(f);b=r["b"];w=(~b).astype(np.float32);a=np.where(b,0,r["g"]).astype(np.float32);G=lambda s:cv2.GaussianBlur(a,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.05);o["D"][f]=np.clip(np.where(b,0,100*(G(16)-G(2.5))),-8,8).astype(np.float32)
        t=np.vstack([M.O[f][0][:1],M.O[f][1][:1]])-[900,0] if f in M.O else np.zeros((1,2));o["ok"][f]=~b&(np.arange(1080)[:,None]>t[:,1].mean()+60)&(np.arange(1080)[:,None]<780)
    pickle.dump(o,open(CACHE,"wb"));return o
def build(d):
    global G_,C,pos,fw,rt,up,W,H,F,LM,N,Q0,S_,names,FR
    G_=json.load(open("geom.json"));T=lambda v:torch.tensor(np.array(v,float),dtype=torch.float32);C=T([-2.27,-.49,0]);pos,fw,rt,up=(T(G_[k]) for k in("pos","fwd","rt","up"));W,H,F=G_["W"],G_["H"],G_["F"];LM=T(G_["L"]["near"])
    names=list(d["L"]);Q0=T(np.stack([d["L"][n] for n in names]));S_=torch.linspace(0,1,40);FR=[f for f in FA if f in d["tr"]]
def lift(P,h):
    sx=W-1-(P[...,0]+900-235);sy=H-P[...,1];v=fw+rt*((sx-W/2)/F)[...,None]+up*((sy-H/2)/F)[...,None];v=v/v.norm(dim=-1,keepdim=True);c=pos-C;q=(v*c).sum(-1);r=12+h;return pos+v*(-q-torch.sqrt((q*q-(c@c)+r*r).clamp(min=1e-3)))[...,None]
def proj(X):c=X-pos;z=c@fw;return torch.stack([W-1-(W/2+F*(c@rt)/z)+235-900,H-(H/2+F*(c@up)/z)],-1)
def rot(w):
    a=w.norm(dim=-1,keepdim=True).clamp(min=1e-8);k=w/a;z=torch.zeros_like(k[...,0]);K=torch.stack([z,-k[...,2],k[...,1],k[...,2],z,-k[...,0],-k[...,1],k[...,0],z],-1).reshape(*k.shape[:-1],3,3);a=a[...,None];return torch.eye(3)+torch.sin(a)*K+(1-torch.cos(a))*(K@K)
def shape(p):
    t=Q0[:,1:]-Q0[:,:-1];t=torch.cat([t,t[:,-1:]],1);t=t/t.norm(dim=-1,keepdim=True).clamp(min=1e-3);n=torch.stack([-t[...,1],t[...,0]],-1);off=sum(p["c"][:,j:j+1]*S_**j for j in range(4));s=S_[None];h=(1.36+(p["tip"][:,None]-1.36)*s+4*s*(1-s)*p["b"][:,None]).clamp(min=.05);return lift(Q0+off[...,None]*n,h)
def posed(X,w,tr):return torch.einsum("fij,lsj->flsi",rot(w),X-C)+C+tr[:,None,None]
def shadow(X):
    v=X-LM;v=v/v.norm(dim=-1,keepdim=True);c=LM-C;q=(v*c).sum(-1);D=q*q-(c@c)+144;hit=D>0;return proj(LM+v*(-q-torch.sqrt(D.clamp(min=1e-4)))[...,None]),hit
def samp(I,P):
    g=torch.stack([P[...,0]/(I.shape[-1]-1)*2-1,P[...,1]/(I.shape[-2]-1)*2-1],-1);return torch.nn.functional.grid_sample(I[:,None],g.reshape(I.shape[0],-1,1,2),align_corners=True).reshape(P.shape[:-1])
def blur(d,key,s,fr):return torch.tensor(np.stack([cv2.GaussianBlur(d[key][f].astype(np.float32),(0,0),s) if s else d[key][f].astype(np.float32) for f in fr]))
SF=list(range(42712,42722))
def fit(d,use,tip0,sig=1.5,fr=None,it=500,frozen=None,flip=False):
    fr=fr or FR;nL=len(names);i0=fr.index(d["f0"]) if d["f0"] in fr else None
    p=frozen or dict(tip=torch.full((nL,),float(tip0)),b=torch.zeros(nL),c=torch.zeros(nL,4));w=torch.zeros(len(fr),3);tr=torch.zeros(len(fr),3);V=[w,tr]+([] if frozen else [p["tip"],p["b"],p["c"]])
    for v in V:v.requires_grad_(True)
    opt=torch.optim.Adam([dict(params=[w],lr=.01),dict(params=[tr],lr=.04)]+([] if frozen else [dict(params=[p["tip"],p["b"]],lr=.05),dict(params=[p["c"]],lr=.15)]));iK=[i for i,n in enumerate(names) if n[0]=="K"];iT=[i for i,n in enumerate(names) if n[0]=="t"and"tri" in n]
    a0=[torch.tensor(np.stack([d["tr"][f][k] for f in fr]),dtype=torch.float32) for k in(0,1,2,3)];sh=[f for f in fr if f in SF];ish=[fr.index(f) for f in sh]
    for k in range(it):
        if k in(0,int(.35*it),int(.7*it)):
            s=[7,4,2][[0,int(.35*it),int(.7*it)].index(k)];E=blur(d,"E",s,fr);E=E/E.amax((1,2),keepdim=True)
            if use and sh:Dm=blur(d,"D",s,sh);OK=blur(d,"ok",0,sh)
        X=shape(p);Y=posed(X,w,tr);u=proj(Y);e=samp(E,u);loss=-e.mean()*4
        if k<.35*it:   # start from the tracked move of the two groups (only the motion of the lower, visible part)
            for idx,(a,b) in((iK,(a0[0],a0[1])),(iT,(a0[2],a0[3]))):
                m=(b-a)[:,a.shape[1]//3:].median(1).values;g=(u[:,idx][:,:,15:]-proj(X)[idx][:,15:]).mean((1,2));loss=loss+((g-m)**2).sum(-1).mean()/400
        loss=loss+.03*((tr/sig)**2).sum(-1).mean()+.02*((w[1:]-w[:-1])**2).sum(-1).mean()*50+.02*((tr[1:]-tr[:-1])**2).sum(-1).mean()
        if i0 is not None:loss=loss+10*(w[i0]**2).sum()+10*(tr[i0]**2).sum()
        if not frozen:loss=loss+.02*((p["c"]/4)**2).mean()*4+.02*(p["b"]**2).mean()+.05*(torch.relu(p["tip"]-10)**2+torch.relu(.5-p["tip"])**2).mean()
        if use and sh:
            q,hit=shadow(Y[ish]);o=samp(OK,q)*hit;v=samp(Dm,q*torch.tensor([-1.,1.])+torch.tensor([560.,0]) if flip else q);loss=loss-use*(v*o).sum((0,2)).div(o.sum((0,2))+60).mean()
        opt.zero_grad();loss.backward();opt.step()
    for v in V:v.requires_grad_(False)
    return p,w,tr,float(loss)
def ridge_err(d,u,fr):
    r=[]
    for j,f in enumerate(fr):
        E=cv2.GaussianBlur(d["E"][f],(0,0),1.5);U=u[j].numpy();t=np.gradient(U,axis=1);t/=np.maximum(np.linalg.norm(t,axis=-1,keepdims=True),1e-6);n=np.stack([-t[...,1],t[...,0]],-1);s=np.arange(-10,11);I=np.round(U[:,:,None]+s[None,None,:,None]*n[:,:,None]).astype(int);V=E[I[...,1].clip(0,1079),I[...,0].clip(0,786)];V=np.stack([cv2.GaussianBlur(v.astype(np.float32),(1,7),2) for v in V]);k=V.argmax(-1);vis=(V.max(-1)>.25)&(k>0)&(k<20);x=np.where(vis,np.abs(s[k]),np.nan);r.append(np.r_[np.nanmean(x),vis.mean()])
    return np.array(r)
def shscore(d,Y,fr,dx=0,lash=None):
    q,hit=shadow(Y);q=q+torch.tensor([float(dx),0.]);D=blur(d,"D",1.5,fr);OK=blur(d,"ok",0,fr);o=((samp(OK,q)>.99)&hit).float();v=samp(D,q)*o
    if lash is not None:v,o=v[:,lash],o[:,lash]
    return float(v.sum()/o.sum().clamp(min=1)),float(o.mean())
if __name__=="__main__":
    t0=time.time();d=data();build(d);print("data %.0f s, lashes %d, frames %d"%(time.time()-t0,len(names),len(FR)),flush=True);even=[f for f in FR if (f-42699)%2==0 or f==d["f0"]];odd=[f for f in FR if f not in even];blink=[f for f in FR if f<42711 or f>42723];DX=list(range(-60,61,10));out={}
    for tag,use,flip in(("lashes only",0,0),("lashes + shadows",.5,0),("CONTROL lashes + mirrored shadows",.5,1)):
        for tip0 in(3,6):
            p,w,tr,l=fit(d,use,tip0,fr=even,flip=bool(flip));X=shape(p);p2={k:v.clone() for k,v in p.items()};_,wo,to,_=fit(d,0,0,fr=odd,frozen=p2,it=350);_,wb,tb,_=fit(d,0,0,fr=blink,frozen=p2,it=350)
            a=ridge_err(d,proj(posed(X,w,tr)),even);b=ridge_err(d,proj(posed(X,wo,to)),odd);Yb=posed(X,wb,tb);Ye=posed(X,w,tr)[[even.index(f) for f in even if f in SF]];fe=[f for f in even if f in SF];so=[f for f in odd if f in SF];Yo=posed(X,wo,to)[[odd.index(f) for f in so]]
            print("\n%s | start tip %d | loss %.3f | lash miss px: fitted %.2f, unseen frames %.2f (seen part %.0f%%) | worst unseen %.1f"%(tag,tip0,l,np.nanmean(a[:,0]),np.nanmean(b[:,0]),100*b[:,1].mean(),np.nanmax(b[:,0])))
            print("  tips",dict(zip(names,p["tip"].numpy().round(1).tolist())));print("  shadow darkness open unseen frames %.2f (clear %.2f) | BLINK frames %.2f (clear %.2f)"%(*shscore(d,Yo,so),*shscore(d,Yb,blink)));print("  blink, moved sideways",{x:round(shscore(d,Yb,blink,x)[0],2) for x in DX});print("  open, moved sideways",{x:round(shscore(d,Yo,so,x)[0],2) for x in DX},"%.0f s"%(time.time()-t0),flush=True)
            out[tag+str(tip0)]=dict(p=p,w=w,tr=tr,fr=even,wo=wo,to=to,odd=odd,wb=wb,tb=tb,blink=blink,names=names)
    pickle.dump(out,open("detect/omega_out.pkl","wb"))
