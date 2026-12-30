# OMEGA with many options (Valentin): random tip heights, root height 1.36 +- .2, who owns K's tail, thin lashes in or out, lash length 0-50 % longer than traced (believed if a few frames show it; blurred tips elsewhere count less). Ranked by the fit only; judged on the shadows of the blink frames, which no fit has seen
import sys,pickle,time,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,torch,cv2
import omega as O
from multiprocessing import Pool
NE=12
def init():
    global d;torch.set_num_threads(1);O.torch.set_num_threads(1);d=O.data();O.build(d);torch.set_num_threads(1)
    f=lambda k,s,fr:O.blur(d,k,s,fr);global EV,OD,BL,EM,DM,OKM
    EV=[f for f in O.FR if (f-42699)%2==0 or f==d["f0"]];OD=[f for f in O.FR if f not in EV];BL=[f for f in O.FR if f<42711 or f>42723];EM={s:(lambda E:E/E.amax((1,2),keepdim=True))(f("E",s,O.FR)) for s in(7,4,2)};DM={s:f("D",s,O.FR) for s in(7,4,2,1.5)};OKM=f("ok",0,O.FR)
def option(seed):
    r=np.random.default_rng(seed);n=d["L"];L={k:v.copy() for k,v in n.items()};tail=n["K left edge"][28:]
    own=["left","right","both"][r.integers(3)]
    def rs(q,m=40):
        q=np.asarray(q);t=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];g=np.r_[True,np.diff(t)>.01];s=np.linspace(0,t[-1],m);return np.c_[np.interp(s,t[g],q[g,0]),np.interp(s,t[g],q[g,1])]
    if own!="left":e=L["K right"][-1];L["K right"]=rs(np.vstack([L["K right"],tail[tail[:,1]>e[1]+1]]))
    if own=="right":L["K left edge"]=rs(L["K left edge"][:28])
    if r.random()<.35:[L.pop(k) for k in list(L) if k[:4]=="thin"]
    nm=list(L);Q=np.stack([L[k] for k in nm]);ext=r.choice([0,.15,.3,.5],len(nm));o=[]
    for q,e in zip(Q,ext):   # carry on with the bend of the last half
        t=np.linspace(0,1,40);c=[np.polyfit(t[18:],q[18:,k],2) for k in(0,1)];s=np.linspace(1,1+e,NE+1)[1:];x=np.c_[np.polyval(c[0],s),np.polyval(c[1],s)];o.append(np.vstack([q,x+q[-1]-[np.polyval(c[0],1),np.polyval(c[1],1)]]))
    return dict(seed=seed,own=own,names=nm,Q=torch.tensor(np.stack(o),dtype=torch.float32),ext=ext,S=torch.tensor(np.stack([np.r_[np.linspace(0,1,40),np.linspace(1,1+e,NE+1)[1:]] for e in ext]),dtype=torch.float32)/torch.tensor(1+ext,dtype=torch.float32)[:,None],root=float(1.36+r.normal(0,.2)),tip=torch.tensor(r.uniform(1.5,8.5,len(nm)),dtype=torch.float32),sig=float(r.choice([1.,2.])))
def shape(o,p):
    Q=o["Q"];t=torch.cat([Q[:,1:]-Q[:,:-1],Q[:,-1:]-Q[:,-2:-1]],1);t=t/t.norm(dim=-1,keepdim=True).clamp(min=1e-2);n=torch.stack([-t[...,1],t[...,0]],-1);s=o["S"];off=sum(p["c"][:,j:j+1]*s**j for j in range(4));h=(o["root"]+(p["tip"][:,None]-o["root"])*s+4*s*(1-s)*p["b"][:,None]).clamp(min=.05);return O.lift(Q+off[...,None]*n,h)
def focus(Y):   # how much contrast a .1 mm lash keeps at its distance: focus 73 mm, aperture 3.2 mm
    z=(Y-O.pos)@O.fw;c=3.2*(z-73).abs()/73*65;return 1/torch.sqrt(1+(c/7)**2)
def fit(o,use,fr,it,flip=False,frozen=None):
    ix=[O.FR.index(f) for f in fr];n=len(o["names"]);p=frozen or dict(tip=o["tip"].clone(),b=torch.zeros(n),c=torch.zeros(n,4));w=torch.zeros(len(fr),3);tr=torch.zeros(len(fr),3);i0=fr.index(d["f0"]) if d["f0"] in fr else None;V=[w,tr]+([] if frozen else [p["tip"],p["b"],p["c"]]);[v.requires_grad_(True) for v in V]
    opt=torch.optim.Adam([dict(params=[w],lr=.01),dict(params=[tr],lr=.04)]+([] if frozen else [dict(params=[p["tip"],p["b"]],lr=.05),dict(params=[p["c"]],lr=.15)]));iK=[i for i,k in enumerate(o["names"]) if k[0]=="K"];iT=[i for i,k in enumerate(o["names"]) if k[:3]=="tri"];m=[]
    for a,b in((0,1),(2,3)):m.append(torch.tensor(np.stack([np.median((d["tr"][f][b]-d["tr"][f][a])[len(d["tr"][f][a])//3:],0) for f in fr]),dtype=torch.float32))
    sh=[j for j,f in enumerate(fr) if f in O.SF]
    for k in range(it):
        s=7 if k<.35*it else 4 if k<.7*it else 2;X=shape(o,p);Y=O.posed(X,w,tr);u=O.proj(Y);e=O.samp(EM[s][ix],u);v=focus(Y);main=(e*v)[:,:,:40].sum(-1)/v[:,:,:40].sum(-1);x=e[:,:,40:].mean(-1);top=x.topk(min(4,len(fr)),0).values.mean(0);keep=torch.tensor(o["ext"]>0)
        E_=main.mean();loss=-4*E_-1.2*((top-.33)*keep*torch.tensor(o["ext"],dtype=torch.float32)).sum()/n*4
        if k<.35*it:
            u0=O.proj(X)
            for idx,mm in((iK,m[0]),(iT,m[1])):loss=loss+(((u[:,idx][:,:,15:40]-u0[idx][:,15:40]).mean((1,2))-mm)**2).sum(-1).mean()/400
        reg=.03*((tr/o["sig"])**2).sum(-1).mean()+((w[1:]-w[:-1])**2).sum(-1).mean()+.02*((tr[1:]-tr[:-1])**2).sum(-1).mean()
        if i0 is not None:reg=reg+10*(w[i0]**2).sum()+10*(tr[i0]**2).sum()
        if not frozen:reg=reg+.08*((p["c"]/4)**2).mean()+.02*(p["b"]**2).mean()+.05*(torch.relu(p["tip"]-10)**2+torch.relu(.5-p["tip"])**2).mean()
        S_=torch.zeros(())
        if use and sh:
            q,hit=O.shadow(Y[sh]);q=q*torch.tensor([-1.,1.])+torch.tensor([560.,0]) if flip else q;j=[ix[a] for a in sh];ok=O.samp(OKM[j],q)*hit;S_=((O.samp(DM[s][j],q)*ok).sum((0,2))/(ok.sum((0,2))+60)).mean()
        loss=loss+reg-use*S_;opt.zero_grad();loss.backward();opt.step()
    [v.requires_grad_(False) for v in V];return p,w,tr,float(loss),float(E_),float(S_)
def dark(Y,fr,dx=0,flip=False,per=False):
    ix=[O.FR.index(f) for f in fr];q,hit=O.shadow(Y);q=q*torch.tensor([-1.,1.])+torch.tensor([560.,0]) if flip else q;q=q+torch.tensor([float(dx),0]);o=((O.samp(OKM[ix],q)>.99)&hit).float();v=O.samp(DM[1.5][ix],q)*o
    if per:return (v.sum((0,2))/o.sum((0,2)).clamp(min=1)).tolist(),o.mean((0,2)).tolist()
    return float(v.sum()/o.sum().clamp(min=1)),float(o.mean())
DX=list(range(-60,61,10))
def job(a):
    seed,use,flip=a;o=option(seed);p,w,tr,l,e,s=fit(o,use,EV,420,flip);p={k:v.clone() for k,v in p.items()};X=shape(o,p);_,wb,tb,*_=fit(o,0,BL,260,frozen=p);_,wo,to,*_=fit(o,0,OD,260,frozen=p);Yb=O.posed(X,wb,tb);Yo=O.posed(X,wo,to);r=O.ridge_err(d,O.proj(Yo),OD)
    return dict(seed=seed,use=use,flip=flip,own=o["own"],names=o["names"],ext=o["ext"].tolist(),root=o["root"],sig=o["sig"],tip=p["tip"].numpy().round(2).tolist(),b=p["b"].numpy().round(2).tolist(),loss=l,E=e,S=s,miss=float(np.nanmean(r[:,0])),seen=float(r[:,1].mean()),blink=[dark(Yb,BL,x,flip)[0] for x in DX],clear=dark(Yb,BL)[1],per=dark(Yb,BL,0,flip,True),p=p,w=w,tr=tr,wb=wb,tb=tb,wo=wo,to=to)
if __name__=="__main__":
    t=time.time();J=[(s,.5,False) for s in range(60)]+[(s,.5,True) for s in range(30)]+[(s,0,False) for s in range(24)]
    R=[]
    with Pool(4,init) as P:
        for r in P.imap_unordered(job,J):R.append(r);len(R)%20==0 and print(len(R),"%.0f s"%(time.time()-t),flush=True)
    pickle.dump(R,open("detect/omega2.pkl","wb"));i0=DX.index(0)
    for nm,u,fl in(("lashes + shadows",.5,False),("mirrored control",.5,True),("lashes only",0,False)):
        A=sorted([r for r in R if r["use"]==u and r["flip"]==fl],key=lambda r:r["loss"]);B=np.array([r["blink"] for r in A]);k=max(5,len(A)//6);side=np.delete(B,[i0-1,i0,i0+1],1)
        print("\n%s: %d options | blink-frame shadow darkness: best %d by fit %.2f, all %.2f, moved aside (>=20 px) best %.2f all %.2f"%(nm,len(A),k,B[:k,i0].mean(),B[:,i0].mean(),side[:k].mean(),side.mean()),"| fit vs blink score corr %.2f"%np.corrcoef([-r["loss"] for r in A],B[:,i0])[0,1],"| lash miss unseen %.2f px"%np.mean([r["miss"] for r in A[:k]]));print("  best %d by sideways move"%k,dict(zip(DX,B[:k].mean(0).round(2).tolist())))
        for r in A[:6]:print("   seed",r["seed"],"loss %.2f lashes %.2f shadow %.2f blink %.2f miss %.2f"%(r["loss"],r["E"],r["S"],r["blink"][i0],r["miss"]),"tail:",r["own"],{n:(t_,int(100*e)) for n,t_,e in zip(r["names"],r["tip"],r["ext"])})
        for n in A[0]["names"] if len(A[0]["names"])==12 else [n for r in A for n in r["names"] if len(r["names"])==12][:12]:print("   %-15s tip"%n,"best: %.1f +- %.1f"%(lambda v:(np.mean(v),np.std(v)))([r["tip"][r["names"].index(n)] for r in A[:k] if n in r["names"]] or [np.nan]),"all: +- %.1f"%np.std([r["tip"][r["names"].index(n)] for r in A if n in r["names"]]))
    print("%.0f s"%(time.time()-t))
