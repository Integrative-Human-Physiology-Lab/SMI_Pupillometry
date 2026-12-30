# Valentin's hand fit as the start; new shadow score = darker on the line than 9 px to both sides of it (follows a streak, not a patch). Fit on even open frames, test on odd open and on blink frames; controls: moved aside, mirrored picture
import sys,json,glob,pickle,time;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,torch,omega2 as A
O=A.O;N8=["K left edge","K far left","K mid 1","K mid 2","K right","trident left","trident middle","trident right"]
def setup():
    A.init();global o,k,LU,h0
    s=next(s for s in range(200) if (lambda q:q["own"]=="both" and len(q["names"])==8)(A.option(s)));o=A.option(s);Q=o["Q"][:,:40];o["Q"]=Q;o["S"]=torch.linspace(0,1,40)[None].repeat(8,1);o["ext"]=np.zeros(8);o["root"]=1.36;o["sig"]=1.5
    k=json.load(open(sorted(glob.glob("detect/valentin_fit_*.json"))[-1]))["cast"]["knobs"];import kboth as B;B.init();P=B.PT[42717]-[900,0];h=[]
    for i,n in enumerate(o["names"]):
        t=np.linspace(0,1,40)
        if n[0]=="K":u=np.array([B.U[np.hypot(*(P-z).T).argmin()] for z in Q[i].numpy()]);e=k["K"];h.append(np.maximum(.05,e["h0"]+(e["h1"]-e["h0"])*u[:,1]+4*u[:,1]*(1-u[:,1])*e["hm"]+(u[:,0]-.5)*e["ht"]))
        else:e=k["L"+{"trident left":"18","trident middle":"?","trident right":"19"}[n]];h.append(np.maximum(.05,e["h0"]+(e["h1"]-e["h0"])*t+4*t*(1-t)*e["hm"]))
    h0=torch.tensor(np.stack(h),dtype=torch.float32);LU=torch.tensor([k["K"]["up"] if n[0]=="K" else k["L18"]["up"] for n in o["names"]],dtype=torch.float32)
def shape(p):   # his heights + a smooth change (root change, tip change, bend change) + small sideways change
    Q=o["Q"];s=o["S"];t=torch.cat([Q[:,1:]-Q[:,:-1],Q[:,-1:]-Q[:,-2:-1]],1);t=t/t.norm(dim=-1,keepdim=True).clamp(min=1e-2);n=torch.stack([-t[...,1],t[...,0]],-1);off=sum(p["c"][:,j:j+1]*s**j for j in range(4));return O.lift(Q+off[...,None]*n,(h0+p["r"][:,None]*(1-s)+p["tip"][:,None]*s+4*s*(1-s)*p["b"][:,None]).clamp(min=.05))
def shadow(Y,up):
    L=O.LM+torch.stack([torch.zeros(8),up,torch.zeros(8)],-1)[None,:,None];v=Y-L;v=v/v.norm(dim=-1,keepdim=True);c=L-O.C;q=(v*c).sum(-1);D=q*q-(c*c).sum(-1)+144;return O.proj(L+v*(-q-torch.sqrt(D.clamp(min=1e-4)))[...,None]),D>0
def line(Y,ix,up,s,flip=False,dx=0,w=9.):
    q,h=shadow(Y,up);q=q*torch.tensor([-1.,1.])+torch.tensor([560.,0]) if flip else q;q=q+torch.tensor([float(dx),0.]);t=q[:,:,2:]-q[:,:,:-2];t=t/t.norm(dim=-1,keepdim=True).clamp(min=1e-2);n=torch.stack([-t[...,1],t[...,0]],-1);m=q[:,:,1:-1];D,K=A.DM[s][ix],A.OKM[ix];a,b,c=O.samp(D,m),O.samp(D,m+w*n),O.samp(D,m-w*n);ok=O.samp(K,m)*O.samp(K,m+w*n)*O.samp(K,m-w*n)*h[:,:,1:-1];return a-(b+c)/2,(ok>.98).float()
def sc(Y,fr,up,flip=False,dx=0,per=False):
    v,k=line(Y,[O.FR.index(f) for f in fr],up,1.5,flip,dx);return ((v*k).sum((0,2))/k.sum((0,2)).clamp(min=1)).numpy().round(2).tolist() if per else (float((v*k).sum()/k.sum().clamp(min=1)),float(k.mean()))
def pose(X,fr,it=260):
    a=O.torch;w=torch.zeros(len(fr),3,requires_grad=True);tr=torch.zeros(len(fr),3,requires_grad=True);op=torch.optim.Adam([dict(params=[w],lr=.01),dict(params=[tr],lr=.04)]);ix=[O.FR.index(f) for f in fr];d=A.d;m=[torch.tensor(np.stack([np.median((d["tr"][f][b]-d["tr"][f][q])[len(d["tr"][f][q])//3:],0) for f in fr]),dtype=torch.float32) for q,b in((0,1),(2,3))];u0=O.proj(X)
    for i in range(it):
        s=7 if i<.35*it else 4 if i<.7*it else 2;Y=O.posed(X,w,tr);u=O.proj(Y);l=-4*O.samp(A.EM[s][ix],u).mean()+.013*(tr**2).sum(-1).mean()+((w[1:]-w[:-1])**2).sum(-1).mean()+.02*((tr[1:]-tr[:-1])**2).sum(-1).mean()
        if i<.35*it:
            for z,mm in((slice(0,5),m[0]),(slice(5,8),m[1])):l=l+(((u[:,z][:,:,15:]-u0[z][:,15:]).mean((1,2))-mm)**2).sum(-1).mean()/400
        op.zero_grad();l.backward();op.step()
    return w.detach(),tr.detach()
def refine(flip,seed,use=.6,it=420,free=1.):
    r=torch.Generator().manual_seed(seed);p=dict(r=torch.zeros(8),tip=torch.randn(8,generator=r)*free*(seed>0),b=torch.randn(8,generator=r)*.3*free*(seed>0),c=torch.zeros(8,4),up=torch.tensor([float(LU.mean())]));fr=A.EV;ix=[O.FR.index(f) for f in fr];i0=fr.index(A.d["f0"]);X=shape(p);w,tr=pose(X,fr);sh=[j for j,f in enumerate(fr) if f in O.SF];j=[ix[z] for z in sh];V=[w,tr]+list(p.values());[v.requires_grad_(True) for v in V];op=torch.optim.Adam([dict(params=[w],lr=.004),dict(params=[tr],lr=.02),dict(params=[p["r"],p["tip"],p["b"],p["up"]],lr=.03),dict(params=[p["c"]],lr=.08)])
    for i in range(it):
        s=4 if i<it//2 else 2;X=shape(p);Y=O.posed(X,w,tr);E=O.samp(A.EM[s][ix],O.proj(Y)).mean();v,k_=line(Y[sh],j,p["up"].expand(8),s,flip);S=((v*k_).sum((0,2))/(k_.sum((0,2))+40)).mean();l=-4*E-use*S+.013*(tr**2).sum(-1).mean()+((w[1:]-w[:-1])**2).sum(-1).mean()+.02*((tr[1:]-tr[:-1])**2).sum(-1).mean()+10*(w[i0]**2).sum()+10*(tr[i0]**2).sum()+.02*(p["tip"]**2+p["b"]**2+(p["r"]/.3)**2).mean()+.08*((p["c"]/4)**2).mean()+.01*((p["up"])/2).pow(2).sum()
        op.zero_grad();l.backward();op.step()
    [v.requires_grad_(False) for v in V];return p,w,tr,float(l),float(E),float(S)
def report(p,up,flip=False):
    X=shape(p);wb,tb=pose(X,A.BL);wo,to=pose(X,A.OD);Yb=O.posed(X,wb,tb);Yo=O.posed(X,wo,to);so=[A.OD.index(f) for f in A.OD if f in O.SF];fo=[A.OD[z] for z in so];r=O.ridge_err(A.d,O.proj(Yo),A.OD);return dict(open=[sc(Yo[so],fo,up,flip,x)[0] for x in A.DX],blink=[sc(Yb,A.BL,up,flip,x)[0] for x in A.DX],per=sc(Yb,A.BL,up,flip,0,True),pero=sc(Yo[so],fo,up,flip,0,True),miss=float(np.nanmean(r[:,0])),Yb=Yb,Yo=Yo)
def job(a):
    kind,flip,seed=a;z=dict(r=torch.zeros(8),tip=torch.zeros(8),b=torch.zeros(8),c=torch.zeros(8,4))
    if kind=="hand":p,up,l,E,S=z,LU,0,0,0
    else:p,w,tr,l,E,S=refine(flip,seed);up=p["up"].expand(8)
    r=report(p,up,flip);r.update(kind=kind,flip=flip,seed=seed,loss=l,E=E,S=S,p={q:v.clone() for q,v in p.items()},up=up.clone(),h=(shape(p)-O.C).norm(dim=-1).numpy()-12);return r
if __name__=="__main__":
    from multiprocessing import Pool
    t=time.time();J=[("hand",False,0),("hand",True,0)]+[("fit",False,s) for s in range(16)]+[("fit",True,s) for s in range(16)]
    with Pool(4,setup) as P:R=P.map(job,J,chunksize=1)
    setup();pickle.dump(dict(R=R,names=o["names"]),open("detect/omega4.pkl","wb"));f=lambda v:dict(zip(A.DX[1:-1:1],np.round(v[1:-1],2).tolist()))
    for r in R[:2]:print("\nVALENTIN'S HAND FIT",("on the mirrored picture" if r["flip"] else ""),"| lash miss %.2f px"%r["miss"],"\n  open ",f(r["open"]),"\n  BLINK",f(r["blink"]),"\n  per lash blink",dict(zip(o["names"],r["per"])),"open",r["pero"])
    for fl in(False,True):
        B=sorted([r for r in R if r["kind"]=="fit" and r["flip"]==fl],key=lambda r:r["loss"]);b=B[:5];print("\nREFINED",("MIRRORED control" if fl else "real"),"| best 5 of 16 by fit: open %.2f blink %.2f | all: blink %.2f | miss %.2f px | lamp up"%(np.mean([r["open"][6] for r in b]),np.mean([r["blink"][6] for r in b]),np.mean([r["blink"][6] for r in B]),np.mean([r["miss"] for r in b])),[round(float(r["up"][0]),1) for r in b],"\n  open ",f(np.mean([r["open"] for r in b],0)),"\n  BLINK",f(np.mean([r["blink"] for r in b],0)),"\n  corr fit-blink %.2f"%np.corrcoef([-r["loss"] for r in B],[r["blink"][6] for r in B])[0,1]);T=np.array([r["h"][:,-1] for r in b]);print("  tips",{n:"%.1f+-%.1f (hand %.1f)"%(a,s,R[0]["h"][i,-1]) for i,(n,a,s) in enumerate(zip(o["names"],T.mean(0),T.std(0)))});print("  per lash blink",dict(zip(o["names"],np.mean([r["per"] for r in b],0).round(2).tolist())))
    print("%.0f s"%(time.time()-t))
