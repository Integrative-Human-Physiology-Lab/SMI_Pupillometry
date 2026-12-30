# whole shadow pattern from all lashes together (both lamps, blurred, one strength >=0 per lash, one tip height per lash), with a shared rule for how lashes change as the lid lowers:
# tilt = the lash turns about its root by a deg per 100 px (height gained = reach*sin, physical), gain = tip gains a mm per 100 px. Everything incl. a chosen on 7 lid heights, scored on the 8th. Same for misplaced groups
import sys,time;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
if __name__!="__main__":raise SystemExit
from gpu_means import *
from scipy.optimize import nnls
KS=[k for k in L.P if k!="50040:4"];use=list(range(8));lidy=np.array([l[500] for l in L.lid]);z=(lidy-lidy[:8].mean())/100;HT=T(np.arange(1.6,7.01,.15));PF=1.36+(HT-1.36)[:,None]*u[None];nh=len(HT);P0={k:list(L.P[k]) for k in KS}
ker=lambda s:(lambda x:(torch.exp(-x**2/2/s**2)/torch.exp(-x**2/2/s**2).sum()))(torch.arange(-int(3*s)-1,int(3*s)+2,device=dv).float())
def blur(I,s):k=ker(s);p=len(k)//2;return torch.nn.functional.conv2d(torch.nn.functional.conv2d(I,k[None,None,None],padding=(0,p)),k[None,None,:,None],padding=(p,0))
Y=[];MK=[]
for i in use:
    m=T(L.OK[i][::2,::2])>0;d=blur(T(np.nan_to_num(L.D[i]).astype(np.float32))[None,None],1.)[0,0,::2,::2][m];d=d-d.mean();MK.append(m);Y.append(d/d.norm())
def render(s):   # s (B,24,2) full px -> (B,270,197) dark line, blurred, same band as D
    f=torch.nn.functional.interpolate(s.permute(0,2,1),size=120,mode="linear",align_corners=True).permute(0,2,1)/4;B=len(s);x,y=f[...,0],f[...,1];g=(x>=0)&(x<196)&(y>=0)&(y<269);x=x.clamp(0,195.9);y=y.clamp(0,268.9);x0,y0=x.floor(),y.floor();I=torch.zeros(B*270*197,device=dv);b=torch.arange(B,device=dv)[:,None]*270*197;st=(s[:,1:]-s[:,:-1]).norm(dim=-1).sum(1,keepdim=True)/120
    for dx in(0,1):
        for dy in(0,1):w=(1-(x-x0-dx).abs())*(1-(y-y0-dy).abs())*g*st;I.index_add_(0,(b+(y0+dy).long()*197+(x0+dx).long()).reshape(-1),w.reshape(-1))
    I=I.view(B,1,270,197);return (blur(I,1.6)-blur(I,4.3))[:,0]
def templates(mode,a):   # Gram, right side per lid height
    GG=[];BB=[]
    for i in use:
        R=[]
        for k in KS:
            p=L.P[k][i]
            if p is None:R.append(torch.zeros(nh,len(Y[i]),device=dv));continue
            q=T(p)[None].expand(nh,24,2);h=PF
            if mode=="gain":h=PF+a*z[i]*u[None]
            if mode=="tilt":
                X=lift(q,PF);r0=X[:,:1]-C;r0=r0/r0.norm(dim=-1,keepdim=True);v=X-X[:,:1];t=(v-(v*r0).sum(-1,keepdim=True)*r0).norm(dim=-1);th=np.radians(a*z[i]);h=1.36+(PF-1.36)*np.cos(th)+t*np.sin(th)
            X=lift(q,h.clamp(min=.05));I=(render(cast(X,LP["near"]))+render(cast(X,LP["far"])))[:,MK[i]];R.append(I-I.mean(1,keepdim=True))
        G=torch.cat(R);GG.append((G@G.T).cpu().numpy().astype(float));BB.append((G@Y[i]).cpu().numpy().astype(float))
    return np.stack(GG),np.stack(BB)
nk=len(KS)
from wp_fit import job
assert nh==37
def slide(dx):
    for k in KS:L.P[k]=[None if p is None else np.c_[p[:,0]+dx,p[:,1]-np.interp(p[0,0],np.arange(787),L.lid[i])+np.interp(p[0,0]+dx,np.arange(787),L.lid[i])] for i,p in enumerate(P0[k])]
RU=[("none",0)]+[("tilt",a) for a in(-20,-12,-6,6,12,20)]+[("gain",a) for a in(-.4,-.2,.2,.4,.6)]
if __name__=="__main__":
    from multiprocessing import Pool
    pool=Pool(10)
    t=time.time();SL=[0]+[d for d in range(-130,131,20) if abs(d)>=30];res={}
    for dx in SL:
        slide(dx);J=[templates(*r) for r in RU];O=pool.map(job,J,chunksize=1);r={}
        for fam in("none","tilt","gain"):
            c=[q for q,(m,a) in enumerate(RU) if m in("none",fam)];s=[];pk=[]
            for i in range(8):b=min(c,key=lambda q:O[q][i][0]);s.append(O[b][i][1]);pk.append(RU[b][1])
            r[fam]=(np.mean(s),pk,np.round(s,2))
        res[dx]=r;print(dx," | ".join("%s explains %.3f"%(f,v[0]) for f,v in r.items()),"| %.0f s"%(time.time()-t),flush=True)
        if dx==0:
            for f,v in r.items():print("  ",f,"per lid height",v[2],"rule picked",v[1])
            print("   heights without rule",dict(zip([k[6:] for k in KS],HT.cpu().numpy()[O[0][0][2]].round(1))));print("   every rule, held out:"," ".join("%s %+.1f: %.3f"%(m,a,np.mean([x[1] for x in o])) for (m,a),o in zip(RU,O)),flush=True)
    for f in("none","tilt","gain"):w=np.array([res[d][f][0] for d in SL[1:]]);print(f,"real %.3f | misplaced median %.3f best %.3f | as good %d of %d"%(res[0][f][0],np.median(w),w.max(),(w>=res[0][f][0]).sum(),len(w)))
