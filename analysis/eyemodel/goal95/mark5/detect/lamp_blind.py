# BLIND LAMP SEARCH from the shadows only (Valentin: 'if you got the same lighting independently that would be nice too'). one lamp, 60 mm, direction on a grid centred on straight ahead; NO lamp nudges; heights/bends/tilts/strengths refitted for every direction; scored on lid heights left out. rule fixed before looking: best direction within 15 deg (one grid step) of the glint direction az 45.3 el 1.1 (nose side). env DX = slide the lashes (control)
# REAL LAMPS (Unity rig, SHARED_PARAMS): one nasal LED (az 45.34, el 1.08, distance unknown: env NR mm) + the temporal LED (33.1 mm, env TMP=1), shares of the light from the measured irradiance ratio 2.09 at the apex, 1/r2 and cosine; no made-up second nasal lamp.
# clumps by rule, whole fit on the GPU: every clump has its own rise, bend, sideways tilt, small shift of its shadow direction (lamp nudge, mm, shrunk to 0) and strength; NS random starts at once, gradient fit on 6 lid heights, best start BY FIT scored on the 2 left out (4 folds). wrong places go through the same. usage: clump_opt.py nclumps nstarts steps [quick]
import sys,time,os;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/clump_cast.py").read();s=s[s.index('    s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/whole_pattern.py")'):s.index("    # 40 profiles")];exec("\n".join(l[4:] if l.startswith("    ") else l for l in s.split("\n")))
NC,NS,ST=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]);QK=len(sys.argv)>4;RB=float(os.environ.get('RB','12.8'));exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/clump_root.py").read());LB,G=(clumps_root if os.environ.get('ROOT') else clumps)(NC);HH,WW=270,197
NR=os.environ.get('NR','90');TM=os.environ.get('TMP_LED','1')=='1';OLD=NR=='old';dn=np.array([-63.914,1.688,-63.154]);dn/=np.linalg.norm(dn);LT=np.array([23.335,-2.377,-23.398]);BO=C.cpu().numpy() if False else np.zeros(3)
LMP=[('near',1.),('far',1.)] if OLD else [('N',2.09)]+([('T',1.)] if TM else [])
if not OLD:LP['N']=T(dn*float(NR));LP['T']=T(LT)
AP=T([0.,0.,-13.85])
def share(X,lp):   # share of the light at the shadow point that comes from this lamp
    if OLD:return 1.
    E_=[]
    for q,b in LMP:v=LP[q]-X;d=v.norm(dim=-1);nx_=X/X.norm(dim=-1,keepdim=True);E_.append(b*(LP[q]-AP).norm()**2/d**2*((v*nx_).sum(-1)/d).clamp(min=0))
    return E_[[q for q,_ in LMP].index(lp)]/sum(E_).clamp(min=1e-6)
for i in use:
    n_,cc_=cv2.connectedComponents((WD[i]>.03).astype(np.uint8));lr=np.interp(np.arange(394)*2,np.arange(787),L.lid[i])/2;yy_=np.mgrid[:540,:394][0]-lr[None]
    for q in range(1,n_):
        if yy_[cc_==q].min()*2*MM>1.2:LB[i][cc_==q]=0
def setup(dx,mir):
    o=[]
    for i in use:
        P,dd,w,l=CA[i];x=P[:,0]+dx if not mir else 860-P[:,0]+dx;y=P[:,1]-T(np.interp(P[:,0].cpu().numpy(),xx[0],l))+T(np.interp(x.cpu().numpy(),xx[0],l));g=LB[i][(P[:,1]/2).long().cpu().numpy(),(P[:,0]/2).long().cpu().numpy()];k=torch.as_tensor(g>0,device=dv);g=torch.as_tensor(g-1,device=dv)[k];p=torch.stack([x,y],-1)[k];cx=torch.stack([P[:,0][k][g==q].mean() if (g==q).any() else torch.tensor(0.,device=dv) for q in range(G)]);side=(P[:,0][k]-cx[g])*MM*(-1 if mir else 1)
        S0=lift(p,torch.zeros(len(p),device=dv));N=(S0-C)/(S0-C).norm(dim=-1,keepdim=True);v=p*0;o.append((p,dd[k],w[k],g,side))
    return o
MKS=torch.stack(MK).float()
Yf=torch.zeros(8,HH,WW,device=dv)
for i in use:Yf[i][MK[i]]=Y[i]
nrm=[float(m.sum()) for m in MKS]
def model(par,DA,ids):   # par (S,G,6)
    S=par.shape[0];I=torch.zeros(S*len(ids)*HH*WW,device=dv);rise,bend,side,nx,ny=par[...,0],par[...,1],par[...,2],par[...,3]*0,par[...,4]*0;stg=torch.nn.functional.softplus(par[...,5])
    for a,i in enumerate(ids):
        p,dd,w,g,sd=DA[i];h=(1.36+rise[:,g]*dd+bend[:,g]*dd**2+side[:,g]*sd+dd*float(np.sin(np.radians(4.7*z[i])))).clamp(.1,9.);X=lift(p[None],h)
        for lp,_ in LMP:
            c=cast(X,LP[lp])/4;sh_=share(lift(c.detach()*4,torch.zeros_like(h)),lp);hh=h[...,None]*torch.stack([nx[:,g],ny[:,g]],-1)*57.4/4;c=c+hh*.1;sx,sy=c[...,0],c[...,1];k=((sx>=0)&(sx<196)&(sy>=0)&(sy<269)).float();sx=sx.clamp(0,195.9);sy=sy.clamp(0,268.9);u0,v0=sx.detach().floor(),sy.detach().floor();b=((torch.arange(S,device=dv)*len(ids)+a)*HH*WW)[:,None]
            for ex in(0,1):
                for ey in(0,1):I=I.index_add(0,(b+((v0+ey)*WW+u0+ex).long()).reshape(-1),(stg[:,g]*w*k*sh_*(1-(sx-u0-ex).abs())*(1-(sy-v0-ey).abs())).reshape(-1))
    I=I.view(S*len(ids),1,HH,WW);I=(blur(I,1.2)-blur(I,4.3)).view(S,len(ids),HH,WW);m=MKS[ids];return (I-(I*m).sum((2,3),keepdim=True)/m.sum((1,2))[None,:,None,None])*m
def expl(par,DA,ids):J=model(par,DA,ids);y=Yf[ids];return 2*(J*y).sum((2,3))-(J*J).sum((2,3))   # share explained per start, lid height
FOLD=[(0,4),(1,5),(2,6),(3,7)]
def fit(DA,seed=0):
    out=[];tr_=[];P_=[]
    for f,te in enumerate(FOLD[:1] if QK else FOLD):
        tr=[i for i in use if i not in te];g=torch.Generator(device=dv).manual_seed(seed);par=torch.stack([torch.rand(NS,G,generator=g,device=dv)*2.2-.4,torch.rand(NS,G,generator=g,device=dv)*.2-.1,torch.rand(NS,G,generator=g,device=dv)*1.-.5,torch.zeros(NS,G,device=dv),torch.zeros(NS,G,device=dv),torch.full((NS,G),-5.,device=dv)],-1).requires_grad_(True)
        with torch.no_grad():   # start strength so that the size is right
            J=model(par,DA,tr);k=((J*Yf[tr]).sum((1,2,3))/(J*J).sum((1,2,3)).clamp(min=1e-9)).clamp(.05,50)*float(torch.nn.functional.softplus(torch.tensor(-5.)));par[...,5]=torch.log(torch.expm1(k.clamp(1e-4,20)))[:,None]
        lr=torch.tensor([.05,.012,.03,.03,.03,.12],device=dv);opt=torch.optim.Adam([par],lr=1.,betas=(.9,.98))
        for it in range(ST):
            e=expl(par,DA,tr).mean(1);loss=(-e+.002*(par[...,3]**2+par[...,4]**2).mean(1)+.002*(par[...,1]/.2).pow(2).mean(1)+.002*par[...,2].pow(2).mean(1)).sum();opt.zero_grad();old=par.detach().clone();loss.backward();opt.step()
            with torch.no_grad():par[:]=old+(par-old)*lr*(1 if it<.7*ST else .3)
        with torch.no_grad():e=expl(par,DA,tr).mean(1);b=int(e.argmax());out+=expl(par[b:b+1],DA,list(te))[0].tolist();tr_.append(float(e[b]));P_.append(par[b].detach().cpu().numpy())
    return np.mean(out),np.mean(tr_),out,P_

LMP[:]=[('N',1.)];DA=setup(int(os.environ.get('DX','0')),0);t=time.time();AZ=list(range(-75,76,15));EL=list(range(-30,46,15));M=np.zeros((len(EL),len(AZ)));F_=M.copy()
import itertools,random;J=list(itertools.product(range(len(EL)),range(len(AZ))));random.Random(0).shuffle(J)
for a,(e,z_) in enumerate(J):
    A_,E_=np.radians(AZ[z_]),np.radians(EL[e]);LP['N']=T(60*np.array([-np.sin(A_)*np.cos(E_),np.sin(E_),-np.cos(A_)*np.cos(E_)]));r=fit(DA);M[e,z_],F_[e,z_]=r[0],r[1]
    if a%11==10:print("%d of %d, %.0f s"%(a+1,len(J),time.time()-t),flush=True)
print("share explained on unseen lid heights; columns azimuth (+ = nose side)",AZ)
for e in range(len(EL))[::-1]:print("elevation %+d:"%EL[e],M[e].round(3).tolist())
b=np.unravel_index(M.argmax(),M.shape);u_=lambda A,E_:np.array([-np.sin(np.radians(A))*np.cos(np.radians(E_)),np.sin(np.radians(E_)),-np.cos(np.radians(A))*np.cos(np.radians(E_))]);print("BEST az %d el %d: %.3f | angle to the glint lamp %.1f deg"%(AZ[b[1]],EL[b[0]],M.max(),np.degrees(np.arccos(u_(AZ[b[1]],EL[b[0]])@u_(45.34,1.08)))));pickle.dump((AZ,EL,M,F_),open("detect/lamp_blind_%s.pkl"%os.environ.get('DX','0'),"wb"))
