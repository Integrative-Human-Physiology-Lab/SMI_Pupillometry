# SANITY TEST (Valentin): plant shadows with a KNOWN answer in the same 8 pictures (same lashes, lamp, masks, noise), run the same clump fit + the free lid-riding picture, compare with the real eye (.168 / .42).
# A same clumps as the model | B finer: ~60 pieces, each own height | C fine + the camera shows only half of the casters | D no shadow: blurred copy of the lashes themselves, riding with the lid | E = B with twice the noise
import sys,os,time
os.environ.update(ROOT="1",NR="two_eye",TMP_LED="0");src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/clump_light.py").read();ST_=int(sys.argv[1]);sys.argv=["x","14","24",str(ST_)];exec(src[:src.index("t=time.time();r=fit(setup(0,0))")])
wm=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/what_moves.py").read();ns=wm[wm.index("LIDS=torch"):wm.index("for n,sp in [")].replace("def fit(","def fitfree(").replace("fit(sp,lam,[i","fitfree(sp,lam,[i");exec(ns)
LB14,G14=LB,G;LF,GF=clumps_root(60);print("fine pieces",GF,flush=True);REAL=Yf.clone();rng=torch.Generator(device=dv).manual_seed(int(sys.argv[3]) if len(sys.argv)>9 else 3)
def dset(lb,g):
    global LB,G
    LB,G=lb,g;return setup(0,0)
def unit(I):
    I=I*MKS;I=(I-I.sum((1,2),keepdim=True)/MKS.sum((1,2))[:,None,None])*MKS;return I/(I**2).sum((1,2),keepdim=True).sqrt()
def rnd(g):return torch.stack([torch.rand(g,generator=rng,device=dv)*1.3+.1,torch.rand(g,generator=rng,device=dv)*.16-.08,torch.rand(g,generator=rng,device=dv)*.6-.3,torch.zeros(g,device=dv),torch.zeros(g,device=dv),torch.rand(g,generator=rng,device=dv)*1.5],-1)[None]
def noise():N=torch.randn(8,1,HH,WW,generator=rng,device=dv);return unit((blur(N,1.2)-blur(N,4.3))[:,0])
def plant(I,s):return unit(unit(I)*(1-s)**.5+noise()*s**.5)
F_=dset(LF,GF);D14=dset(LB14,G14)
with torch.no_grad():PA=rnd(G14);A0=model(PA,D14,list(use))[0]
half=torch.rand(GF,generator=rng,device=dv)<.5;LH=[np.where((LF[i]>0)&half.cpu().numpy()[np.maximum(LF[i],1)-1],LB14[i],0) for i in use]
W0=torch.stack([torch.as_tensor(cv2.resize(cv2.GaussianBlur(WD[i],(0,0),5.),(WW,HH),interpolation=cv2.INTER_AREA),device=dv) for i in use]);D0=torch.stack([torch.roll(W0[i],int(round(12+float(z[i])*0)),0) for i in use]);D0=(blur(D0[:,None],1.2)-blur(D0[:,None],4.3))[:,0]

YA=plant(A0,.25);Yf[:]=YA
with torch.no_grad():
    best=max((float(expl(torch.cat([PA[...,:5],torch.log(torch.expm1(torch.nn.functional.softplus(PA[...,5:])*k))],-1),D14,list(use)).mean()),k) for k in np.geomspace(.005,5,60));print("A: score of the TRUE answer %.3f"%best[0],flush=True)
for n,Y_ in(("A",YA),("REAL EYE",REAL)):
    for st in(150,600):
        Yf[:]=Y_;ST=st;t=time.time();r=fit(D14);print("%-9s %d steps: unseen %.3f, in the fit %.3f | %.0f s"%(n,st,r[0],r[1],time.time()-t),flush=True)
        if n=="A":
            P=np.stack(r[3]);q=PA[0].cpu().numpy();print("    rise found against true: corr %s, mean error %s mm/mm"%([round(float(np.corrcoef(p[:,0],q[:,0])[0,1]),2) for p in P],[round(float(np.abs(p[:,0]-q[:,0]).mean()),2) for p in P]),flush=True)
