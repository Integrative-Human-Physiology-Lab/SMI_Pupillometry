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
with torch.no_grad():A0=model(rnd(G14),D14,list(use))[0];B0=model(rnd(GF),F_,list(use))[0]
half=torch.rand(GF,generator=rng,device=dv)<.5;LH=[np.where((LF[i]>0)&half.cpu().numpy()[np.maximum(LF[i],1)-1],LB14[i],0) for i in use]
W0=torch.stack([torch.as_tensor(cv2.resize(cv2.GaussianBlur(WD[i],(0,0),5.),(WW,HH),interpolation=cv2.INTER_AREA),device=dv) for i in use]);D0=torch.stack([torch.roll(W0[i],int(round(12+float(z[i])*0)),0) for i in use]);D0=(blur(D0[:,None],1.2)-blur(D0[:,None],4.3))[:,0]
CASES=[("REAL EYE",REAL,LB14),("A same clumps, noise 25 %",plant(A0,.25),LB14),("B 60 pieces, own heights, noise 25 %",plant(B0,.25),LB14),("C as B, half the casters unseen",plant(B0,.25),LH),("D blurred lashes, no shadow at all",plant(D0,.25),LB14),("E as B, noise 50 %",plant(B0,.5),LB14)]
for n,Y_,lb in CASES:
    t=time.time();Yf[:]=Y_;DA=dset(lb,G14);r=fit(DA);w=[]
    for d in(-70,-30,30,70):w.append(fit(setup(d,0))[0])
    fr=max(np.mean(score([s])[0]) for s in(.75,1.));print("%-38s model %.3f (in the fit %.3f) | wrong places best %.3f, median %.3f | free lid-riding picture %.3f | model / free %.2f | %.0f s"%(n,r[0],r[1],max(w),np.median(w),fr,r[0]/fr,time.time()-t),flush=True)
