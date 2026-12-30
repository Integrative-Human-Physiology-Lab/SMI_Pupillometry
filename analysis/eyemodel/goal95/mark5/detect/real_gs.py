# the repaired search on the REAL eye, next to planted cases, all 14 wrong places, and the two suspects
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/gsearch.py").read())
import pickle,os
WP=[(d,0) for d in(-110,-90,-70,-50,-30,30,50,70,90,110)]+[(q,1) for q in(-60,-20,20,60)]
D={(0,0):D14};D.update({w:setup(*w) for w in WP});rng.manual_seed(101)
with torch.no_grad():A0=model(rnd(G14),D14,list(use))[0];B0=model(rnd(GF),F_,list(use))[0]
half=torch.rand(GF,generator=rng,device=dv)<.5;LH=[np.where((LF[i]>0)&half.cpu().numpy()[np.maximum(LF[i],1)-1],LB14[i],0) for i in use]
W0=torch.stack([torch.as_tensor(cv2.resize(cv2.GaussianBlur(WD[i],(0,0),5.),(WW,HH),interpolation=cv2.INTER_AREA),device=dv) for i in use]);D0=torch.stack([torch.roll(W0[i],12,0) for i in use]);D0=(blur(D0[:,None],1.2)-blur(D0[:,None],4.3))[:,0]
Dh=dset(LH,G14);LB,G=LB14,G14;CS=[("REAL EYE",REAL),("fake: same clumps",plant(A0,.25)),("fake: fine lashes, half unseen",plant(B0,.25)),("fake: blurred lashes, no shadow",plant(D0,.25))];R={n:{} for n,_ in CS}
for w in [(0,0)]+WP:
    DI=dic(D[w])
    for n,Y_ in CS:
        if n.endswith("unseen"):
            if w==(0,0):r=gfit(dic(Dh),Dh,Y_)
            else:continue
        else:r=gfit(DI,D[w],Y_)
        R[n][w]=r
        if w==(0,0):print("%-34s model %.3f unseen, %.3f in the fit | per lid height %s"%(n,r[0],r[1],np.round(r[3],2)),flush=True)
    if w!=(0,0):print("  wrong place",w,{n:round(float(R[n][w][0]),3) for n in R if w in R[n]},flush=True)
for n in R:
    v=np.array([R[n][w][0] for w in WP if w in R[n]])
    if len(v):print("%-34s REAL PLACE %.3f | wrong best %.3f, median %.3f | as good %d of %d"%(n,R[n][(0,0)][0],np.nanmax(v),np.nanmedian(v),(v>=R[n][(0,0)][0]).sum(),len(v)),flush=True)
pickle.dump(R,open("detect/real_gs%s.pkl"%os.environ.get("AREA",""),"wb"));print("DONE")
