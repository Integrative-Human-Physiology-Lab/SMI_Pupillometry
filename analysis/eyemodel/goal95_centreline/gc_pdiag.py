"""DIAGNOSIS beside the fixed score: where does the held-out error come from? (1) prediction against the SAME lash measured in that frame by the main run (2) main-run lines against the independent trace of that frame (3) step-weighted prediction"""
from gc_pscore import *
from gc_online import prof
A=[]
for n in sys.argv[1:]:
    X=pickle.load(open(OUT+f"follow_{n}.pkl","rb")); R=RS[n]; m=R["mid"]; M,H=X["main"],X["nomid"]; Tr,_,cn=load(m); sv=M["survive"]; s1=np.linalg.norm(np.median(ap(np.asarray(R["S"][m-1,m]),R["pts"][m-1])-R["pts"][m-1],0)); s2=np.linalg.norm(np.median(ap(np.asarray(R["S"][m+1,m]),R["pts"][m+1])-R["pts"][m+1],0)); w2=s1/(s1+s2)
    d1=[];d2=[];dw=[];one=[]
    for i in range(len(sv)):
        if not (M["T"][m][2][i] and H["T"][m-1][2][i] and H["T"][m+1][2][i]): continue
        a,b=[ap(np.asarray(R["S"][f,m]),H["T"][f][0][i]) for f in (m-1,m+1)]; q=M["T"][m][0][i]; h=mean2(a,b); a=resample(a); hw=a+(h-a)*2*w2 if len(h)==len(a) else h
        e=lambda p:float(np.nanmedian(across(q,p))) if np.isfinite(across(q,p)).mean()>=.5 else np.nan
        d1.append((e(h),sv[i])); dw.append((e(hw),sv[i])); one.append((e(a),e(b)))
    d1,dw,one=map(np.array,(d1,dw,one)); k=d1[:,1]>0; ml=[M["T"][m][0][i] for i in range(len(sv)) if M["T"][m][2][i]]; z=score(Tr,ml); w=np.array([len(t) for t in Tr],float); on=lambda Ps:(lambda r:float((r[:,2]*(np.abs(r[:,0])<=1.5)).sum()/r[:,2].sum()))(np.concatenate([prof(F[m],p) for p in Ps]))
    print(n,m,"| same lash, prediction vs measured: median",np.nanmedian(d1[:,0]).round(2),"survivors",np.nanmedian(d1[k,0]).round(2),"mean",np.nanmean(d1[k,0]).round(2),"| step-weighted survivors",np.nanmedian(dw[k,0]).round(2),"mean",np.nanmean(dw[k,0]).round(2),"| one side only",np.nanmedian(one,0).round(2),"|| independent trace vs lines measured in that very frame: mean",round(float((np.array([x[0] for x in z])*w).sum()/w.sum()),2),"median",round(float(np.median([x[0] for x in z])),2),"cov3",round(float((np.array([x[1] for x in z])*w).sum()/w.sum()),2),"|| on a dark line: independent",round(on(Tr),2),"main run",round(on(ml),2),"moved 14 px",round(on([p+[14,0] for p in ml]),2))
