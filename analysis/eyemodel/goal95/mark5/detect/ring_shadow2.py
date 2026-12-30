# OVAL ring allowed (cos2, sin2 fitted on the other angles). iris edge minus the calibrated ring, by angle; does it follow the lid, on unseen moments? position error of the ring taken off with OTHER angles only
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import pickle,numpy as np
from iris_ring import TH,C_,S_
D=np.degrees(TH);Z=[z for z in pickle.load(open("detect/iris_ring.pkl","rb")) if z[2]];ks=sorted({z[0] for z in Z});M=np.array([ks.index(z[0]) for z in Z])
E=np.array([z[2]["v"]-z[2]["r"] for z in Z]);G=np.array([z[2]["gap"] for z in Z]);E[(G<30)|(abs(E)>25)]=np.nan;E[:,(D>60)&(D<120)]=np.nan   # lid itself, wild points, lower lid
Z_={"nose upper (shadow zone)":(D>=-30)&(D<5),"nose lower":(D>=15)&(D<50),"temple upper":(D>175)&(D<=210),"temple lower":(D>130)&(D<=165)}
H=np.nanmedian(G[:,(D>150)&(D<200)],1);H2=np.nanmedian(G[:,(D>-20)&(D<30)],1);H=(H+H2)/2;H-=np.nanmean(H);print("frames",len(E),"moments",len(ks),"lid height sd between moments %.0f px, within %.0f px"%(np.std([H[M==m].mean() for m in range(len(ks))]),np.median([H[M==m].std() for m in range(len(ks))])))
for nm,z in Z_.items():
    F=np.full_like(E,np.nan);A=np.c_[C_,S_,np.ones(len(D)),np.cos(2*TH),np.sin(2*TH)]
    for i in range(len(E)):
        g=np.isfinite(E[i])&~z
        if g.sum()<60:continue
        w=np.ones(g.sum())
        for _ in range(6):p=np.linalg.lstsq(A[g]*w[:,None],E[i][g]*w,rcond=None)[0];w=1/np.sqrt(np.maximum(abs(E[i][g]-A[g]@p),.5))
        F[i]=E[i]-A@p
    X=F[:,z];y=np.nanmean(X,1);y[np.isfinite(X).sum(1)<12]=np.nan;ok=np.isfinite(y)&np.isfinite(H);mm=[m for m in range(len(ks)) if (ok&(M==m)).sum()>=8]
    if len(mm)<5:print(nm,"too few moments",len(mm));continue
    mu=np.array([y[ok&(M==m)].mean() for m in mm]);hm=np.array([H[ok&(M==m)].mean() for m in mm]);sl=np.array([np.polyfit(H[ok&(M==m)],y[ok&(M==m)],1)[0] if H[ok&(M==m)].std()>1.5 else np.nan for m in mm]);sl=sl[np.isfinite(sl)]
    a=b=c=0.
    for q in range(len(mm)):
        t=np.arange(len(mm))!=q;p=np.polyfit(hm[t],mu[t],1);a+=abs(mu[q]);b+=abs(mu[q]-mu[t].mean());c+=abs(mu[q]-np.polyval(p,hm[q]))
    n=len(mm);print("%-25s mean shift %+.2f px, sd between moments %.2f | %d moments | with lid height between moments: corr %+.2f | within moments: slope %+.3f px/px, + in %d of %d | unseen moment error: ring %.2f, + mean shift %.2f, + lid height %.2f"%(nm,mu.mean(),mu.std(),n,np.corrcoef(hm,mu)[0,1],np.median(sl) if len(sl) else np.nan,(sl>0).sum(),len(sl),a/n,b/n,c/n))
