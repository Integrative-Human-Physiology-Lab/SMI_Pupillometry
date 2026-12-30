# better traces (best path along the dark ridge between the picked points), narrow band, then: shift(tip-root) = flat turn/scale/tilt M*(tip-root vector) + height * headset direction
import re,numpy as np,cv2,pickle,heapq
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/parallax4.py").read();exec(src[:src.index("u=np.array")]);from skimage.graph import route_through_array
u=np.array([85,116.])/np.hypot(85,116);v=np.array([-u[1],u[0]]);t=np.linspace(0,1,60)
D0=DK[A];cost0=np.exp(-np.clip(D0,-5,25)/4)+.02
def near(p,r=9):x,y=int(p[0]),int(p[1]);w=D0[y-r:y+r+1,x-r:x+r+1];j,i=np.unravel_index(w.argmax(),w.shape);return x-r+i,y-r+j
Tq={}
for k,p in L.items():
    p=[near(z) for z in p];pa=[]
    for a,b in zip(p[:-1],p[1:]):pa+=route_through_array(cost0,(a[1],a[0]),(b[1],b[0]),fully_connected=True,geometric=True)[0]
    q=np.array(pa,float)[:,::-1];q=np.c_[[np.convolve(np.pad(q[:,i],8,mode="edge"),np.ones(17)/17,"valid") for i in(0,1)]].T;d=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];g=np.r_[True,np.diff(d)>1e-6];s=np.linspace(0,d[-1],60);Tq[k]=np.c_[np.interp(s,d[g],q[g,0]),np.interp(s,d[g],q[g,1])]
fr=[10786,14810,15765,19796];R={}
for k,q in Tq.items():
    d=np.gradient(q,axis=0);d/=np.maximum(np.linalg.norm(d,axis=1),1e-6)[:,None];n=np.c_[-d[:,1],d[:,0]];W=np.arange(-6,7,2.);P=(q[None]+W[:,None,None]*n[None]).reshape(-1,2);T=np.tile(t,len(W));a=val(D0,P);R[k]=dict(on=float(np.mean(val(D0,q))))
    for f in fr:
        s0=np.array(S[f])
        def cost(z):
            b=val(DK[f],P+s0+z[:2]+T[:,None]*z[2:]);g=np.isfinite(b)&(P[:,1]+s0[1]+z[1]<1070)
            if g.mean()<.5:return 1.
            x,y=a[g]-a[g].mean(),b[g]-b[g].mean();return 1-(x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()+1e-6)+1.5e-4*(z[2]**2+z[3]**2)
        c=sorted([minimize(cost,[i,j,0,0],method="Nelder-Mead",options=dict(maxfev=300,initial_simplex=np.array([[i,j,0,0]]+[[i+4*(m==0),j+4*(m==1),5*(m==2),5*(m==3)] for m in range(4)]))) for i in(-12,-4,4,12) for j in(-10,0,10)],key=lambda r:r.fun)[0];R[k][f]=(c.x,1-c.fun)
ks=list(L);print("trace darkness",{k:round(R[k]["on"],1) for k in ks});Vv=np.array([Tq[k][-1]-Tq[k][0] for k in ks]);H={}
for f in fr:
    b=np.array([R[k][f][0][2:] for k in ks]);m=np.array([R[k][f][1] for k in ks]);ok=m>.7;al,ac=b@u,b@v
    X=Vv;cv_=[];pr=np.full(len(ks),np.nan)
    for i in np.flatnonzero(ok):j=ok.copy();j[i]=False;pr[i]=X[i]@np.linalg.lstsq(X[j],ac[j],rcond=None)[0]
    Ma=np.linalg.lstsq(X[ok],al[ok],rcond=None)[0];ra=al-X@Ma;H[f]=np.where(ok,ra,np.nan);print(f,"CONTROL" if f==10786 else "re-seat","n",ok.sum(),"| raw size along %.1f across %.1f px rms | across after flat turn (left-one-out) %.1f | along after flat turn %.1f"%(np.sqrt(np.mean(al[ok]**2)),np.sqrt(np.mean(ac[ok]**2)),np.sqrt(np.nanmean((ac-pr)**2)),np.sqrt(np.nanmean(H[f]**2))))
print("lash | along left over (px) per frame | match")
for i,k in enumerate(ks):print(k,[round(float(H[f][i]),1) for f in fr],[round(R[k][f][1],2) for f in fr])
for a,b in((14810,15765),(14810,19796),(15765,19796),(10786,15765),(10786,19796)):
    g=np.isfinite(H[a])&np.isfinite(H[b]);print("agreement",a,b,"n",g.sum(),"corr %.2f"%np.corrcoef(H[a][g],H[b][g])[0,1])
pickle.dump(dict(R=R,T=Tq,H=H),open("detect/parallax5.pkl","wb"));O=[]
for f in(A,15765):
    im=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(I[f].astype(np.uint8)),8)
    for k in ks:
        z=np.zeros(4) if f==A else R[k][f][0];q=Tq[k]+S[f]+z[:2]+t[:,None]*z[2:];cv2.polylines(im,[np.round(q*16).astype(np.int32)],False,(80,255,255) if f==A or R[k][f][1]>.7 else (90,90,255),1,16,4);cv2.putText(im,k,tuple(int(x) for x in q[0]-[0,8]),0,.55,(120,255,120),2)
    dx,dy=(0,0) if f==A else (85,116);O.append(im[750+dy:min(1080,1010+dy),330+dx:1560+dx])
cv2.imwrite("nets/parallax_lower.png",cv2.resize(np.vstack(O),None,fx=1.5,fy=1.5,interpolation=2))
