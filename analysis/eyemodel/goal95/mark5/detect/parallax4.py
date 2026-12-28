# per lower lash: warp a band around it from frame 11797 to the other frames with shift = a + s*(b along the headset move + c across it); s = 0 root, 1 tip. b = parallax, c = control direction
import numpy as np,cv2,pickle
from scipy.ndimage import map_coordinates as mc
from scipy.optimize import minimize
Z=np.load("detect/parallax_frames.npz");I={int(f):cv2.medianBlur(np.minimum(i,200).astype(np.uint8),3).astype(np.float32) for f,i in zip(Z["f"],Z["I"])};A=11797
L={"L1":[(614,880),(505,946),(457,998)],"L2":[(609,915),(567,934),(528,998)],"L3":[(538,868),(476,875),(443,918),(428,951),(390,998)],"L4":[(678,896),(648,918),(609,956),(590,998)],"M1":[(864,885),(826,897),(783,945),(749,992)],"M2":[(902,853),(854,861),(811,892)],"M3":[(916,895),(964,916),(988,954),(1007,997)],"M4":[(1033,861),(1064,871),(1092,907),(1126,959)],"M5":[(983,871),(1000,895),(1014,935)],"M6":[(1073,830),(1107,821),(1145,838),(1183,888)],"M7":[(928,897),(1007,921),(1073,950),(1145,971)],"R1":[(1235,798),(1251,779),(1280,800),(1313,858)],"R2":[(1180,824),(1209,827),(1251,853),(1309,908)],"R3":[(1409,774),(1447,791),(1492,817)]}
def dark(g):return cv2.GaussianBlur(cv2.GaussianBlur(g,(0,0),9)-cv2.GaussianBlur(g,(0,0),1.5),(0,0),1.)
DK={f:dark(g) for f,g in I.items()};S={11797:(0,0),10786:(-2,-4),12588:None,14810:(72,114),15765:(85,116),19796:(74.5,131)};S={k:v for k,v in S.items() if v is not None}
def rs(p,m=60):
    from scipy.interpolate import PchipInterpolator as Pc
    p=np.array(p,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];s=np.linspace(0,d[-1],m);return np.c_[Pc(d,p[:,0])(s),Pc(d,p[:,1])(s)]
def settle(q,D):
    for _ in range(3):
        d=np.gradient(q,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];n=np.c_[-d[:,1],d[:,0]];s=np.arange(-9,10);V=np.stack([mc(D,(q+k*n).T[::-1],order=1) for k in s],1);V=cv2.GaussianBlur(V.astype(np.float32),(1,9),2.);t=np.linspace(-1,1,len(q));c=np.polyfit(t,s[V.argmax(1)],4);q=q+np.polyval(c,t)[:,None]*n
    return q
def val(D,p):return mc(D,p.T[::-1],order=1,mode="constant",cval=np.nan)
u=np.array([85,116.])/np.hypot(85,116);v=np.array([-u[1],u[0]]);R={};t=np.linspace(0,1,60)
for k,p in L.items():
    q=settle(rs(p),DK[A]);d=np.gradient(q,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];n=np.c_[-d[:,1],d[:,0]];W=np.arange(-10,11,2.);P=(q[None]+W[:,None,None]*n[None]).reshape(-1,2);T=np.tile(t,len(W));a=val(DK[A],P);str_=val(DK[A],q).mean();R[k]=dict(q=q,s=str_)
    for f,s0 in S.items():
        if f==A:continue
        def cost(z):
            b=val(DK[f],P+np.array(s0)+z[:2]+T[:,None]*(z[2]*u+z[3]*v));g=np.isfinite(b)&(P[:,1]+s0[1]+z[1]<1072)
            if g.mean()<.45:return 1.
            x,y=a[g]-a[g].mean(),b[g]-b[g].mean();return 1-(x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()+1e-6)+2e-4*(z[2]**2+z[3]**2)
        best=min((minimize(cost,[i,j,b0,0],method="Nelder-Mead",options=dict(maxfev=260,initial_simplex=np.array([[i,j,b0,0]]+[[i+4*(m==0),j+4*(m==1),b0+4*(m==2),4*(m==3)] for m in range(4)]))) for i in(-14,-5,5,14) for j in(-12,0,12) for b0 in(0,8)),key=lambda r:r.fun);R[k][f]=(best.x,1-best.fun)
pickle.dump(R,open("detect/parallax4.pkl","wb"));fr=[10786,14810,15765,19796];print("lash | tip-minus-root shift along the headset move, px (match) | across it");B={f:[] for f in fr};Cx={f:[] for f in fr}
for k in L:
    print(k," ".join("%d: %+5.1f (%.2f)"%(f,R[k][f][0][2],R[k][f][1]) for f in fr),"| across"," ".join("%+5.1f"%R[k][f][0][3] for f in fr))
    for f in fr:
        ok=R[k][f][1]>.7;B[f].append(R[k][f][0][2] if ok else np.nan);Cx[f].append(R[k][f][0][3] if ok else np.nan)
for f in fr:print(f,"CONTROL" if f==10786 else "across the re-seat","n %d median along %+.1f (quartiles %+.1f..%+.1f), across %+.1f"%(np.isfinite(B[f]).sum(),np.nanmedian(B[f]),*np.nanpercentile(B[f],[25,75]),np.nanmedian(Cx[f])))
X=np.array([B[f] for f in fr]);
for i,j in((1,2),(1,3),(2,3),(0,2)):
    g=np.isfinite(X[i])&np.isfinite(X[j]);print("same lash, agreement",fr[i],fr[j],"n",g.sum(),"corr %.2f, difference sd %.1f px"%(np.corrcoef(X[i][g],X[j][g])[0,1],np.std(X[i][g]-X[j][g])) if g.sum()>3 else "")
O=[]
for f in(11797,15765):
    im=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(I[f].astype(np.uint8)),8)
    for k in L:
        q=R[k]["q"]
        if f!=A:
            z=R[k][f][0];im=cv2.polylines(im,[np.round((q+S[f]+z[:2])*16).astype(np.int32)],False,(80,80,255),1,16,4);q=q+S[f]+z[:2]+t[:,None]*(z[2]*u+z[3]*v)
        im=cv2.polylines(im,[np.round(q*16).astype(np.int32)],False,(80,255,255) if f==A or R[k][f][1]>.7 else (160,160,160),1,16,4);cv2.putText(im,k,tuple(int(x) for x in q[0]-[0,6]),0,.55,(120,255,120),2)
    y=0 if f==A else 116;O.append(im[750+y:750+y+ (330 if f==A else 214),330+(0 if f==A else 85):1560+(0 if f==A else 85)])
cv2.imwrite("nets/parallax_lower.png",cv2.resize(np.vstack(O),None,fx=1.5,fy=1.5,interpolation=2))
