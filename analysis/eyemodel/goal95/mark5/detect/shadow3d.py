# shadow of the open-eye 3D shape (66, 71, 72). Light direction scanned; chosen on 13,14, tested on 15,16,17. Only clean eye counts: lashes themselves, the lid side and glints masked.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from open3d import *
from scipy.ndimage import map_coordinates as mc
J=json.load(open("detect/open3d.json"));X={a:np.array(v_) for a,v_ in J["X"].items()};MO={int(f):np.array(m) for f,m in J["M"].items()};R12=12.
W=lambda P,f:(P-T)@Ro.from_rotvec(MO[f][:3]).as_matrix().T+T+MO[f][3:]
def cast(P,az,el,d=70):
    a,e=np.radians([az,el]);S=T+d*np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)]);r=P-S;L_=np.linalg.norm(r,axis=1);r/=L_[:,None];o=S-T;B=r@o;q=B*B-o@o+R12**2;t=-B-np.sqrt(np.maximum(q,0));Y=S+r*t[:,None];p=proj(Y);p[(q<=0)|(t<L_-.05)|(((Y-T)*(-T/np.linalg.norm(T))).sum(1)<0)]=np.nan;return p
I={};K={}
for f in(13,14,15,16,17):
    a=np.minimum(im(42608+f),220).astype(np.float32);l=np.log(a+10);I[f]=cv2.GaussianBlur(l,(0,0),2)-cv2.GaussianBlur(l,(0,0),12);m=np.zeros(a.shape,np.uint8)
    for b in A:cv2.polylines(m,[O[f,b].astype(np.int32)],0,1,17)
    e=O[f,"66"];y=np.interp(np.arange(a.shape[1]),e[np.argsort(e[:,0]),0],e[np.argsort(e[:,0]),1],left=-1,right=1e4);xx=np.arange(a.shape[1]);x0,y0=e[e[:,0].argmin()];y=np.where(xx<x0,y0-(x0-xx)*.55,y)  # lid slopes up to the left
    k=(m==0)&(np.arange(a.shape[0])[:,None]>y[None]+10)&(cv2.dilate((a>190).astype(np.uint8),np.ones((9,9)))==0)&(xx[None]<780);K[f]=k.astype(np.float32)
def score(G,fr,az,el):
    v=[];n=0
    for f in fr:
        for P in G[f]:
            p=cast(P,az,el);p=p[np.isfinite(p).all(1)]
            if len(p)<6:continue
            p=rs(p,60);dl=np.linalg.norm(np.diff(p,axis=0),axis=1).sum();d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]+1e-9;N_=np.c_[-d[:,1],d[:,0]];s=lambda j:mc(I[f],(p+N_*j).T[::-1],order=1);w=mc(K[f],p.T[::-1],order=0)*dl/60;v.append(((s(-9)+s(9))/2-s(0))*w);n+=w.sum()
    return (np.concatenate(v).sum()/n if n>60*len(fr) else 0),n/len(fr)
AZ=list(range(-84,85,4));EL=list(range(-60,73,4));FA=(13,14);FB=(15,16,17)
G={"real":{f:[W(X[a],f) for a in A] for f in K}}
G["mirrored"]={f:[np.c_[2*np.vstack(L_)[:,0].mean()-P[:,0],P[:,1:]] for P in L_] for f,L_ in G["real"].items()}
for s_,k in((.6,"heights x0.6"),(1.5,"heights x1.5")):
    G[k]={f:[T+(P-T)/np.linalg.norm(P-T,axis=1)[:,None]*(12+s_*(np.linalg.norm(P-T,axis=1)-12))[:,None] for P in L_] for f,L_ in G["real"].items()}
for nm_,g in G.items():
    P1=np.array([[score(g,FA,a,e)[0] for e in EL] for a in AZ]);P2=np.array([[score(g,FB,a,e)[0] for e in EL] for a in AZ]);i=np.unravel_index(P1.argmax(),P1.shape);j=np.unravel_index(P2.argmax(),P2.shape);rk=(P2<P2[i]).mean()*100
    print("%-13s best on 13-14: az %d el %d %.3f (%.0f px of line on the eye) -> 15-17 %.3f, better than %.0f%% of directions | best on 15-17: az %d el %d %.3f"%(nm_,AZ[i[0]],EL[i[1]],P1[i],score(g,FA,AZ[i[0]],EL[i[1]])[1],P2[i],rk,AZ[j[0]],EL[j[1]],P2[j]),flush=True)
    if nm_=="real":
        best=(AZ[i[0]],EL[i[1]]);o=np.argsort(-(P1+P2).ravel())[:8];print("   top overall",[(AZ[a//len(EL)],EL[a%len(EL)],round(float((P1+P2).ravel()[a]/2),3)) for a in o])
for n_,S in(("near",[-23.566,.622,-27.048]),("far",[-63.91,1.69,-63.15]),("temporal",[23.335,-2.377,-23.398])):
    d=np.array(S)-T;az=np.degrees(np.arctan2(d[0],-d[2]));el=np.degrees(np.arcsin(d[1]/np.linalg.norm(d)));print("assumed lamp",n_,"az %.0f el %.0f"%(az,el),"score 13-14 %.3f 15-17 %.3f"%(score(G["real"],FA,az,el)[0],score(G["real"],FB,az,el)[0]))
z=1.7;R=[]
for f in(14,16):
    u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),8)[330:760,250:787],None,fx=z,fy=z,interpolation=2);e=u.copy();e[cv2.resize(K[f][330:760,250:787],None,fx=z,fy=z,interpolation=0)==0]=(e[cv2.resize(K[f][330:760,250:787],None,fx=z,fy=z,interpolation=0)==0]*.6).astype(np.uint8)
    for P in G["real"][f]:
        for p,c in((proj(P),(80,220,255)),(cast(P,*best),(240,230,90))):
            p=p[np.isfinite(p).all(1)]
            if len(p)>1:cv2.polylines(e,[((p-[250,330]+.5)*z).astype(np.int32)],0,c,2,16)
    cv2.putText(u,"frame %d"%f,(8,26),0,.8,(80,255,255),2);R.append(np.hstack([u,e]))
cv2.imwrite("nets/chk.png",np.vstack(R))
