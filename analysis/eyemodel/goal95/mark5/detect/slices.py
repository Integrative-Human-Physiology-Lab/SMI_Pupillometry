# motion-path slices (Xu et al. 2014): one row just below the lid, from every single frame, stacked over time. lid movement taken out by the flat (affine) motion of the tracked lash points. no averaging over frames.
import numpy as np,cv2,pickle
from scipy.ndimage import map_coordinates
D=pickle.load(open("detect/layer_data.pkl","rb"));X=np.arange(787);cl=cv2.createCLAHE(3.,(8,8));x0,x1=250,740;S=3;out=[]
def go(nm,fr,offs=(35,60,85,110)):
    z=np.load(f"nets/{nm}.npz");F=list(z["frames"]);q=min(D,key=lambda f:abs(f-fr));t0=F.index(q);k=z["fb"]<1.;T=z["tr"][:,k].astype(float);P=T[t0];lid=cv2.GaussianBlur(D[q]["lid"].astype(np.float32)[None],(0,0),12)[0];dd=P[:,1]-np.interp(P[:,0],X,lid);s=(dd>-15)&(dd<150)&(P[:,0]<740);T=T[:,s];P=T[t0];B=np.c_[P-P.mean(0),np.ones(len(P))]
    I=[cl.apply(cv2.imread(f"f/{f}.png",0)) for f in F];xs=np.arange(x0,x1,1/S);R={}
    for d in offs:
        g=np.c_[xs,np.interp(xs,X,lid)+d];rows=[]
        for t in range(len(F)):
            w=np.ones(len(P))
            for _ in range(5):C=np.linalg.lstsq(B*w[:,None],T[t]*w[:,None],rcond=None)[0];r=np.hypot(*(T[t]-B@C).T);w=1/np.maximum(1,r/1.5)
            h=np.c_[g-P.mean(0),np.ones(len(g))]@C;rows.append(np.mean([map_coordinates(I[t].astype(np.float32),[h[:,1]+e,h[:,0]],order=1) for e in(-1.5,0,1.5)],0))
        R[d]=np.stack(rows)
    im=cv2.cvtColor(cv2.resize(I[t0][int(lid[x0:x1].min())-50:int(lid[x0:x1].max())+150,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);oy=int(lid[x0:x1].min())-50;bl=[im]
    for m,d in enumerate(offs):
        col=[(80,200,255),(120,230,120),(255,190,90),(230,140,255)][m];pts=np.c_[(xs-x0)*S,(np.interp(xs,X,lid)+d-oy)*S].astype(np.int32);cv2.polylines(im,[pts],False,col,2,cv2.LINE_AA)
        a=R[d];b=cv2.GaussianBlur(a,(0,0),sigmaX=40,sigmaY=.01);a=np.clip(128+(a-b)*1.6,0,255).astype(np.uint8);a=cv2.cvtColor(cv2.resize(a,(a.shape[1],a.shape[0]*9),interpolation=cv2.INTER_LINEAR),cv2.COLOR_GRAY2BGR);bar=np.full((8,a.shape[1],3),col,np.uint8);bl+=[bar,a]
    cv2.imwrite(f"nets/slices_{nm}.png",np.vstack(bl));print(nm,"frames",F[0],F[-1],"lash points",len(P));return R
R={n:go(n,f) for n,f in(("mt4a",50006),("mt4",50040),("mt5",63507))};pickle.dump(R,open("detect/slices.pkl","wb"))
