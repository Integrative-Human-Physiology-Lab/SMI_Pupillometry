# shadow detector, the other half of rule 2: marks that belong to the EYE. Open-lid frames in many gaze directions, each divided by the lit level and turned back to the gaze of the target frame on the 12 mm sphere of the rig; what stays = mark on the eye, not a shadow.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_v2 import *
import shadow_engine as SE
C=np.array(SE.G["T"][4]);pos,fw,rt,uu,F,W,H=SE.pos,SE.fwd,SE.rt,SE.up_,SE.F_,SE.W_,SE.H_
def dirs(x,y,R):          # raw px -> unit vector from the eye centre
    sx=W-1-(x-235);sy=H-y;d=fw+((sx-W/2)/F)[...,None]*rt+((sy-H/2)/F)[...,None]*uu;d/=np.linalg.norm(d,axis=-1,keepdims=True);o=pos-C;b=(d*o).sum(-1);q=b*b-(o@o)+R*R;t=-b-np.sqrt(np.where(q>0,q,np.nan));return (o+t[...,None]*d)/R
def px(n,R):
    X=C+R*n-pos;z=X@fw;return W-1-(W/2+F*(X@rt)/z)+235,H-(H/2+F*(X@uu)/z)
def turn(a,b):            # smallest rotation a -> b
    v=np.cross(a,b);c=a@b;K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]);return np.eye(3)+K+K@K/(1+c)
GX,GY=np.meshgrid(np.arange(225,422),np.arange(120,215))      # quarter px grid of the target frame
def hpn(a,s=9):
    k=np.isfinite(a).astype(np.float32);b=np.nan_to_num(a).astype(np.float32);w=cv2.GaussianBlur(k,(0,0),s)+1e-6;r=b-cv2.GaussianBlur(b*k,(0,0),s)/w;r[(k==0)|(w<.35)]=np.nan;return r
def warp(k,L,Pt,rp,dy=0):
    a=dirs(np.array(Pt[0]),np.array(Pt[1]),rp);b=dirs(np.array(P[k,0]),np.array(P[k,1]),rp)
    if not(np.isfinite(a).all() and np.isfinite(b).all()):return None
    n=dirs(GX*4.+2,GY*4.+2,12.)@turn(a,b).T;x,y=px(n,12.);x,y=(x-2)/4,(y-2)/4;I=cv2.GaussianBlur(np.asarray(Q[k]).astype(np.float32),(0,0),.8)/L;I[np.hypot(XX-P[k,0]/4,YY-P[k,1]/4)<112]=np.nan;I[I>1.35]=np.nan;I[I<.6]=np.nan
    w=cv2.remap(np.where(np.isfinite(I),I,-9).astype(np.float32),x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR,borderValue=-9);w[(w<0)|(n[...,2]>-.15)]=np.nan;return hpn(w)
if __name__=="__main__":
    L=np.load("detect/sd_lit5b.npz")["L"];Pt=np.nanmedian(P[42709:42724],0);r=np.random.default_rng(1);i=np.where(np.isfinite(P).all(1)&(OP>.93)&~((np.arange(len(P))>41200)&(np.arange(len(P))<44240)))[0];i=r.choice(i,1200,False);print("target gaze px",Pt.round(),"| other gazes x",np.percentile(P[i,0],[5,50,95]).round(),"y",np.percentile(P[i,1],[5,50,95]).round())
    def maps(rp,ids):
        S=[w for w in(warp(k,L,Pt,rp) for k in ids) if w is not None];S=np.stack(S);m=np.isfinite(S).sum(0);M=np.nanmedian(S,0);M[m<25]=np.nan;return M,m
    def cc(a,b):k=np.isfinite(a)&np.isfinite(b);return np.corrcoef(a[k],b[k])[0,1],int(k.sum())
    o=np.argsort(P[i,0]);A,B=i[o[:500]],i[o[-500:]];best=None
    for rp in(8.,9.,10.,11.,12.):
        a,b=maps(rp,A)[0],maps(rp,B)[0];c,n=cc(a,b);print("pupil radius %.0f mm: map from left gazes against map from right gazes r = %.2f (%d spots)"%(rp,c,n),flush=True);best=max(best or (-1,0),(c,rp))
    M,m=maps(best[1],i);np.savez("detect/sd_eye5.npz",M=M,m=m,rp=best[1]);T=[]
    print("eye map: spread %.2f %%, spots known %.0f %%"%(100*np.nanstd(M),100*np.isfinite(M).mean()))
    for f in(42709,42721):
        I=hpn(cv2.GaussianBlur(np.asarray(Q[f]).astype(np.float32),(0,0),.8)[120:215,225:422]/L[120:215,225:422]);y=slice(48,78);x=slice(80,155);c,n=cc(I[y,x],M[y,x]);print("frame %d, white below the lashes: agrees with the eye map r = %.2f (%d spots)"%(f-42699,c,n));T.append(I)
    show=lambda a:cv2.resize(np.clip(128+np.nan_to_num(a)*1300,0,255).astype(np.uint8),None,fx=5,fy=5,interpolation=1);h=[show(T[0]),show(T[1]),show(M)]
    for a,t in zip(h,("clip 5 frame 10, light map","clip 5 frame 22, light map","marks on the eye, from other gazes")):cv2.putText(a,t,(8,26),0,.8,255,2)
    cv2.imwrite("nets/chk.png",np.vstack(h))
