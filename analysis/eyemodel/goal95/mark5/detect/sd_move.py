# shadow detector v3: motion test inside the clip. Same spot of the eye, different lid positions: missing light that CHANGES with the lid = shadow (proved); missing light that stays = not proved (mark on the eye, camera, or a shadow that did not move).
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_v2 import *
FR=list(range(42701,42726))
def eye_shift(a,b):        # shift of the eye b against a, from the lower white + limbus side, sub-pixel
    s=lambda g:(lambda z:z-cv2.GaussianBlur(z,(0,0),12))(cv2.GaussianBlur(np.minimum(cv2.medianBlur(g,5),140)[690:800,60:560].astype(np.float32),(0,0),1.5))
    A,B=s(a),s(b);T=A[25:-25,25:-25];R=cv2.matchTemplate(B,T,cv2.TM_CCOEFF_NORMED);_,v,_,(x,y)=cv2.minMaxLoc(R);return x-25,y-25,v
if __name__=="__main__":
    U=up(np.load("detect/sd_lit5b.npz")["L"]);G={f:cv2.imread(f"f/{f}.png",0)[:,:787] for f in FR};ref=42716;lid={}
    from json import load
    tr=np.array([1.]);inf=[]
    for f in FR:
        x,y,v=eye_shift(G[ref],G[f]);g=G[f].astype(np.float32);p=cv2.GaussianBlur(g,(0,0),4)[330:760,440:470].mean(1);e=330+int(np.argmax(p[:-14]-p[14:]))+7;inf.append((f,x,y,v,e))
    print("frame: eye shift x,y (match) lid edge y at crop x 455");print(" ".join("%d:%d,%d(%.2f) %d"%(f-42699,x,y,v,e) for f,x,y,v,e in inf))
    ok=[(f,x,y,e) for f,x,y,v,e in inf if v>.6 and abs(x)<=12 and abs(y)<=12];print("used:",[f-42699 for f,*_ in ok])
    D,E={},{}
    for f,x,y,e in ok:
        X,d,la,eye=detect(f,U);M=np.float32([[1,0,-x],[0,1,-y]]);D[f]=cv2.warpAffine(np.where(eye,d,-9).astype(np.float32),M,(787,1080),flags=cv2.INTER_NEAREST,borderValue=-9);E[f]=e
    K=list(D);S=np.stack([D[f] for f in K]);S[S<-1]=np.nan;ed=np.array([E[f] for f in K]);far=lambda f:np.abs(ed-E[f])>=20;T=[]
    for f in(42709,42716,42721):
        if f not in D:print("frame",f-42699,"not usable");continue
        j=far(f);n=np.isfinite(S[j]).sum(0);base=np.nanpercentile(S[j],25,axis=0);base[n<3]=np.nan;d=D[f].copy();d[d<-1]=np.nan;mv=d-np.maximum(base,0);pr=(d>.04)&(mv>.03);un=(d>.04)&~(mv>.03)
        rg=np.zeros(d.shape,bool);rg[620:780,330:640]=True;print("frame %d: other lid positions %d | white below the lashes: proved shadow %.1f %%, not proved %.1f %%"%(f-42699,j.sum(),100*pr[rg].mean(),100*un[rg].mean()))
        q=[a for a in ok if a[0]==f][0];g=cv2.warpAffine(G[f],np.float32([[1,0,-q[1]],[0,1,-q[2]]]),(787,1080)).astype(float);a=cv2.cvtColor(np.clip((g-8)*1.7,0,255).astype(np.uint8),8);b=a.copy().astype(float)
        for m,c in((pr,(255,120,20)),(un,(60,200,255))):w=(np.clip((np.nan_to_num(d)-.03)/.1,0,1)*.8*m)[...,None];b=b*(1-w)+np.array(c)*w
        y=slice(390,830);h=np.hstack([a[y],np.full((440,6,3),255.),b[y]]).astype(np.uint8);cv2.putText(h,"clip 5 frame %d"%(f-42699),(8,26),0,.8,(80,255,255),2);cv2.putText(h,"blue = changes with the lid, yellow = stays (not proved)",(805,26),0,.7,(80,255,255),2);T.append(h)
    cv2.imwrite("nets/shadow_detector_v3.png",np.vstack(T))
