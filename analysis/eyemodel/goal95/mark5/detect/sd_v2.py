# shadow detector v2: (rule 2) missing light against the lit level of the whole hour, (rule 1) sharp = lash, soft = shadow. Nothing is trained; output = strength of the shadow in % of the light, plus its softness (edge width).
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_lit import *
def lit2(f0,f1,n=1500,seed=0,q=70,xmax=None):
    op=np.nanmax(OP[f0:f1]);i=np.arange(len(P));ok=np.isfinite(P).all(1)&((i<f0-1500)|(i>f1+1500))&(OP>min(op+.12,.9))
    S=np.full((270,480),np.nan,np.float32);r=np.random.default_rng(seed);M=np.zeros((270,480))
    c=np.where(ok)[0];c=c[np.argsort(P[c,0])];b=np.array_split(c[:int(.35*len(c))],1)[0];c=np.sort(r.choice(b,min(n,len(b)),False));A=np.stack([np.asarray(Q[k]) for k in c]).astype(np.float32);R=np.hypot(XX[None]-P[c,0][:,None,None]/4,YY[None]-P[c,1][:,None,None]/4);A[R<122]=np.nan;m=np.isfinite(A).mean(0)
    import warnings
    with warnings.catch_warnings():warnings.simplefilter("ignore");L=np.nanpercentile(A,q,axis=0)
    L[m<.25]=np.nan;return L,m,c
def detect(f,U):
    g=cv2.imread(f"f/{f}.png",0)[:,:787].astype(np.float32);s=cv2.GaussianBlur(cv2.medianBlur(g.astype(np.uint8),5).astype(np.float32),(0,0),1.);R=s/U;k=np.isfinite(R);X=np.nan_to_num(R,nan=1.).astype(np.float32)
    gl=cv2.dilate((g>150).astype(np.uint8),np.ones((13,13)))>0;e=lambda n:cv2.getStructuringElement(2,(n,n))
    lo=X[640:780,330:600];w=k[640:780,330:600]&~gl[640:780,330:600];X=X/np.percentile(lo[w],75)      # the frame's own level: exposure and lid-wide dimming
    thin=cv2.morphologyEx(X,cv2.MORPH_CLOSE,e(13))-X;lash=cv2.dilate((thin>.055).astype(np.uint8),e(7))>0;clump=cv2.GaussianBlur(X,(0,0),4)<.62
    D=1-cv2.GaussianBlur(X,(0,0),2.5);eye=k&~gl&~lash&~clump
    return X,D,lash|clump,eye
if __name__=="__main__":
    L,m,c=lit2(42700,42739);L2,_,_=lit2(42700,42739,seed=1,n=700);k=np.isfinite(L)&np.isfinite(L2)&(L>0);print("frames",len(c),"pupil x",np.percentile(P[c,0],[5,50,95]).round(),"openness",np.percentile(OP[c],[5,50]).round(2),"| two draws differ %.1f %%"%(100*np.median(np.abs(L[k]/L2[k]-1))));np.savez("detect/sd_lit5b.npz",L=L,m=m);U=up(L);T=[]
    for f in(42709,42716,42721):
        X,D,la,eye=detect(f,U);g=cv2.imread(f"f/{f}.png",0)[:,:787].astype(float);a=cv2.cvtColor(np.clip((g-8)*1.7,0,255).astype(np.uint8),8);b=a.copy().astype(float);w=np.clip((D-.03)/.15,0,1)*eye;w=(w*.85)[...,None];b=b*(1-w)+np.array([255,120,20])*w;b[la]=b[la]*.6+np.array([50,170,50])*.4;y=slice(390,830);h=np.hstack([a[y],np.full((440,6,3),255.),b[y]]).astype(np.uint8);cv2.putText(h,"clip 5 frame %d"%(f-42699),(8,26),0,.8,(80,255,255),2);cv2.putText(h,"blue = light missing (stronger = darker), green = lash",(805,26),0,.7,(80,255,255),2);T.append(h)
    cv2.imwrite("nets/shadow_detector_v2.png",np.vstack(T))
