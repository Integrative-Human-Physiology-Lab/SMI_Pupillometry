# shadow detector, step 1: LIT LEVEL per picture spot from the whole hour. Lamps and camera are fixed to each other, so a spot of white has one lit brightness; it is taken over frames with the lid clearly higher (never the frame's own +-1500 frames), nearest gaze first.
# light(f) = frame / lit level: 1 = fully lit, below = lash or shadow. The full-resolution frame is used, only the lit level is quarter resolution.
import numpy as np,cv2,sys
Q=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/q4_gray.npy",mmap_mode="r");Z=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/frames.npz");P=Z["pupil_full"];OP=Z["openness"]
YY,XX=np.mgrid[:270,:480]
def lit(f0,f1,n=1500,seed=0,q=70):
    op=np.nanmax(OP[f0:f1]);p=np.nanmedian(P[f0:f1],0);i=np.arange(len(P));c=np.where((OP>min(op+.12,.9))&((i<f0-1500)|(i>f1+1500))&np.isfinite(P).all(1))[0];d=np.hypot(P[c,0]-p[0],(P[c,1]-p[1]));c=c[np.argsort(d)[:n*3]];c=np.sort(np.random.default_rng(seed).choice(c,min(n,len(c)),False))
    S=np.stack([np.asarray(Q[k]) for k in c]).astype(np.float32);r=np.hypot(XX[None]-P[c,0][:,None,None]/4,YY[None]-P[c,1][:,None,None]/4);S[r<112]=np.nan;m=np.isfinite(S).sum(0)          # iris and limbus out
    import warnings
    with warnings.catch_warnings():warnings.simplefilter("ignore");L=np.nanpercentile(S,q,axis=0);sd=np.nanpercentile(S,85,axis=0)-np.nanpercentile(S,40,axis=0)
    L[m<60]=np.nan;return L,m,sd,c,np.hypot(P[c,0]-p[0],P[c,1]-p[1])
def up(L):
    k=np.isfinite(L).astype(np.float32);a=cv2.GaussianBlur(np.nan_to_num(L).astype(np.float32)*k,(0,0),1.5)/(cv2.GaussianBlur(k,(0,0),1.5)+1e-6);a[k==0]=np.nan;return cv2.resize(a,(1920,1080),interpolation=cv2.INTER_LINEAR)[:,900:1687]
def light(f,U):g=cv2.imread(f"f/{f}.png",0)[:,:787].astype(np.float32);return cv2.GaussianBlur(cv2.medianBlur(g.astype(np.uint8),5).astype(np.float32),(0,0),1.2)/U
if __name__=="__main__":
    L,m,sd,c,d=lit(42709,42724);L2,*_=lit(42709,42724,seed=1);k=np.isfinite(L)&np.isfinite(L2);np.savez("detect/sd_lit5.npz",L=L,m=m,sd=sd)
    print("frames used",len(c),"openness",np.percentile(OP[c],[5,50,95]).round(2),"gaze distance px",np.percentile(d,[5,50,95]).round(0),"| two random halves differ %.1f %%"%(100*np.median(np.abs(L[k]/L2[k]-1))))
    U=up(L);T=[]
    for f in(42709,42716,42721):
        g=cv2.imread(f"f/{f}.png",0)[:,:787].astype(float);r=light(f,U);a=np.clip((g-8)*1.7,0,255);b=np.clip(np.nan_to_num(r,nan=0)*190,0,255);y=slice(400,860);p=r[660:760,300:560];print(f-42699,"lower white: light level median %.2f, spread %.3f"%(np.nanmedian(p),np.nanstd(p)))
        h=np.hstack([a[y],np.full((460,6),255.),b[y]]).astype(np.uint8);cv2.putText(h,"frame %d"%(f-42699),(8,26),0,.8,255,2);cv2.putText(h,"light left (picture / lit level)",(805,26),0,.8,255,2);T.append(h)
    u=np.clip((np.nan_to_num(U)-8)*1.7,0,255)[400:860].astype(np.uint8);h=np.hstack([u,np.full((460,6),255,np.uint8),np.clip(cv2.resize(m.astype(np.float32),(1920,1080))[400:860,900:1687]/len(c)*255,0,255).astype(np.uint8)]);cv2.putText(h,"lit level from the whole hour",(8,26),0,.8,255,2);T.append(h);cv2.imwrite("nets/chk.png",np.vstack(T))
