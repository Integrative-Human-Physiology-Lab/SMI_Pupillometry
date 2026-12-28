# shadow detector, step 1 (Valentin's rule 2): lit picture of the eye for a frame from the whole hour (quarter resolution): same eye position, any lid height; reference = bright, robust level over the aligned frames; frame / reference = how much light is missing
import numpy as np,cv2,sys,json
Q=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/q4_gray.npy",mmap_mode="r");Z=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/frames.npz");P=Z["pupil_full"];OP=Z["openness"]
def patch(g,x0,y0,w,h):return cv2.GaussianBlur(g[y0:y0+h,x0:x0+w].astype(np.float32),(0,0),1)
BX=(250,166,160,36)           # lower white, x0 y0 w h in quarter px: no lash, no shadow
def hpz(a):a=a-cv2.GaussianBlur(a,(0,0),6);return a
def ref(f,n=400,rad=60,skip=1500):
    t=np.asarray(Q[f]);x0,y0,w,h=BX;T=hpz(patch(t,x0,y0,w,h));d=np.hypot(*(P-P[f]).T);c=np.where((d<rad*2)&(OP>.3)&(np.abs(np.arange(len(P))-f)>skip))[0];r=np.random.default_rng(0)
    if len(c)>4000:c=np.sort(r.choice(c,4000,False))
    S=[]
    for i in c:
        g=np.asarray(Q[i]);m=hpz(patch(g,x0-14,y0-12,w+28,h+24));R=cv2.matchTemplate(m,T,cv2.TM_CCOEFF_NORMED);_,v,_,q=cv2.minMaxLoc(R);S.append((v,i,q[0]-14,q[1]-12))
    S.sort(reverse=True);return t,S,len(c)
if __name__=="__main__":
    print(Q.shape,Q.dtype,"openness",np.nanpercentile(OP,[5,25,50,75,95]).round(2))
    for f in(42709,42716,42721):
        t,S,n=ref(f);v=np.array([s[0] for s in S]);print("frame",f,"candidates",n,"| match best %.2f, 100th %.2f, 400th %.2f"%(v[0],v[min(99,len(v)-1)],v[min(399,len(v)-1)]),"| shifts of the best",[(s[1],round(s[0],2),s[2],s[3],round(float(OP[s[1]]),2)) for s in S[:6]])
        a=[t]+[np.asarray(Q[s[1]]) for s in S[:5]];cv2.imwrite("nets/chk_%d.png"%f,np.vstack([np.hstack([np.clip(cv2.resize(i,None,fx=1.3,fy=1.3).astype(float)*1.6,0,255) for i in a[k:k+3]]) for k in(0,3)]))
