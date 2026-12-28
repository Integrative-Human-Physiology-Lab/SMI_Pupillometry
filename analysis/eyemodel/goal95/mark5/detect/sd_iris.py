# shadows on the IRIS: frame / lit iris. Lit iris = same gaze (pupil centre within 14 px) and similar pupil size, lid higher, from the rest of the hour (quarter resolution), aligned on the pupil; own +-1500 frames left out.
import numpy as np,cv2,warnings;warnings.filterwarnings("ignore")
D0="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/";Q=np.load(D0+"q4_gray.npy",mmap_mode="r");Z=np.load(D0+"frames.npz");P=Z["pupil_full"];OP=Z["openness"];AR=Z["pupil_area_q4"];N=len(P);YY,XX=np.mgrid[:270,:480]
def at(k,p):return cv2.warpAffine(np.asarray(Q[k]),np.float32([[1,0,(p[0]-P[k,0])/4],[0,1,(p[1]-P[k,1])/4]]),(480,270),flags=1,borderValue=0).astype(np.float32)
def ref(f,p,ar,op,half=None,q=60):
    i=np.arange(N);ok=(np.hypot(*(P-p).T)<14)&(np.abs(AR/ar-1)<.12)&(OP>op+.04)&(abs(i-f)>1500);c=np.where(ok)[0]
    if half is not None:c=c[half::2]
    if len(c)<20:return None,len(c)
    c=c[np.linspace(0,len(c)-1,min(300,len(c))).astype(int)];return np.nanpercentile(np.stack([at(k,p) for k in c]),q,axis=0),len(c)
def light(f,R,p,ar):
    g=np.asarray(Q[f]).astype(np.float32);r=np.hypot(XX-p[0]/4,YY-p[1]/4);r0=np.sqrt(ar/np.pi);z=(r>r0+3)&(r<82)&(g<120);d=cv2.GaussianBlur(g,(0,0),1)/np.maximum(cv2.GaussianBlur(R,(0,0),1),3);low=z&(YY>p[1]/4+.3*r0)
    return d/np.median(d[low]),z,r0
if __name__=="__main__":
    print("clip frames: pupil, area, openness, usable lit frames");use=[]
    for f in(42613,42617,42620,42624,42950,42960,42975,63455,63490,63520):
        p,ar,op=P[f],AR[f],OP[f];R,n=ref(f,p,ar,op);print(f,p.round(),ar,op.round(2),n,flush=True)
        if R is not None:use.append((f,R,p,ar,op))
    T=[]
    for f,R,p,ar,op in use:
        d,z,r0=light(f,R,p,ar);a,_=ref(f,p,ar,op,0);b,_=ref(f,p,ar,op,1);h=np.nanmedian(np.abs(a[z]/b[z]-1)) if a is not None and b is not None else np.nan;up=z&(YY<p[1]/4-.5*r0);lo=z&(YY>p[1]/4+.5*r0);print(f,"halves differ %.1f %% | lower iris spread %.1f %% | upper iris: %.0f %% of it > 8 %% darker"%(100*h,100*np.std(d[lo]),100*np.mean(d[up]<.92)))
        x0,y0=int(p[0]/4)-95,max(int(p[1]/4)-90,0);s=(slice(y0,y0+175),slice(max(x0,0),max(x0,0)+190));g=np.clip((np.asarray(Q[f]).astype(float)-8)*2,0,255);c=[cv2.resize(np.clip(v,0,255).astype(np.uint8)[s],(570,525),interpolation=2) for v in(g,(R-8)*2,np.where(z,d*170,0))];h=np.hstack(c);[cv2.putText(h,t,(8+570*i,24),0,.7,255,2) for i,t in enumerate((f"frame {f}","lit iris, rest of the hour","light left"))];T.append(h)
    if T:cv2.imwrite("nets/chk.png",np.vstack(T[:4]))
