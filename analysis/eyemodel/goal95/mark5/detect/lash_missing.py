# lashes without a line. every single frame: dark ridges (3 widths) -> moved to common lash coordinates by that frame's own fan -> one vote per OPENING per place and direction (no averaged pictures). kept: ridges voted for in two separate halves of the openings. control: the same with each opening shifted at random
import pickle,numpy as np,cv2
from skimage.morphology import skeletonize
from skimage.measure import label,regionprops
from concurrent.futures import ThreadPoolExecutor
D=pickle.load(open("detect/strand_all.pkl","rb"));OUT=D["OUT"];C=[np.asarray(c,float) for c in D["C"]];HG=np.array([h for h in sorted(OUT) if OUT[h]["corr"]>=.7]);ep=np.r_[0,np.cumsum(np.diff(HG)>2)];ne=ep.max()+1;A=np.concatenate(C);lo=np.floor(A.min(0)-60).astype(int);hi=np.ceil(A.max(0)+60).astype(int);W,H=hi-lo;NB=12
known=np.zeros((H,W),np.uint8);[cv2.polylines(known,[np.round(c-lo).astype(np.int32)],False,1,1) for c in C];dk=cv2.distanceTransform(1-known,cv2.DIST_L2,5)
def one(h):
    I=cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0);I=np.log(cv2.medianBlur(I,3).astype(np.float32)+8);X=np.concatenate(OUT[h]["X"]);Q=np.c_[A,np.ones(len(A))];w=np.ones(len(A))
    for _ in range(5):c=np.linalg.lstsq(Q*w[:,None],X*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(X-Q@c).T)/.7))
    M=c.T.astype(np.float64).copy();M[:,2]=c[:2].T@lo+c[2];J=cv2.warpAffine(I,M,(int(W),int(H)),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE);best=np.zeros((H,W),np.float32);an=np.zeros((H,W),np.float32)
    for s in(1.3,1.9,2.7):
        g=cv2.GaussianBlur(J,(0,0),s);xx=cv2.Sobel(g,cv2.CV_32F,2,0,ksize=3)/4;yy=cv2.Sobel(g,cv2.CV_32F,0,2,ksize=3)/4;xy=cv2.Sobel(g,cv2.CV_32F,1,1,ksize=3)/4;t=np.sqrt(((xx-yy)/2)**2+xy**2);l=((xx+yy)/2+t)*s**1.5;m=((xx+yy)/2-t)*s**1.5;v=np.where(np.abs(m)<.5*l,l,0);th=.5*np.arctan2(2*xy,xx-yy);u=v>best;best[u]=v[u];an[u]=th[u]
    n=np.stack([np.cos(an),np.sin(an)]);yy,xx=np.mgrid[:H,:W].astype(np.float32);p=cv2.remap(best,xx+n[0].astype(np.float32),yy+n[1].astype(np.float32),1);q=cv2.remap(best,xx-n[0].astype(np.float32),yy-n[1].astype(np.float32),1);r=(best>=p)&(best>=q);z=best[dk<1.5];r&=best>np.quantile(z,.25)*.8;return h,r,np.floor((an%np.pi)/np.pi*NB).astype(int)%NB
with ThreadPoolExecutor(12) as ex:R=list(ex.map(one,HG.tolist()))
K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
def votes(eps,shift=None):
    V=np.zeros((NB,H,W),np.float32)
    for e in eps:
        v=np.zeros((NB,H,W),np.float32);fr=[x for x,k in zip(R,ep) if k==e]
        for _,r,b in fr:
            for q in range(NB):
                m=(r&((b==q)|(b==(q+1)%NB)|(b==(q-1)%NB))).astype(np.uint8)
                if m.any():v[q]+=cv2.dilate(m,K)
        v=(v>=.5*len(fr)).astype(np.float32)
        if shift is not None:v=np.roll(v,shift[e],(1,2))
        V+=v
    return V/len(eps)
g=np.random.default_rng(0);p=g.permutation(ne);a,b=p[::2],p[1::2];VA,VB=votes(a),votes(b);sh=[tuple(g.integers(8,20,2)*g.choice([-1,1],2)) for _ in range(ne)];NA=votes(a,sh);thr=float(np.quantile(NA.max(0)[dk<25],.999));kn=dk<1
print("openings",ne,"| share of openings with a hair: on the known lashes %.2f, elsewhere near the fan %.2f, control 99.9 %% %.2f"%(np.median(VA.max(0)[kn]),np.median(VA.max(0)[(dk>4)&(dk<25)]),thr))
def pieces(V,VV,far=3.5):
    m=(V.max(0)>=thr);m=m&(dk>far);s=skeletonize(m);l=label(s,connectivity=2);o=[]
    for q in regionprops(l):
        if q.area<14:continue
        yx=q.coords;e=yx-yx.mean(0);d=np.linalg.svd(e,full_matrices=False)[2][0];y=yx[np.argsort(e@d)];o.append((y[:,::-1]+lo,float(V.max(0)[yx[:,0],yx[:,1]].mean()),float(cv2.dilate(VV.max(0),K)[yx[:,0],yx[:,1]].mean())))
    return o
PA=pieces(VA,VB);PN=pieces(NA,VB);ok=[q for q in PA if q[2]>=thr];hit=lambda P:np.mean([(cv2.dilate(P.max(0),K)[(c[:,1]-lo[1]).round().astype(int),(c[:,0]-lo[0]).round().astype(int)]>=thr).mean()>=.6 for c in C])
print("known lashes found again by this search: half 1 %.2f, half 2 %.2f"%(hit(VA),hit(VB)));print("NEW pieces from half 1: %d, also in half 2: %d, total length %d px | control (scrambled) pieces: %d"%(len(PA),len(ok),sum(len(q[0]) for q in ok),len(PN)))
for i,q in enumerate(ok):print("  n%d length %d from (%d,%d) to (%d,%d) in %.0f %% / %.0f %% of openings"%(i,len(q[0]),*q[0][0],*q[0][-1],100*q[1],100*q[2]))
pickle.dump(dict(new=ok,V=(VA+VB)/2,lo=lo,thr=thr),open("detect/lash_missing.pkl","wb"))
cl=pickle.load(open("detect/strand_em.pkl","rb"))["clip"];h=62200 if 62200 in OUT else int(HG[-1]);X=np.concatenate(OUT[h]["X"]);c=np.linalg.lstsq(np.c_[A,np.ones(len(A))],X,rcond=None)[0];I=cv2.createCLAHE(3,(6,6)).apply(cv2.imread(f"fresh2/{h}.png",0));x0,y0=(X.min(0)-40).astype(int).clip(0);Z=2.6;B=cv2.cvtColor(cv2.resize(I[y0:y0+400,x0:x0+560],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);O=B.copy()
dr=lambda x,col,t:cv2.polylines(O,[((x-[x0,y0])*Z*8).round().astype(np.int32)],False,col,t,cv2.LINE_AA,3)
for x in OUT[h]["X"]:dr(np.asarray(x),(200,170,60),1)
from scipy.ndimage import gaussian_filter1d as gf
for i,q in enumerate(ok):x=gf(q[0].astype(float),3,axis=0,mode="nearest");x=np.c_[x,np.ones(len(x))]@c;dr(x,(60,230,255),1);cv2.putText(O,"n%d"%i,tuple(int(v) for v in (x[len(x)//2]-[x0,y0])*Z+[5,0]),0,.45,(60,230,255),1,cv2.LINE_AA)
cv2.imwrite("nets/lash_missing.png",np.vstack([B,O]))
