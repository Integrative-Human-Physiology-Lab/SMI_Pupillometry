# Shadow stripes on the white as lines, per lid position (mean of a few frames; the eye hardly moves inside a block). Lash pixels masked. -> detect/stripes.json
import sys,json,warnings;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"];warnings.filterwarnings("ignore")
import numpy as np,cv2
from linegraph import ridge
from skimage.morphology import skeletonize,remove_small_objects
from skimage.filters import apply_hysteresis_threshold as hyst
HR=json.load(open("detect/hairs.json"));P={"low":[42614,42615,42616,42617,42618,42619],"high":[42622,42623,42624,42625]};O={};W=[]
for n,F in P.items():
    A=np.median([np.minimum(cv2.imread(f"f/{f}.png",0),190).astype(np.float32) for f in F],0);m=np.zeros(A.shape,np.uint8)
    for f in F:
        for h in "ABCDEF":cv2.polylines(m,[(np.array(HR[str(f)][h][3 if h!="F" else 1])-[900,0]).astype(np.int32)],False,1,17)
    ks=np.vstack([np.array(HR[str(F[1])][h][3 if h!="F" else 1]) for h in "ABCDEF"])-[900,0];o=np.argsort(ks[:,0]);ex=np.arange(960);env=np.array([ks[(np.abs(ks[:,0]-x)<8),1].max() if (np.abs(ks[:,0]-x)<8).any() else np.nan for x in ex]);j=np.where(~np.isnan(env))[0];left=ks[:,1].min();env=np.interp(ex,j,env[j]);env[:j[0]]=np.linspace(left-60,left+25,j[0]) if j[0] else 0
    g=np.log(np.clip(cv2.GaussianBlur(A,(0,0),1.5),15,190));bl=cv2.GaussianBlur(g,(0,0),18);H=(bl-g);yy=np.arange(1080)[:,None]
    ok=(m==0)&(yy>env[None]+6)&(yy<760)&(ex[None]>300)&(ex[None]<700)&(cv2.dilate((A>165).astype(np.uint8),np.ones((9,9)))==0)
    R=0
    for s in(3,4.5,6.5):
        b=cv2.GaussianBlur(g*100,(0,0),s);xx=cv2.Sobel(b,5,2,0);yy2=cv2.Sobel(b,5,0,2);xy=cv2.Sobel(b,5,1,1);R=np.maximum(R,s*s*np.clip((xx+yy2)/2+np.sqrt(((xx-yy2)/2)**2+xy**2),0,None))
    R=R*ok;t=np.percentile(R[ok],[86,95]);sk=skeletonize(remove_small_objects(hyst(R,t[0],t[1]),90));pts=np.argwhere(sk)[:,::-1]
    O[n]=dict(pts=pts.tolist(),r=[round(float(R[y,x]),2) for x,y in pts]);x0,x1,y0,y1=290,790,380,780
    c=cv2.cvtColor(np.clip(128-H*700,0,255).astype(np.uint8),8);d=c.copy();d[~ok]=d[~ok]//3
    for x,y in pts:cv2.circle(d,(int(x),int(y)),1,(0,230,255),-1)
    for h in "ABCDEF":cv2.polylines(d,[(np.array(HR[str(F[1])][h][3 if h!="F" else 1])-[900,0]).astype(np.int32)],False,(255,120,255),1,16)
    for q in(c,d):
        for x in range(300,790,50):cv2.putText(q,str(x),(x,y0+10),0,.33,(0,0,255),1)
        for y in range(400,780,50):cv2.putText(q,str(y),(x0,y),0,.33,(0,0,255),1)
    W.append(np.hstack([c[y0:y1,x0:x1],d[y0:y1,x0:x1]]));np.savez_compressed(f"detect/stripe_{n}.npz",H=H.astype(np.float32),ok=ok,R=R.astype(np.float32),A=A)
json.dump(O,open("detect/stripes.json","w"));cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(W),None,fx=2,fy=2,interpolation=2))
