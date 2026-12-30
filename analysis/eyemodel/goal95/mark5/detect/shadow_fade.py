# Valentin's cue (#161): do shadows A, B, C fade / soften with lid height? area carried with the lid as in AREA=3. strength = spread of the 2-16 px band of log brightness; softness = share of its fine part (2-5 px) in the whole. single frame at each height AND the averages; lashes of the same frames as comparison
import sys,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))];os.environ["AREA"]="3"
import lid_means_fit as L,numpy as np,cv2
from scipy.stats import spearmanr
def band(A,bad,a,b):
    w=(~bad).astype(np.float32);g=np.where(bad,0,np.log(np.nan_to_num(A)+4)).astype(np.float32);B=lambda s:cv2.GaussianBlur(g,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.02);return 100*(B(b)-B(a))
R=[]
for i,f in enumerate(L.FR):
    M=L.M[f];mean=M["mean"].astype(np.float32);nan=~np.isfinite(mean);ok=cv2.resize(L.OK[i].astype(np.uint8),(787,1080),interpolation=cv2.INTER_NEAREST)[:1080,:787]>0
    p=("fresh2/" if f>=56000 else "fresh/")+f"{f}.png";p=p if os.path.exists(p) else f"f/{f}.png";S=cv2.imread(p,0);net=cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787]
    lid=float(L.LD[f]["lid"][500]);yy=np.arange(1080)[:,None];la=(net>150)&(yy>lid)&(yy<lid+200)&~nan;bad=nan|(cv2.dilate((net>45).astype(np.uint8),np.ones((15,15)))>0);r=[f,lid,M["n"],int(ok.sum())]
    for A in(mean,None if S is None else S[:,:787].astype(np.float32)):
        if A is None:r+=[np.nan]*4;continue
        c=band(A,bad,2,16)[ok];fi=band(A,bad,2,5)[ok];r+=[c.std(),fi.std()/c.std(),np.log(np.nan_to_num(A)+4)[ok].mean(),-np.median(band(A,nan,1,16)[la])*-1 if la.sum()>50 else np.nan]
    R.append(r)
R=np.array(R,float);np.set_printoptions(suppress=True,linewidth=200,precision=2)
print("frame, lid row (larger = more closed), n averaged, area | AVERAGE: strength, fine share, brightness, lash darkness | SINGLE: same");print(R)
for n,c in(("average strength",4),("average fine share",5),("average lash darkness",7),("single strength",8),("single fine share",9),("single lash darkness",11)):
    k=np.isfinite(R[:,c]);print("%-24s against lid row: r %.2f p %.3f (n %d) | against area r %.2f"%(n,*spearmanr(R[k,1],R[k,c]),k.sum(),spearmanr(R[k,3],R[k,c])[0]))
