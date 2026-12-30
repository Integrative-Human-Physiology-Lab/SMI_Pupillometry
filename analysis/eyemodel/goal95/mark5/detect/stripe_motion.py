# Do the dark stripes on the white move with the lashes or stay on the eye? Masked patch matching between frames, no light or height model.
import sys,warnings;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect");warnings.filterwarnings("ignore")
from shadow2 import *
FR=[str(f) for f in range(42612,42627)]
for f in FR:
    if f not in LN:LN[f]=geo(f)
prep();FH={}
for f in FR:
    I=im(f);h=np.zeros((1080,960),np.float32);o=np.zeros((1080,960),bool);h[I["y0"]:800,240:710]=I["h"];o[I["y0"]:800,240:710]=I["ok"];FH[f]=(h,o)
def match(a,b,cx,cy,w=34,hh=30,R=26,pre=(0,0)):
    ha,oa=FH[a];hb,ob=FH[b];A=ha[cy-hh:cy+hh,cx-w:cx+w];OA=oa[cy-hh:cy+hh,cx-w:cx+w]
    if OA.mean()<.6 or A[OA].std()<.012:return None
    S=np.full((2*R+1,2*R+1),-1.)
    for dy in range(-R,R+1):
        for dx in range(-R,R+1):
            y,x=cy+dy+pre[1],cx+dx+pre[0]
            if y-hh<0 or x-w<0:continue
            B=hb[y-hh:y+hh,x-w:x+w];m=OA&ob[y-hh:y+hh,x-w:x+w]
            if m.mean()<.5:continue
            p,q=A[m]-A[m].mean(),B[m]-B[m].mean();S[dy+R,dx+R]=(p*q).sum()/np.sqrt((p*p).sum()*(q*q).sum()+1e-9)
    j,i=np.unravel_index(S.argmax(),S.shape);T=S.copy();T[max(j-6,0):j+7,max(i-6,0):i+7]=-1;return i-R+pre[0],j-R+pre[1],S.max(),T.max(),(j in(0,2*R) or i in(0,2*R))
def lash(a,b):return np.median(np.vstack([rs(p,20)-rs(q,20) for p,q in zip([np.array(HR[b][h][0]) for h in "ABCDE"],[np.array(HR[a][h][0]) for h in "ABCDE"])]),0)
def rs(q,n):L=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];u=np.linspace(0,L[-1],n);return np.c_[np.interp(u,L,q[:,0]),np.interp(u,L,q[:,1])]
for a,b in(("42615","42618"),("42618","42620"),("42620","42621"),("42619","42621"),("42617","42622"),("42617","42624"),("42622","42625"),("42624","42626")):
    l=lash(a,b);o=[]
    for cy in range(470,780,35):
        for cx in range(290,690,40):
            r=match(a,b,cx,cy)
            if r and r[2]>.55 and r[2]-r[3]>.08 and not r[4]:o.append((cx,cy,*r[:3]))
    o=np.array(o)
    print("%d->%d lashes moved (%.0f,%.0f); stripe patches matched %d"%(int(a)-42608,int(b)-42608,l[0],l[1],len(o)),("moved median (%.1f,%.1f), middle half x %.0f..%.0f y %.0f..%.0f"%(np.median(o[:,2]),np.median(o[:,3]),*np.percentile(o[:,2],[25,75]),*np.percentile(o[:,3],[25,75])) if len(o) else ""),[tuple(int(v) for v in r[:4]) for r in o[:9]])
