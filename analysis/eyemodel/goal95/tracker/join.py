"""join inventory pieces into longer lashes. rule from geometry only (one piece's lower end runs into the other's upper end), decided in half the blinks.
checks: does the same pair fit in the other blinks; is the GAP dark in the picture (never used for the rule), against the gap pushed 14 px aside and against near pairs that fail the rule."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle,cv2,json,itertools
from scipy.ndimage import map_coordinates as MC
T_=S.K.G95+"tracker/";I=pickle.load(open(T_+"inventory.pkl","rb"));TT={c:{t["id"]:t for t in L} for c,L in I["TT"].items()};G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));E=json.load(open(T_+"eye_labels.json"));bad=set(E["eyeball"]+E["lid_edge"]);IM={}
def im(f):
    if f not in IM:IM[f]=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1)
    return IM[f]
def dk(f,p,q,push=0):
    d=(q-p)/(np.hypot(*(q-p))+1e-9);n=np.array([-d[1],d[0]]);w=np.arange(-12,13)+push;P=np.linspace(p,q,12)[1:-1,None]+w[None,:,None]*n;v=MC(im(f),[P[...,1],P[...,0]],order=1,mode="nearest").mean(0);return max(min(v[k-6:k-3].mean(),v[k+4:k+7].mean())-v[k-1:k+2].mean() for k in range(8,17))
def down(q):q=rt.res(np.asarray(q,float),24);return q if q[-1,1]>=q[0,1] else q[::-1]
def fit(a,b):          # a above, b below: gap length, worst angle between the two end directions and the gap, sideways miss
    p,q=a[-1],b[0];g=q-p;L=np.hypot(*g);u=a[-1]-a[-9];v=b[8]-b[0];ang=lambda s,t:np.arccos(np.clip((s@t)/(np.hypot(*s)*np.hypot(*t)+1e-9),-1,1));side=abs(u[0]*g[1]-u[1]*g[0])/np.hypot(*u);return L,ang(u,v),(u@g)/np.hypot(*u),side
rows={}
for i,j in itertools.permutations(range(len(G)),2):
    if i+1 in bad or j+1 in bad:continue
    for c in set(G[i])&set(G[j]):
        A,B=TT[c][G[i][c]],TT[c][G[j][c]];F=[f for f in set(A["seen"])&set(B["seen"]) if f in A["h"] and f in B["h"]]
        if not F:continue
        r=[]
        for f in sorted(F,key=lambda f:S.H[f])[:5]:a,b=down(A["h"][f]),down(B["h"][f]);r.append((*fit(a,b),f,a[-1],b[0]))
        m=np.median([x[:4] for x in r],0)
        if m[0]<70:rows.setdefault((i,j),{})[c]=(m,r[0])
ok=lambda m:4<m[0]<60 and m[1]<.35 and m[2]>0 and m[3]<max(4,.2*m[0])
near=lambda m:4<m[0]<60 and m[2]>0
rng=np.random.default_rng(3);H=[];K0=[];cs=sorted(TT)
for _ in range(50):
    h=set(rng.permutation(cs)[:len(cs)//2])
    for k,v in rows.items():
        a=[ok(m) for c,(m,_) in v.items() if c in h];b=[ok(m) for c,(m,_) in v.items() if c not in h];n=[near(m) for c,(m,_) in v.items() if c in h]
        if a and b:
            if np.mean(a)>=.5:H.append(np.mean(b))
            elif n and np.mean(n)>=.5:K0.append(np.mean(b))
print("near pairs seen together",len(rows),"| rule holds in the other blinks: joined pairs %.2f (%d), near but refused %.2f (%d)"%(np.mean(H),len(H),np.mean(K0),len(K0)))
J=[k for k,v in rows.items() if len(v)>=2 and np.mean([ok(m) for m,_ in v.values()])>=.5];Z=[k for k,v in rows.items() if len(v)>=2 and k not in J and np.mean([near(m) for m,_ in v.values()])>=.5]
def gaps(L):return np.array([np.mean([[dk(x[4],x[5],x[6]),dk(x[4],x[5],x[6],14),dk(x[4],x[5],x[6],-14)] for m,x in rows[k].values()],0) for k in L])
for n,L in(("joined",J),("near but refused",Z)):
    if L:g=gaps(L);print("%s: %d pairs, gap darkness %.1f, pushed aside %.1f; gap darker than both sides in %.2f"%(n,len(L),np.median(g[:,0]),np.median(g[:,1:]),(g[:,0]>g[:,1:].max(1)).mean()))
print([(i+1,j+1,len(rows[i,j])) for i,j in J]);O=[]
for i,j in J[:24]:
    c=next(iter(rows[i,j]));m,x=rows[i,j][c];f=x[4];a,b=down(TT[c][G[i][c]]["h"][f]),down(TT[c][G[j][c]]["h"][f]);o=((x[5]+x[6])/2).round().astype(int);W=75;p=cv2.copyMakeBorder(cv2.imread(f"f/{f}.png",0),W,W,W,W,cv2.BORDER_REPLICATE)[o[1]:o[1]+150,o[0]:o[0]+150].astype(np.float32);lo,hi=np.percentile(p,[1,97]);p=cv2.cvtColor(cv2.resize(np.uint8(np.clip((p-lo)/(hi-lo+1e-6),0,1)*255),(225,225),interpolation=cv2.INTER_CUBIC),8);q=p.copy()
    for l,col in((a,(0,220,255)),(b,(255,160,60)),(np.array([x[5],x[6]]),(80,80,255))):cv2.polylines(q,[np.int32((l-o+W+.5)*1.5)],False,col,1,cv2.LINE_AA)
    cv2.putText(p,"%d+%d"%(i+1,j+1),(4,22),0,.7,(0,0,0),4);cv2.putText(p,"%d+%d"%(i+1,j+1),(4,22),0,.7,(90,255,90),2);O.append(cv2.copyMakeBorder(np.hstack([p,q]),2,2,2,6,cv2.BORDER_CONSTANT,value=(60,60,60)))
if O:O+=[np.zeros_like(O[0])]*(-len(O)%4);cv2.imwrite(T_+"join.png",np.vstack([np.hstack(O[r:r+4]) for r in range(0,len(O),4)]))
pickle.dump([(i+1,j+1) for i,j in J],open(T_+"join.pkl","wb"))
