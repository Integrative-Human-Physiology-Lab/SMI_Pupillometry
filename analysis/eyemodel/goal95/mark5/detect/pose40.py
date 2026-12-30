# open-eye 3D shape (frames 5-17) placed in frame 40 with the lid pose only (6 numbers); every ordered choice of 3 of the 7 traced lashes. Slide free or penalised.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib,itertools
with contextlib.redirect_stdout(io.StringIO()):from open3d import *
X={a:np.array(v_) for a,v_ in json.load(open("detect/open3d.json"))["X"].items()};D=json.load(open("detect/f40.json"));q={n:rs(np.array(v_),40) for n,v_ in D.items()}
for lab,w in(("slide penalised",4.),("slide nearly free",.5)):
    R=[]
    for c in itertools.combinations(sorted(q),3):
        fn=lambda m:np.concatenate([d2c(q[b][::2],place(X[a],m)).ravel() for a,b in zip(A,c)]+[w*m[3:]]);b=None
        for t in(-.6,-.25,.1):
            s=LS(fn,np.r_[t,0,0,0,0,0],loss="soft_l1",f_scale=3,max_nfev=80);b=s if b is None or s.cost<b.cost else b
        R.append((round(float(np.mean([np.hypot(*d2c(q[k],place(X[a],b.x)).T).mean() for a,k in zip(A,c)])),1),c,round(float(np.degrees(np.linalg.norm(b.x[:3]))),1),round(float(np.linalg.norm(b.x[3:])),1)))
    R.sort();e=[r for r in R if r[1]==("82","85","86")][0];print(lab,"| expected 82,85,86: %s, rank %d of %d | best"%(e,1+R.index(e),len(R)),R[:5])
