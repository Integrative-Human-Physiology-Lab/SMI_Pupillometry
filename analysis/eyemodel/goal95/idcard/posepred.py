"""lash on the prediction alone, from existing results only: rig camera + eye centre (mark5/geom.json, detect/rigid.py lift/proj), lid turns about the eye centre + small slide (closure/RESULTS.md, open3d/bothlid 2026-12-26), lashes stiff, standing off the eye root .5 mm rising .6 mm per mm (tips 3-5 mm, 12-26 fits).
pose of a frame comes ONLY from its lid line (blink + lid following the eye are both in it). lashes of the frame are not looked at."""
import lash_strip as S,numpy as np,pickle,io,contextlib
K=S.K
with contextlib.redirect_stdout(io.StringIO()):
    from rigid import lift,proj,T,R_
from scipy.optimize import least_squares as LS
from scipy.spatial.transform import Rotation as Ro
LOW={0:30,1:21,2:49,4:35};FF={c:[f for q,f in S.FR if q==c] for c in LOW};HR=1.36      # lid skin above the 12 mm eye
line=lambda f:K.base(f)[0]
def pose(f0,f1,sl=.7,z0=None):          # turn (up-down, roll) + slide so the lid line of f0 lands on the lid line of f1
    A=line(f0)[20:770:15];L=line(f1);X,_=lift(A,np.full(len(A),HR));sx=np.polyfit(np.arange(787),L[:,1],1)
    def P(z):return proj((X-T)@Ro.from_rotvec([z[0],0,z[1]]).as_matrix().T+T+z[2:5])
    def r(z):p=P(z);y=np.where((p[:,0]>=0)&(p[:,0]<=786),np.interp(p[:,0],L[:,0],L[:,1]),np.polyval(sx,p[:,0]));return np.r_[(p[:,1]-y)/3,z[2:5]/(sl/2)*12,z[1]*20]
    b=min((LS(r,np.r_[a,0,0,0,0],loss="soft_l1",bounds=([-.25,-.6,-3,-3,-3],[1.,.6,3,3,3])) for a in(0,.2,.4,.6)),key=lambda o:o.cost);return b.x,float(np.median(np.abs(r(b.x)[:len(A)]))*3)
def turn(X,z):return proj((X-T)@Ro.from_rotvec([z[0],0,z[1]]).as_matrix().T+T+z[2:5])
def carry(Q,z,f0,f1,h0=.5,k=.6):   # the turn gives direction, foreshortening, sideways place; the measured lid line gives the height of the root
    A=line(f0);B=line(f1);o=[]
    for p in Q:
        s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]/57.4;X,_=lift(p,h0+k*s);r=lift(np.array([[p[0,0],np.interp(p[0,0],A[:,0],A[:,1])]]),np.array([HR]))[0];q=turn(r,z)[0];o.append(turn(X,z)+[0,np.interp(q[0],B[:,0],B[:,1])-q[1]])
    return np.array(o)
SH=(-36,-28,-20,20,28,36)
if __name__=="__main__":
    N=["1","2-3","4-6","7-10","11+"];O={};BP={q[0]:q[3] for q in pickle.load(open(K.OUT+"band.pkl","rb")) if q[2]};PZ={}
    for c,t in LOW.items():
        F=FF[c];f0=F[t];Q=[K.toxy(f0,q) for q in BP[c][f0][0]];li=[]
        for f in F:
            z,e=pose(f0,f);PZ[f]=z;li.append((np.degrees(z[0]),np.linalg.norm(z[2:5]),e))
            for nm,G in(("turn + slide, lashes stand off",carry(Q,z,f0,f)),("same, lashes lying flat on the eye",carry(Q,z,f0,f,.01,0.)),("lashes just ride the lid line",None),("SEARCH in the picture",None)):
                if nm[0]=="l":U=[K.touv(f0,q) for q in Q]
                elif nm[0]=="S":U=BP[c][f][0]
                else:U=[K.touv(f,q) for q in G];O.setdefault("xy",{}).setdefault(nm,{}).setdefault(c,{})[f]=G
                i=F.index(f);d=abs(i-t);b=0 if d<=1 else 1 if d<=3 else 2 if d<=6 else 3 if d<=10 else 4
                if d:O.setdefault(nm,{}).setdefault(b,{}).setdefault(c,[]).append((S.online(f,U).mean(),np.mean([S.online(f,U,s).mean() for s in SH])))
        li=np.array(li);print("clip %d: turn from the lowest lid %.0f to %.0f deg, slide up to %.1f mm, lid line matched to %.1f px (worst %.1f)"%(c+1,li[:,0].min(),li[:,0].max(),li[:,1].max(),np.median(li[:,2]),li[:,2].max()),flush=True)
    for nm in("turn + slide, lashes stand off","same, lashes lying flat on the eye","lashes just ride the lid line","SEARCH in the picture"):print("%-36s"%nm," | ".join("%s: %.2f (%.2f)"%(N[b],*np.mean([np.mean(v,0) for v in O[nm][b].values()],0)) for b in sorted(O[nm])))
    pickle.dump(dict(xy=O["xy"],pose=PZ),open(K.OUT+"posepred.pkl","wb"));print("POSEDONE")
