"""Can the SAME three stiff 3D lashes explain the trident after the blink (frame 36) and before it (frame 8)? Uses the rig camera; lid motion = turn about the eye centre (mostly the horizontal axis) + small shift.
Depth along each lash is free (3 numbers) but tied to the depth its blur gave. Lower = better; px = distance to the lines traced before the blink."""
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox","C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2"]
from lineup import *
import mc2_scene as SC
from scipy.optimize import least_squares as LS
from scipy.spatial.transform import Rotation as Ro
cam=SC.Scene().cam;OFF=665;A=json.load(open("detect/trident.json"));E=json.load(open("detect/before_ext.json"))["42616"];B=json.load(open("toolbox/test_before.json"))["42616"]
sub=lambda q:np.array(q)-[900,0]
BF=[rs(sub(B["68"]),40),rs(sub(E["71"]),60),rs(sub(E["72"]),60)]
def lift(p,z):sx=SC.W-1-(p[:,0]+OFF);sy=SC.H-p[:,1];return cam.pos+z[:,None]*(cam.fwd+((sx-SC.W/2)/cam.F)[:,None]*cam.rt+((sy-SC.H/2)/cam.F)[:,None]*cam.up)
def proj(P):p,z=cam.proj(P);return p-[OFF,0]
def curve(q,run,L,a,b,d,n=36):          # traced lash + its carried-on part, as in run_long
    h=rs(sub(A[str(42608+n)][q]),60)[:57];s=h[-1]-h[-14];th=np.arctan2(s[1],s[0]);L=L if run else d+2;v=np.linspace(0,1,27)[1:];t=th+a+b*v*L/60;return rs(np.vstack([h,h[-1]+np.cumsum(np.c_[np.cos(t),np.sin(t)]*L/26,0)]),60)
D36=(69.,52.,59.)
def dist(P,Q):return P-Q[np.hypot(*(P[:,None]-Q[None]).transpose(2,0,1)).argmin(1)]
def solve(run,L,a,b,z,sz=1.5,names=("18","?","19"),starts=(-25,-10,10,25)):
    C=[curve(q,run[i],L[i],a[i],b[i],D36[i]) for i,q in enumerate(names)];u=np.linspace(0,1,60);z=np.array(z);best=None
    def model(x):
        R=Ro.from_rotvec(np.radians(x[:3])).as_matrix();o=[]
        for i,c in enumerate(C):zz=z[i,0]*(1-u)+z[i,1]*u+x[6+3*i]+x[7+3*i]*(2*u-1)+x[8+3*i]*(1-(2*u-1)**2);o.append(proj(lift(c,zz)@R.T+x[3:6]))
        return o
    def res(x):
        o=model(x);r=[]
        for i,p in enumerate(o):
            pp=rs(p,240);r.append(np.hypot(*dist(BF[i],pp).T)/2.5)
            if i:r.append(np.minimum(np.hypot(*dist(rs(p,30)[6:],rs(BF[i],240)).T),40)/6)      # the hair must also stop where the line stops (soft: glare there)
        return np.concatenate([*r,(x[1:3])/6,x[3:6]/.5,x[6:]/sz])
    for s in starts:
        f=LS(res,np.r_[s,np.zeros(14)],loss="soft_l1",x_scale=np.r_[5,5,5,.3*np.ones(3),np.ones(9)],max_nfev=80)
        if best is None or f.cost<best.cost:best=f
    o=model(best.x);return best.cost,[round(float(np.hypot(*dist(BF[i],rs(p,240)).T).mean()),1) for i,p in enumerate(o)],best.x,o
if __name__=="__main__":
    J={**json.load(open("detect/long.json")),**json.load(open("detect/long2.json"))}
    for nm,h in J.items():
        only=nm.startswith("only");run=[not nm.startswith("stops") and (not only or nm.split()[1]==q) for q in("18","?","19")];c,px,x,_=solve(run,h["L"],h["a"],h["b"],h["z"][-3:]);print("%-42s misfit %.1f, px to the lines before the blink 68/71/72 %s, lid turn %s deg, shift %s mm, depth change max %.1f mm"%(nm,c,px,x[:3].round(1),x[3:6].round(2),abs(x[6:]).max()),flush=True)
