# how much slide does frame 40 really need? px against slide limit; and the 3 lines refitted with frame 40 included
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from pose40 import *
import open3d as M
c=("82","85","86");cam=T/np.linalg.norm(T);print("view axis (camera to eye)",cam.round(2).tolist())
for w in(.5,4,10,20,40,100):
    b=None
    for t in(-.6,-.25,.1):
        s=LS(lambda m:np.concatenate([d2c(q[b_][::2],place(X[a],m)).ravel() for a,b_ in zip(A,c)]+[w*m[3:]]),np.r_[t,0,0,0,0,0],loss="soft_l1",f_scale=3,max_nfev=100);b=s if b is None or s.cost<b.cost else b
    m=b.x;print("penalty",w,"px",[round(float(np.hypot(*d2c(q[k],place(X[a],m)).T).mean()),1) for a,k in zip(A,c)],"turn %.1f"%np.degrees(np.linalg.norm(m[:3])),"slide %.1f mm, along the view %.1f"%(np.linalg.norm(m[3:]),m[3:]@cam))
for a,k in zip(A,c):M.O[40,a]=q[k]
M.FR.append(40);M.FM.append(40)
r=fit(h=(1.5,2.5));mo=r[1];print("refit with 40: cost %.0f"%r[2],{a:{f:err(r[0],mo,f,a) for f in(5,8,11,13,16,40)} for a in A},"slide",{f:round(float(np.linalg.norm(mo(f)[3:])),1) for f in(5,8,13,16,40)},"turn 40 %.1f"%np.degrees(np.linalg.norm(mo(40)[:3])),"heights",{a:(np.linalg.norm(r[0][a]-T,axis=1)-12)[[0,25,49]].round(1).tolist() for a in A})
for sw in(("81","85","86"),("83","84","86"),("82","84","85"),("83","85","86"),("81","84","85")):
    for a,k in zip(A,sw):M.O[40,a]=q[k]
    r=fit(h=(1.5,2.5));print("wrong lashes",sw,"cost %.0f"%r[2],"slide in 40 %.1f"%np.linalg.norm(r[1](40)[3:]),flush=True)
