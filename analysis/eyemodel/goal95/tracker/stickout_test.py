"""Do lashes stick out from the lid more than the tracker assumes? rise A = mm off the eyeball per mm of lash seen in the picture (old .35 = lying ~19 deg off the lid; side photos of a real eye: close to straight out, A well above 1).
Turn per mm of drop = 3.8 deg (measured on a real lash, lash_swing.py). Same frames for every A; control = lashes mirrored left-right; also the flat sheet. python run.py tracker/stickout_test.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lidslide_test import *
AS=(0,.35,.7,1.2,2,3.5);K0=3.8
if __name__=="__main__":
    v=EYE-pos;print("camera direction seen from the eye: %.0f deg up, %.0f deg sideways"%(np.degrees(np.arcsin(-v[1]/np.linalg.norm(v))),np.degrees(np.arctan2(-v[0],v[2]))));t0=time.time();rows=[]
    for c,ff in rt.FF.items():
        if c in(4,13):continue
        n=[len(S.C[f]) for f in ff];a=int(np.argmax(n[:18]));fa=ff[a];LA=lashes(fa);P=np.array([p for p,_ in LA]);Pm=mirror(P,fa);L0=lidline(fa);X=[np.array([raise_(p,s,(A,0)) for p,s in LA]) for A in AS];Xm=[np.array([raise_(*dist(p,fa),(A,0)) for p in Pm]) for A in AS]
        for b in range(len(ff)):
            fb=ff[b];mv=abs(S.H[fb]-S.H[fa])
            if b==a or n[b]<8 or mv<15 or(mv<50 and b%3):continue
            dd=tree([rt.res(np.asarray(q["pts"],float),NP) for q in S.C[fb]]);rows.append([c+1,b+1,mv]+[poseK(x,dd,L0,fb,K0)[0] for x in X]+[poseK(x,dd,L0,fb,K0)[0] for x in Xm]+[share(rt.ap(flat(P,dd,fa,fb),P),dd),share(rt.ap(flat(Pm,dd,fa,fb),Pm),dd)])
        print("clip",c+1,sum(r[0]==c+1 for r in rows),"frames %.0f s"%(time.time()-t0),flush=True)
    R=np.array(rows,float);np.savez(os.path.join(os.environ["LASH_DATA"],"stickout_test.npz"),rows=R,AS=AS);print("lid moved      n | "+" ".join("A=%-4s"%k for k in AS)+"| flat || same, mirrored lashes")
    for lo,hi in((15,50),(50,110),(110,999)):
        k=(R[:,2]>=lo)&(R[:,2]<hi)
        if k.any():m=np.nanmean(R[k,3:],0);print("%3d-%3d px %4d | "%(lo,hi,k.sum())+" ".join("%.3f "%x for x in m[:6])+"| %.3f || "%m[12]+" ".join("%.3f"%x for x in m[6:12])+" | %.3f"%m[13])
