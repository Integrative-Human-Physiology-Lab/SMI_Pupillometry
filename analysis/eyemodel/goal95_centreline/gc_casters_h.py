"""Second caster version: height above the lid as a FREE SCALE lam (0 = lies on the lid/globe shell, 1 = the 7.3 mm length prior).
Every vertex slides along its own camera ray, so the f531 projection is identical for every lam. h = |P|-13.36 mm; h_lam = lam*h where h > 0; the root part below the shell (h < 0) is left as it is, so no lam pushes a strand deeper into the lid.
usage: gc_casters_h.py <casters.npz> <out.npz>"""
import sys, numpy as np
from gc_metric import *
import gc_3d as G
RS=13.36; LAM=np.round(np.arange(0,1.51,.125),3)
def at_scale(P,lam,cam):
    """P (n,m,3) -> (points at scale lam, reached). Near intersection of the ray with the sphere RS+h_lam; if the ray misses it, closest approach and reached=False."""
    r=np.linalg.norm(P,axis=-1); h=r-RS; H=np.minimum(h,0)+lam*np.maximum(h,0); D=P-cam; D=D/np.linalg.norm(D,axis=-1,keepdims=True); b=D@cam; disc=b*b-(cam@cam-(RS+H)**2)
    far=(P*D).sum(-1)>0                                                        # vertex behind the closest approach: keep its own branch
    return cam+D*(-b+np.where(far,1,-1)*np.sqrt(np.maximum(disc,0)))[...,None],disc>=0
if __name__=="__main__":
    a=dict(np.load(sys.argv[1])); P=a["pts_mm"].astype(float); F=G.F; q0,_=F.proj(P); al=[];rc=[];Ls=[]
    for l in LAM:
        Q,ok=at_scale(P,l,G.CAM); q,_=F.proj(Q); e=np.abs(q-q0).max(); step=np.linalg.norm(np.diff(Q,axis=1),axis=-1); L=step.sum(1); al.append(Q);rc.append(ok);Ls.append(L); h=np.linalg.norm(Q,axis=-1)-RS
        print(f"lam {l:5.3f} proj err {e:.1e} px | missed vertices {100*(~ok).mean():.1f} % in {(~ok).any(1).sum()} strands | length mm {np.percentile(L,[10,50,90]).round(2)} | max height {np.percentile(h.max(1),[10,50,90]).round(2)} | largest step {step.max():.2f}")
    i1=int(np.where(LAM==1)[0][0]); print("identity at lam=1, max mm",np.abs(al[i1]-P).max())
    z=np.array(al); dist=np.linalg.norm(z-G.CAM,axis=-1); R=a["radius_mm"][None]*dist/dist[i1]
    a.pop("pts_mm_samples",None); a.pop("depth_sd_mm",None); a.pop("pts_mm"); a.pop("radius_mm"); note=str(a.pop("note"))
    np.savez_compressed(sys.argv[2],height_scale=LAM,pts_mm=z.astype(np.float32),radius_mm=R.astype(np.float32),ray_reached=np.array(rc),length_mm_at_scale=np.array(Ls,np.float32),cam_mm=G.CAM,shell_radius_mm=RS,**a,
     note="AXIS 0 = height_scale lam. lam 0: lies on the 13.36 mm lid shell (flat); lam 1: the 7.3 mm length prior of the base caster file; >1 taller. h_lam = lam*h for h > 0, root part below the shell unchanged, along the camera ray: the f531 projection is the same for all lam, so f531 lash positions cannot choose lam; only shadows, defocus or other poses can. LENGTH CHANGES WITH lam (length_mm_at_scale). ray_reached False: the ray never gets that low, vertex put at closest approach. In between: interpolate linearly in lam or call gc_casters_h.at_scale. Base file note (depth statements there refer to lam 1): "+note)
