import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import open3d as M
from open3d import *
base=dict(M.O);allpx=lambda X,mo:{a:round(float(np.mean([err(X,mo,f,a) for f in FR])),2) for a in A}
def rep(l,**k):
    r=fit(h=(1.5,2.5),**k);print(l,"cost %.0f"%r[2],allpx(r[0],r[1]),"13-17 only",{a:round(float(np.mean([err(r[0],r[1],f,a) for f in range(13,18)])),2) for a in A},"largest slide %.1f mm"%max(np.linalg.norm(r[1](f)[3:]) for f in FM),flush=True)
rep("real            ");rep("on the eye      ",eye=True)
for f in range(13,18):M.O[f,"71"],M.O[f,"72"]=base[f,"72"],base[f,"71"]
rep("71 and 72 swapped");M.O.update(base)
for f in range(12,18):
    for a in A:q=base[f,a].copy();c=np.vstack([base[f,b] for b in A])[:,0].mean();q[:,0]=2*c-q[:,0];M.O[f,a]=q
rep("13-17 mirrored   ");M.O.update(base)
for f in range(13,18):q=base[f,"66"].copy();i=int(q[:,1].argmax());q[i:,1]=2*q[i,1]-q[i:,1];M.O[f,"66"]=q
rep("tip bent down    ");M.O.update(base)
S={"3D":[],"eye":[],"flat":[]}
for f in(12,13,15,17):
    for a in A:
        r=fit(hide={(f,a)},h=(1.5,2.5));e=err(r[0],r[1],f,a);r2=fit(hide={(f,a)},h=(1.5,2.5),eye=True);e2=err(r2[0],r2[1],f,a);fl=[]
        for g in(f-1,f+1):
            if g not in FR:continue
            c=O[g,"66"].mean(0);mv=lambda m,q:q+m[:2]*10+((q-c)/100)@np.reshape(m[2:],(2,2)).T;L_=[b for b in A if b!=a]
            s=LS(lambda m:np.concatenate([d2c(O[f,b][::2],mv(m,O[g,b])).ravel() for b in L_]+[.05*m[2:]]),np.r_[(O[f,"66"].mean(0)-c)/10 if a!="66" else np.zeros(2),0,0,0,0],loss="soft_l1",f_scale=3);fl.append(float(np.hypot(*d2c(O[f,a],mv(s.x,O[g,a])).T).mean()))
        S["3D"].append(e);S["eye"].append(e2);S["flat"].append(np.mean(fl));print("frame",f,"hidden",a,"3D %.1f | on the eye %.1f | flat from the neighbour frames"%(e,e2),np.round(fl,1).tolist(),flush=True)
print("mean",{k:round(float(np.mean(v_)),1) for k,v_ in S.items()},"median",{k:round(float(np.median(v_)),1) for k,v_ in S.items()})
