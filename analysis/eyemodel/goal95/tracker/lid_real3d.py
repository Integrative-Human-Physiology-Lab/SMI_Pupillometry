"""How real upper lids move in 3D blinks (Multiface tracked meshes, CC BY-NC, 12 people, head frame, mm; y up, z forward).
Per eye: lid patch = points that travel most; per frame the best rigid move of the patch (turn, centre) and what it leaves over.
Usage: python -I lid_real3d.py <MULTIFACE_blink folder>   -> lid_real3d.npz, lid_real3d.png
WARNING: the points picked sit just inside the lid edge (filler surface over the eye): drop and sideways are rough, turn angle and circle fit are NOT valid."""
import sys,glob,os,numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D=sys.argv[1]
def rigid(A,B):
    a,b=A.mean(0),B.mean(0); U,_,Vt=np.linalg.svd((A-a).T@(B-b)); S=np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))]); Q=Vt.T@S@U.T; return Q,b-Q@a
def circ(P): # least-squares circle in (z,y)
    x,y=P[:,0],P[:,1]; c=np.linalg.lstsq(np.c_[2*x,2*y,np.ones(len(x))],x*x+y*y,rcond=None)[0]; r=np.sqrt(c[2]+c[0]**2+c[1]**2); return c[0],c[1],r,np.abs(np.hypot(x-c[0],y-c[1])-r).max()
rows=[]; fig,ax=plt.subplots(3,4,figsize=(16,12)); store={}
for a,d in zip(ax.flat,sorted(glob.glob(D+"/data/*"))):
    who=os.path.basename(d).split("_")[0]; fs=sorted(glob.glob(d+"/**/*.bin",recursive=True)); V=np.array([np.fromfile(p,np.float32).reshape(-1,3) for p in fs])
    for side,sg in (("a",1),("b",-1)):
        box=(V[0][:,0]*sg>12)&(V[0][:,0]*sg<55)&(V[0][:,1]>15)&(V[0][:,1]<65)&(V[0][:,2]>0); I=np.where(box)[0]
        # open frame = where the patch is highest
        t0=V[:,I,1]; i=I[np.argsort(-np.ptp(t0,0))[:15]]; h=V[:,i,1].mean(1); op=np.argsort(-h)[:max(3,len(h)//10)]; O=np.median(V[op],0)
        cl=np.argmin(h); m=np.linalg.norm(V[cl]-O,axis=1); mx=np.sort(m[I])[-5:].mean(); edge=I[m[I]>.85*mx]; lid=I[(m[I]>.5*mx)]
        P=V[:,edge].mean(1); trav=O[edge].mean(0)[1]-P[:,1]; ang=[];res=[]
        for k in range(len(V)):
            Q,t=rigid(O[edge],V[k,edge]); ang.append(np.degrees(np.arctan2(Q[2,1]-Q[1,2],Q[1,1]+Q[2,2]))); res.append(np.sqrt((((O[edge]@Q.T+t)-V[k,edge])**2).sum(1).mean()))
        ang=np.array(ang);res=np.array(res); zc,yc,r,mxr=circ(P[:,[2,1]]); s=trav>2
        slope=np.polyfit(trav[s],ang[s],1) if s.sum()>4 else (np.nan,np.nan)
        rows.append((who,side,len(edge),len(V),trav.max(),O[edge].mean(0)[2]-P[cl,2],P[cl,0]*sg-O[edge].mean(0)[0]*sg,r,mxr,ang[cl],slope[0],np.degrees(trav.max()/12.),res[cl]))
        store[who+side]=np.c_[trav,ang,P,res]
        if sg==1: a.plot(P[:,2],P[:,1],".-",ms=3,lw=.5); a.set_aspect("equal"); a.set_title(f"{who}  lid edge, side view (front = right)")
print("person eye n frames | drop mm  back mm  sideways mm | circle r, worst miss | edge turn deg, deg per mm, (shell on 12mm ball deg) | shape change mm")
for r in rows: print(f"{r[0]:>10} {r[1]} {r[2]:3d} {r[3]:3d} | {r[4]:5.1f} {r[5]:5.1f} {r[6]:5.1f} | {r[7]:6.1f} {r[8]:4.2f} | {r[9]:6.1f} {r[10]:5.2f} ({r[11]:4.0f}) | {r[12]:4.2f}")
M=np.array([r[4:] for r in rows]); print("median",np.nanmedian(M,0).round(2)); 
fig.tight_layout(); fig.savefig(D+"/lid_real3d.png",dpi=60); np.savez(D+"/lid_real3d.npz",**store)
