# shape of the front of the white in the Meta whole-eye scans against the model eye (12 mm ball + cornea 7.89 at 5.96): one scan per person
import numpy as np,glob,os
from multiprocessing import Pool
R="D:/Komisaruk_Lab/Iris Study/EYE_ANATOMY_REFERENCE/RL_WholeEye_OCT_Meta/point_clouds/"
def sph(P):A=np.c_[2*P,np.ones(len(P))];x=np.linalg.lstsq(A,(P*P).sum(1),rcond=None)[0];return x[:3],np.sqrt(x[3]+x[:3]@x[:3])
RR=np.arange(5.5,11.01,.5)
def one(f):   # labels: 3 cornea front, 6 white (headrig_py/scan_eye_build.py); z grows towards the viewer
    a=np.load(f,allow_pickle=False);F=a[a[:,3]==3][:,:3];S=a[a[:,3]==6][:,:3]
    try:
        ax=np.array([0,0,1.]);c,r=sph(F)
        for _ in range(6):
            u=np.cross(ax,[0,1,0]);u/=np.linalg.norm(u);v=np.cross(ax,u);c,r=sph(F[np.linalg.norm((F-c)-((F-c)@ax)[:,None]*ax,axis=1)<4.]);q=S-c;x,y=q@u,q@v;t=np.arctan2(y,x);rad=np.hypot(x,y);E=[]
            for k in range(36):
                m=np.floor((t+np.pi)/(2*np.pi/36)).astype(int)%36==k
                if m.sum()>15:E.append(q[m][np.argsort(rad[m])[:8]].mean(0))
            E=np.array(E);cen=E.mean(0);w=np.linalg.svd(E-cen)[2][2];w=w*np.sign(w@ax);ax=w if w@np.array([0,0,1.])>.8 else ax
        u=np.cross(ax,[0,1,0]);u/=np.linalg.norm(u);v=np.cross(ax,u);apd=r
        L0=cen-(cen@ax)*ax;q=S-c-L0;h=q@ax;x,y=q@u,q@v;rad=np.hypot(x,y);t=np.arctan2(y,x);lim=np.median(np.hypot((E-L0)@u,(E-L0)@v));D=np.full((4,len(RR)),np.nan)
        for s_ in range(4):
            m=np.cos(t-s_*np.pi/2)>.7071
            for j,R0 in enumerate(RR):
                g=m&(abs(rad-R0)<.25)
                if g.sum()>25:D[s_,j]=apd-np.median(h[g])
        cs,rs_=sph(S);return dict(rc=r,lim=lim,D=D,rs=rs_,cs=apd-(cs-c)@ax)
    except Exception as e:return dict(err=repr(e))
if __name__=="__main__":
    F=sorted(glob.glob(R+"*.npy"));S={}
    for f in F:S.setdefault(os.path.basename(f)[:12],[]).append(f)
    J=[f for v in S.values() for f in v[:3]]
    with Pool(12) as p:O=p.map(one,J,chunksize=4)
    ok=[o for o in O if "rc" in o and 7<o["rc"]<8.8 and 4.5<o["lim"]<7.2];print("people",len(S),"scans",len(O),"usable",len(ok),"errors",sum("err" in o for o in O))
    q=lambda x:np.nanpercentile(x,[10,50,90]).round(2);print("cornea radius",q([o["rc"] for o in ok]),"limbus radius",q([o["lim"] for o in ok]),"| ball through the front white: radius",q([o["rs"] for o in ok]),"centre behind apex",q([o["cs"] for o in ok]))
    D=np.stack([o["D"] for o in ok]);M=13.85-np.sqrt(144-RR**2);print("distance from axis mm:",RR.tolist());print("model depth below the corneal apex:",M.round(2).tolist())
    for nm,d in(("all sides",D),("+u",D[:,0]),("+v",D[:,1]),("-u",D[:,2]),("-v",D[:,3])):d=d.reshape(-1,len(RR));n=np.isfinite(d).sum(0);print(nm,"scan minus model, mm (+ = real white lies deeper):",[round(float(x),2) if k>40 else None for x,k in zip(np.nanmedian(d,0)-M,n)],"| spread 10-90:",[round(float(x),2) if k>40 else None for x,k in zip(np.nanpercentile(d,90,0)-np.nanpercentile(d,10,0),n)])
    np.savez("detect/meta_white.npz",RR=RR,D=D,M=M,rc=[o["rc"] for o in ok],lim=[o["lim"] for o in ok],rs=[o["rs"] for o in ok],cs=[o["cs"] for o in ok])
