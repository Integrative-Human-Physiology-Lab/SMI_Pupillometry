# worked numbers: 4x4 H.264 blocks at QP 24 (step 10) for a faint lash; then MC2 (darkness by place in the 4-px grid) and MC7 (by place in the 60-frame cycle) on the real lashes
import numpy as np,pickle,cv2,os
from scipy.fft import dctn,idctn
from scipy.ndimage import map_coordinates as mc
q=10.;yy,xx=np.mgrid[:16,:16];L=lambda x0,g,s=1.5:-g*np.exp(-.5*((xx-x0-.35*(yy-8))/s)**2)/np.sqrt(1)
def code(R,dz):   # stored numbers of a 16x16 patch, 16 blocks
    Z=np.zeros_like(R);n=0
    for a in range(0,16,4):
        for b in range(0,16,4):c=dctn(R[a:a+4,b:b+4],norm="ortho");k=np.sign(c)*np.floor(np.abs(c)/q+dz);n+=(k!=0).sum();Z[a:a+4,b:b+4]=idctn(k*q,norm="ortho")
    return Z,n
c=dctn(L(8,5)[4:8,4:8],norm="ortho");print("lash 5 grey, one block, 16 frequency numbers:\n",np.round(c,1),"\n stored (step 10, rounding 1/3):\n",(np.sign(c)*np.floor(np.abs(c)/q+1/3)).astype(int))
for g in(3,5,8,15):
    r=[]
    for ph in np.arange(0,4,.25):Z,n=code(L(6+ph,g),1/3);r.append((-(Z*L(6+ph,1)).sum()/(L(6+ph,1)**2).sum()*-1,n))
    r=np.array(r);print("new lash, %2d grey: strength kept by place in the grid %.0f-%.0f %% (mean %.0f), stored numbers of 256: %.0f"%(g,*(100*r[:,0]/g)[[r[:,0].argmin(),r[:,0].argmax()]],100*r[:,0].mean()/g,r[:,1].mean()))
print("lash already in the copied picture, then moves: share of the 16 blocks with any stored change")
for g in(5,8,15):
    o=[]
    for d in(.25,.5,.75,1.,1.5,2.):
        b=[]
        for ph in np.arange(0,4,.5):
            R=L(6+ph+d,g)-L(6+ph,g)
            for a in range(0,16,4):
                for e in range(0,16,4):
                    c=np.abs(dctn(R[a:a+4,e:e+4],norm="ortho"));
                    if np.abs(R[a:a+4,e:e+4]).max()>.15*g:b.append((c/q+1/6>=1).any())
        o.append("%.2f px: %.0f %%"%(d,100*np.mean(b)))
    print("  %2d grey:"%g," | ".join(o))
# real lashes
O=pickle.load(open("detect/strand_all.pkl","rb"))["OUT"];V=[]
for f,o in O.items():
    p=("fresh2/" if f>=56000 else "fresh/")+f"{f}.png";p=p if os.path.exists(p) else f"f/{f}.png";I=cv2.imread(p,0)
    if I is None or o["corr"]<.7:continue
    I=I.astype(np.float32)
    for i,x in enumerate(o["X"]):
        x=np.asarray(x,float);t=np.gradient(x,axis=0);t/=np.hypot(*t.T)[:,None];n=np.c_[-t[:,1],t[:,0]];Q=np.arange(-5,5.01,.5);P=x[:,None]+Q[None,:,None]*n[:,None];v=mc(I,[P[...,1],P[...,0]],order=1,mode="nearest");k=np.abs(Q)<=1.5;j=np.where(k,v,1e9).argmin(1);cx=P[np.arange(len(x)),j];d=(v[:,[0,1,-2,-1]].mean(1)-v[np.arange(len(x)),j]);V+=[(f,i,a,cx[a,0],cx[a,1],d[a],abs(n[a,0])) for a in range(0,len(x),3)]
V=np.array(V);key=V[:,1]*1000+V[:,2];u,ix=np.unique(key,return_inverse=True);m=np.bincount(ix,V[:,5])/np.bincount(ix);r=V[:,5]/np.maximum(m[ix],1.5);faint=m[ix]<7;fr=V[:,0].astype(int);uf=np.unique(fr)
def ph(P_,k,lab):
    b=(V[:,3]%P_/P_*4).astype(int)%4;F=np.array([[np.mean(r[k&(fr==f)&(b==j)]) if (k&(fr==f)&(b==j)).sum()>5 else np.nan for j in range(4)] for f in uf]);F=F/np.nanmean(F,1,keepdims=True);print("  %s, grid of %.1f px: darkness by quarter"%(lab,P_),np.round(np.nanmean(F,0),3),"+-",np.round(np.nanstd(F,0).mean()/np.sqrt(len(uf)),3),"| spread %.3f"%np.ptp(np.nanmean(F,0)))
print("REAL darkness against place in the grid (1 = average); points %d, frames %d"%(len(V),len(uf)))
for nm,k in(("faint lashes (< 7 grey)",faint),("dark lashes",~faint)):
    for P_ in(4.,3.3,4.7,5.3):ph(P_,k,nm)
c=(fr-49380)%60;s=np.array([np.mean(r[(fr==f)&faint]) for f in uf]);cf=(uf-49380)%60;print("faint lash darkness by place in the 60-frame cycle:",{f"{a}-{a+9}":(round(float(s[(cf>=a)&(cf<a+10)].mean()),2),int(((cf>=a)&(cf<a+10)).sum())) for a in range(0,60,10)})
