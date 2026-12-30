# idea 146: how does each piece of lash drift against its neighbours while the lid moves? drift per 100 px of lid movement, measured on two separate sets of frames (alternating blocks of 4); smooth part (whole fringe turning) taken off; what is left between neighbours = depth / tilt / separate hairs
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from newtest2 import *
import newtest2 as NTT
def go(name):
    d=NTT.DN[name];new=name[0]=="n";fr=d["fr"];U=d["U"];pic=lambda f:NT.hp(cv2.imread(("new2/f/%d.png" if new else "f/%d.png")%f,0)[:,:787]);i0=fr.index(d["f0"]) if d["f0"] in fr else int(np.hypot(*U.T).argmin());I0=pic(fr[i0]);n=cv2.resize(d["n"][i0],(787,1080));n=cv2.GaussianBlur(n,(0,0),1.5)
    ys,xs=np.nonzero((n>.35)&(n>=cv2.dilate(n,np.ones((1,7)))-1e-6));o=np.argsort(-n[ys,xs]);P=[]
    for j in o:
        p=(xs[j],ys[j])
        if 40<p[0]<745 and 60<p[1]<1000 and all((p[0]-q[0])**2+(p[1]-q[1])**2>13**2 for q in P):P.append(p)
    P=np.array(P,float);h=13;R=np.full((len(fr),len(P),2),np.nan)
    for t,f in enumerate(fr):
        if t==i0:R[t]=0;continue
        I=pic(f);u=np.round(U[t]-U[i0]).astype(int)
        for k,(x,y) in enumerate(P.astype(int)):
            a,b=y+u[1],x+u[0];w=12
            if a-h-w<0 or a+h+w+1>1080 or b-h-w<0 or b+h+w+1>787:continue
            r=cv2.matchTemplate(I[a-h-w:a+h+w+1,b-h-w:b+h+w+1],I0[y-h:y+h+1,x-h:x+h+1],cv2.TM_CCOEFF_NORMED);_,v,_,q=cv2.minMaxLoc(r)
            if v>.6 and 0<q[0]<2*w and 0<q[1]<2*w:R[t,k]=q[0]-w,q[1]-w
    V=(U-U[i0])[:,1]/100;bl=(np.arange(len(fr))//4)%2
    def slope(ix):
        S=np.full((len(P),2),np.nan)
        for k in range(len(P)):
            g=np.isfinite(R[ix,k,0])
            if g.sum()>=6 and np.ptp(V[ix][g])>.25:A=np.c_[V[ix][g],np.ones(g.sum())];S[k]=np.linalg.lstsq(A,R[ix,k][g],rcond=None)[0][0]
        return S
    a,b=slope(np.flatnonzero(bl==0)),slope(np.flatnonzero(bl==1));g=np.isfinite(a[:,0])&np.isfinite(b[:,0])
    if g.sum()<25:return name,int(g.sum()),None
    q=(P[g]-P[g].mean(0))/100;B=np.c_[np.ones(len(q)),q,q[:,0]**2,q[:,0]*q[:,1],q[:,1]**2];sm=lambda s:B@np.linalg.lstsq(B,s,rcond=None)[0];a,b=a[g],b[g];ra,rb=a-sm(a),b-sm(b);c=lambda x,y:float(np.corrcoef(x,y)[0,1]);rng=np.random.default_rng(0);nul=[np.mean([c(ra[:,k],rb[rng.permutation(len(rb)),k]) for k in(0,1)]) for _ in range(200)]
    return name,int(g.sum()),dict(P=P[g],s=(a+b)/2,l=(ra+rb)/2,whole=[c(a[:,k],b[:,k]) for k in(0,1)],loc=[c(ra[:,k],rb[:,k]) for k in(0,1)],size=float(np.sqrt((((ra+rb)/2)**2).sum(1)).mean()),noise=float(np.sqrt((((ra-rb)/2)**2).sum(1)).mean()),n95=float(np.percentile(nul,95)),f0=d["f0"],lid=float(np.ptp(U[:,1])))
if __name__=="__main__":
    ini2()
    with Pool(3,ini2) as P_:R=P_.map(go,list(NTT.DN),chunksize=1)
    pickle.dump(R,open("detect/relmove2.pkl","wb"));print("agreement of the two frame sets (1 = perfect); whole drift x,y | between neighbours x,y (chance 95%) | size, noise px per 100 px lid")
    for n,k,o in R:print("%-14s"%n,"pieces %3d"%k,"too few" if o is None else "lid %3.0f px | %+.2f %+.2f | %+.2f %+.2f (%.2f) | %.1f, %.1f"%(o["lid"],*o["whole"],*o["loc"],o["n95"],o["size"],o["noise"]))
