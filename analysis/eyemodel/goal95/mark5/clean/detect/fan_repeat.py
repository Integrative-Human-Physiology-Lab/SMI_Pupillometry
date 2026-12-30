# do the tip heights of fan_eye repeat? two separate frame sets (alternating blocks of 5, all frames), and with the eyeball centre moved 1 mm
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/clean/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/detect"]
import pickle,numpy as np;from multiprocessing import Pool
import fan_eye as E
def one(a):
    c,part,sh=a;V=pickle.load(open("clean/detect/fan_data.pkl","rb"))[c];z=pickle.load(open(f"clean/detect/fan_eye_{c+1}.pkl","rb"));ks=z["ks"];E.BALL[:]=np.array(E.G["T"][c])+[-2.78,0,0]+np.array(sh,float);V={k:{f:(p if p[0,1]<=p[-1,1] else p[::-1]) for f,p in v.items()} for k,v in V.items()}
    fr=sorted({f for v in V.values() for f in v});fr=[f for f in fr if sum(f in V[k] for k in ks)>=.6*len(ks)]
    if part<2:fr=[f for i,f in enumerate(fr) if (i//5)%2==part]
    else:fr=fr[::2]
    if part<2 and any(sum(f in V[k] for f in fr)<4 for k in ks):ks=[k for k in ks if sum(f in V[k] for f in fr)>=4]
    o=E.Obs(V,ks,fr);B=None
    for s in (0,2,3,5,6):
        C,P=E.start(V,ks,fr,s,False)
        try:C,P,k=E.fit(C,P,o)
        except np.linalg.LinAlgError:continue
        if B is None or k<B[0]:B=(k,C,P)
    h=np.linalg.norm(B[1],axis=2)-12;return a,{k:(h[i,-1],h[i].mean(),np.median([len(p)*2 for p in V[k].values()])) for i,k in enumerate(ks)},abs(E.match(B[1],B[2],o)[3]).mean()
if __name__=="__main__":
    J=[(c,p,(0,0,0)) for c in(0,1,2,4) for p in(0,1,2)]+[(c,2,s) for c in(0,1,2,4) for s in((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))]
    with Pool(3) as p:R={a:(h,m) for a,h,m in p.map(one,J,chunksize=1)}
    pickle.dump(R,open("clean/detect/fan_repeat.pkl","wb"));N=["frames","half"]
    for c in(0,1,2,4):
        a,b=R[c,0,(0,0,0)][0],R[c,1,(0,0,0)][0];k=[q for q in a if q in b];A,B=np.array([a[q] for q in k]),np.array([b[q] for q in k]);L=A[:,2]>80
        r=lambda u,v:np.corrcoef(u,v)[0,1] if len(u)>3 else np.nan;print("clip",c+1,"tip heights, two frame sets: corr %.2f, median difference %.2f mm (n %d) | lashes > 80 px: corr %.2f, diff %.2f (n %d) | mean height corr %.2f"%(r(A[:,0],B[:,0]),np.median(abs(A[:,0]-B[:,0])),len(k),r(A[L,0],B[L,0]),np.median(abs(A[L,0]-B[L,0])),L.sum(),r(A[:,1],B[:,1])))
        z,m0=R[c,2,(0,0,0)];v=np.array([z[q][0] for q in z])
        for s in((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):w,m=R[c,2,s];w=np.array([w[q][0] for q in z]);print("    eyeball moved",s,"mm: tips change by median %+.2f mm, order corr %.2f, miss %.3f (was %.3f)"%(np.median(w-v),r(w,v),m,m0))
