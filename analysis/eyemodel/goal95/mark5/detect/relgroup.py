# pieces that move together = same hair / clump? For neighbouring pieces (< 60 px): is the drift difference smaller when both lie on one continuous dark line than when they lie on different lines? Then: does the drift difference in one moment predict that in another moment
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from newtest import *
from skimage.graph import route_through_array
Rr={}
for f,d in(("detect/relmove.pkl","new"),("detect/relmove2.pkl","new2")):
    for n,k,o in pickle.load(open(f,"rb")):
        if o and np.mean(o["loc"])>.4:o["path"]=("%s/f/%d.png"%(d,o["f0"]) if n[0]=="n" else "f/%d.png"%o["f0"]);o["net"]=("%s/net/%d.png"%(d,o["f0"]) if n[0]=="n" else "v/lashnet2/%d.png"%o["f0"]);Rr[(d,n)]=o
def go(k):
    o=Rr[k];n=cv2.imread(o["net"],0)[:,:787].astype(np.float32)/255;g=cv2.GaussianBlur(cv2.imread(o["path"],0)[:,:787].astype(np.float32),(0,0),1.5);dk=np.clip((cv2.GaussianBlur(g,(0,0),12)-g)/np.maximum(cv2.GaussianBlur(g,(0,0),12),10),0,.4)/.4;c=1.05-np.clip(.5*n+.5*dk,0,1);P=o["P"].astype(int);A=[]
    for i in range(len(P)):
        for j in range(i+1,len(P)):
            d=np.hypot(*(P[i]-P[j]))
            if not 28<d<60:continue
            x0,y0=np.minimum(P[i],P[j])-20;x1,y1=np.maximum(P[i],P[j])+21;x0,y0=max(x0,0),max(y0,0);sub=c[y0:y1,x0:x1];pa,_=route_through_array(sub,(P[i][1]-y0,P[i][0]-x0),(P[j][1]-y0,P[j][0]-x0),geometric=True);v=np.array([sub[a,b] for a,b in pa]);L=len(pa)/d
            A.append((d,float(np.percentile(v,85)),L,float(np.hypot(*(o["l"][i]-o["l"][j]))),float(np.abs(np.degrees(np.arctan2(*(P[j]-P[i])[::-1]))%180))))
    A=np.array(A);w=A[:,1];same=(w<np.percentile(w,30))&(A[:,2]<1.25);oth=w>np.percentile(w,70);rng=np.random.default_rng(0);a,b=np.median(A[same,3]),np.median(A[oth,3]);T=np.r_[A[same,3],A[oth,3]];m=same.sum();nul=[(lambda q:np.median(q[m:])-np.median(q[:m]))(rng.permutation(T)) for _ in range(400)];return k,len(A),int(same.sum()),int(oth.sum()),float(a),float(b),float(np.mean(np.array(nul)>=b-a)),float(np.median(A[same,0])),float(np.median(A[oth,0]))
if __name__=="__main__":
    print("\n%d usable moments"%len(Rr))
    with Pool(3) as P:Z=P.map(go,list(Rr),chunksize=1)
    for k,n,s,t,a,b,p,d1,d2 in Z:print("%-16s"%k[1],"pairs %4d | drift difference on one line %.1f, on different lines %.1f px (chance %.2f) | distance %.0f / %.0f px"%(n,a,b,p,d1,d2))
    q=np.array([(z[4],z[5]) for z in Z]);print("median: one line %.1f, different lines %.1f; smaller on one line in %d of %d"%(*np.median(q,0),(q[:,0]<q[:,1]).sum(),len(q)))
