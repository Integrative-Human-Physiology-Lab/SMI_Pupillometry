# pieces that move together = same hair / clump? For neighbouring pieces (< 60 px): is the drift difference smaller when both lie on one continuous dark line than when they lie on different lines? Then: does the drift difference in one moment predict that in another moment
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from newtest import *
from skimage.graph import route_through_array
Rr={}
for f,d in(("detect/relmove.pkl","new"),("detect/relmove2.pkl","new2")):
    for n,k,o in pickle.load(open(f,"rb")):
        if o and np.mean(o["loc"])>.4:o["path"]=("%s/f/%d.png"%(d,o["f0"]) if n[0]=="n" else "f/%d.png"%o["f0"]);o["net"]=("%s/net/%d.png"%(d,o["f0"]) if n[0]=="n" else "v/lashnet2/%d.png"%o["f0"]);Rr[(d,n)]=o
def go(a):
    global MODE,SRC;k,MODE,SRC=a
    o=Rr[k];n=cv2.imread(o["net"],0)[:,:787].astype(np.float32)/255;g=cv2.GaussianBlur(cv2.imread(o["path"],0)[:,:787].astype(np.float32),(0,0),1.5);dk=np.clip((cv2.GaussianBlur(g,(0,0),12)-g)/np.maximum(cv2.GaussianBlur(g,(0,0),12),10),0,.4)/.4;c=1.05-np.clip(.5*n+.5*dk,0,1);P=o["P"].astype(int);A=[]
    ga,gb=cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1);B=lambda z:cv2.GaussianBlur(z,(0,0),5);th=(.5*np.arctan2(2*B(ga*gb),B(ga*ga)-B(gb*gb)))[P[:,1],P[:,0]]
    for i in range(len(P)):
        for j in range(i+1,len(P)):
            if abs(np.cos(th[i]-th[j]))<.9:continue   # only pairs with about the same direction
            a_=.5*np.arctan2(np.sin(2*th[i])+np.sin(2*th[j]),np.cos(2*th[i])+np.cos(2*th[j]));nv=np.array([np.cos(a_),np.sin(a_)]);tv=np.array([-nv[1],nv[0]])
            d=np.hypot(*(P[i]-P[j]))
            if not 28<d<60:continue
            x0,y0=np.minimum(P[i],P[j])-20;x1,y1=np.maximum(P[i],P[j])+21;x0,y0=max(x0,0),max(y0,0);sub=c[y0:y1,x0:x1];pa,_=route_through_array(sub,(P[i][1]-y0,P[i][0]-x0),(P[j][1]-y0,P[j][0]-x0),geometric=True);v=np.array([sub[a,b] for a,b in pa]);L=len(pa)/d
            A.append((d,float(np.percentile(v,85)),L,float(abs((o[SRC][i]-o[SRC][j])@(nv if MODE=='across' else tv))),float(np.abs(np.degrees(np.arctan2(*(P[j]-P[i])[::-1]))%180))))
    A=np.array(A);w=A[:,1];same=(w<np.percentile(w,30))&(A[:,2]<1.25);oth=w>np.percentile(w,70);rng=np.random.default_rng(0);a,b=np.median(A[same,3]),np.median(A[oth,3]);T=np.r_[A[same,3],A[oth,3]];m=same.sum();nul=[(lambda q:np.median(q[m:])-np.median(q[:m]))(rng.permutation(T)) for _ in range(400)];return k,len(A),int(same.sum()),int(oth.sum()),float(a),float(b),float(np.mean(np.array(nul)>=b-a)),float(np.median(A[same,0])),float(np.median(A[oth,0]))
if __name__=="__main__":
    print("\n%d usable moments"%len(Rr))
    for md,sr in (("across","l"),("along","l"),("across","s"),("along","s")):
        with Pool(3) as P:Z=P.map(go,[(k,md,sr) for k in Rr],chunksize=1)
        q=np.array([(z[4],z[5]) for z in Z]);print(md,"the lash,","neighbour part" if sr=="l" else "full drift","| moments with chance < 5%:",sum(z[6]<.05 for z in Z),"opposite:",sum(z[6]>.95 for z in Z),"| pairs",int(np.median([z[2] for z in Z])),"| median: one line %.1f, different lines %.1f; smaller on one line in %d of %d"%(*np.median(q,0),(q[:,0]<q[:,1]).sum(),len(q)))
