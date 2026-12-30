# shadow clumps as shapes: smooth the detector map, split at weak necks (watershed), keep the big ones, outline each
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *;from skimage.segmentation import watershed;from skimage.feature import peak_local_max
def blobs(f,which="shadow",T=60,sg=4,amin=700,dist=22):
    m=cv2.GaussianBlur(np.load(D+f"detect/maps/{f}.npz")[which].astype(np.float32),(0,0),sg);b=(m>T).astype(np.uint8);b=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((7,7),np.uint8));e=cv2.GaussianBlur(cv2.distanceTransform(b,cv2.DIST_L2,5),(0,0),3)
    p=peak_local_max(e,min_distance=dist,labels=b.astype(int),exclude_border=False);k=np.zeros(b.shape,int);k[tuple(p.T)]=range(1,len(p)+1);L=watershed(-e,k,mask=b>0);O=[]
    for i in range(1,L.max()+1):
        z=(L==i).astype(np.uint8)
        if z.sum()<amin:continue
        c=max(cv2.findContours(z,0,1)[0],key=cv2.contourArea)[:,0].astype(float);n=len(c);w=9;q=np.r_[c[-w:],c,c[:w]];s=np.c_[[np.convolve(q[:,j],np.ones(w)/w,"same") for j in(0,1)]].T[w:-w];O.append(dict(p=s[::3],area=int(z.sum()),score=float(m[z>0].mean())))
    return sorted(O,key=lambda o:-o["area"]*o["score"])
if __name__=="__main__":
    M=json.load(open("detect/mass5.json"));R=[]
    for f in(42718,42710,42702,42728):
        a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);X=(0,380,787,860);z=1.7;u=cv2.resize(a[X[1]:X[3],X[0]:X[2]],None,fx=z,fy=z);e=u.copy();O=blobs(f);print(f,[(o["area"],round(o["score"])) for o in O])
        for i,o in enumerate(O):
            k=((o["p"]-X[:2]+.5)*z).astype(np.int32);cv2.polylines(e,[k],1,(255,170,40),2,16);cv2.putText(e,str(i+1),tuple(int(v) for v in k.mean(0)),0,.7,(80,255,255),2,16)
        if str(f) in M:
            for c in M[str(f)]["cs"]:cv2.polylines(e,[((np.array(c)-X[:2]+.5)*z).astype(np.int32)],1,(120,120,255),1,16)
        cv2.putText(u,str(f),(8,26),0,.8,(255,255,255),2);R.append(np.hstack([u,e]))
    cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[i:i+2]) for i in(0,2)]))
