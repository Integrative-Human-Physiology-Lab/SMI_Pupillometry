# All dark lines the data shows around K and T, as a graph (pieces, branch points, ends), from the lined-up networks + picture. No hand-placed points. -> detect/graph.json (crop px in each block's reference frame)
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
import numpy as np,cv2
from skimage.morphology import skeletonize,remove_small_objects
from skimage.filters import apply_hysteresis_threshold as hyst
from scipy.ndimage import label,convolve
from scipy.signal import savgol_filter as sg
BOX={"42617":(400,430,787,760),"42623":(380,300,787,690),"42648":(410,540,787,830)}
def ridge(A):
    R=0;A=np.minimum(A,150)
    for s in(1.6,2.4,3.2):
        b=cv2.GaussianBlur(A,(0,0),s);xx=cv2.Sobel(b,5,2,0);yy=cv2.Sobel(b,5,0,2);xy=cv2.Sobel(b,5,1,1);h=np.sqrt(((xx-yy)/2)**2+xy**2);l1=(xx+yy)/2+h;l2=(xx+yy)/2-h;R=np.maximum(R,s*s*np.clip(l1-np.maximum(np.abs(l2),0)*.5,0,None))
    return R
def evidence(ref):
    A=np.load(f"detect/avg_{ref}.npz")["A"].astype(np.float32);N=np.load(f"detect/avgn_{ref}.npz");r=ridge(A);x0,y0,x1,y1=BOX[ref];r=np.clip(r/np.percentile(r[y0:y1,x0:x1],98),0,1)
    # the networks' own ridges, so that thick white areas do not lose their separate hairs
    u=ridge(150-np.clip(N["U"],0,255)*150/255);l=ridge(150-np.clip(N["L"]*1.6,0,255)*150/255);u=np.clip(u/np.percentile(u[y0:y1,x0:x1],98),0,1);l=np.clip(l/np.percentile(l[y0:y1,x0:x1],98),0,1)
    E=(r+u+l)/3;bright=cv2.dilate((A>135).astype(np.uint8),np.ones((7,7)));E[bright>0]*=.3;return E.astype(np.float32),A
def graph(ref):
    E,A=evidence(ref);x0,y0,x1,y1=BOX[ref];e=E[y0:y1,x0:x1];m=remove_small_objects(hyst(cv2.GaussianBlur(e,(0,0),.7),.16,.36),40);sk=skeletonize(m);nb=convolve(sk.astype(int),np.ones((3,3)),mode="constant")*sk-sk
    J=sk&(nb>=3);jl,nj=label(cv2.dilate(J.astype(np.uint8),np.ones((3,3)))&sk,np.ones((3,3)));sg_,n=label(sk&(jl==0),np.ones((3,3)));S=[]
    for i in range(1,n+1):
        P=np.argwhere(sg_==i)[:,::-1]
        if len(P)<3:continue
        D=np.abs(P[:,None]-P[None]).max(2);d=(D==1).sum(1);s=int(np.where(d<=1)[0][0]) if (d<=1).any() else 0;o=[s];left=set(range(len(P)))-{s}
        while left:
            j=min(left,key=lambda k:np.hypot(*(P[k]-P[o[-1]])))
            if np.hypot(*(P[j]-P[o[-1]]))>2.9:break
            o.append(j);left.discard(j)
        Q=P[o].astype(float);en=[]
        for a in(Q[0],Q[-1]):
            y,x=int(a[1]),int(a[0]);w=jl[max(y-2,0):y+3,max(x-2,0):x+3];w=w[w>0];en.append(int(np.bincount(w).argmax()) if len(w) else 0)
        S.append((Q,en))
    c={j:np.argwhere(jl==j)[:,::-1].mean(0) for j in range(1,nj+1)};out=[]
    for Q,en in S:
        q=np.vstack(([c[en[0]][None]] if en[0] else [])+[Q]+([c[en[1]][None]] if en[1] else []));L=np.hypot(*np.diff(q,axis=0).T).sum()
        if L<14 and 0 in en:continue
        if len(q)>=9:k=min(15,len(q)//2*2-1);z=np.c_[sg(q[:,0],k,2),sg(q[:,1],k,2)];z[0]=q[0];z[-1]=q[-1];q=z
        if q[0,1]>q[-1,1]:q=q[::-1];en=en[::-1]
        out.append(dict(p=q+[x0,y0],n=en,L=float(L),e=float(np.mean([e[int(y-y0),int(x-x0)] for x,y in q+[x0,y0] if y-y0<e.shape[0] and x-x0<e.shape[1]]))))
    return out,{j:v+[x0,y0] for j,v in c.items()},E,A
if __name__=="__main__":
    W=[];O={};rng=np.random.default_rng(3)
    for ref in BOX:
        S,c,E,A=graph(ref);x0,y0,x1,y1=BOX[ref];O[ref]=dict(s=[dict(p=s["p"].round(1).tolist(),n=s["n"],L=round(s["L"]),e=round(s["e"],2)) for s in S],j={k:v.round(1).tolist() for k,v in c.items()});print(int(ref)-42608,len(S),"pieces",len(c),"branch points")
        z=3.3;g=cv2.createCLAHE(3,(8,8)).apply(np.clip(A,0,170).astype(np.uint8))[y0:y1,x0:x1];d=cv2.resize(cv2.cvtColor(g,8),None,fx=z,fy=z,interpolation=2);o=d.copy()
        for i,s in enumerate(S):
            col=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[rng.integers(180),200,255]]]),cv2.COLOR_HSV2BGR)[0,0]);q=(s["p"]-[x0,y0])*z;cv2.polylines(o,[(q*16).astype(int)],False,col,2,16,4);m=q[len(q)//2];cv2.putText(o,str(i),(int(m[0])+4,int(m[1])),0,.55,(255,255,255),2);cv2.putText(o,str(i),(int(m[0])+4,int(m[1])),0,.55,(0,0,200),1)
        cv2.imwrite(f"nets/g{ref}.png",np.hstack([d,o]))
    json.dump(O,open("detect/graph.json","w"))
