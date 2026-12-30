# Lash 5 in clip 2, traced in the picture itself (it was only Valentin's clip 5 drawing moved by the lid motion). Dark-line path between root, bend and tip; the three points are followed from frame 11 (42619).
import sys,json,numpy as np,cv2;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from lashtrack import *
from skimage.graph import route_through_array
S=json.load(open("detect/strands.json"));Z0=np.array(S["42619"]["g"][7]["p"])-[900,0]
def ridge(f):
    g=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),.8);g=np.minimum(g,150);R=0
    for s in(1.8,2.6):
        b=cv2.GaussianBlur(g,(0,0),s);xx=cv2.Sobel(b,5,2,0);yy=cv2.Sobel(b,5,0,2);xy=cv2.Sobel(b,5,1,1);R=np.maximum(R,s*s*((xx+yy)/2+np.sqrt(((xx-yy)/2)**2+xy**2)))
    return np.maximum(R,0)
def path(f,W):
    r=ridge(f);c=1/(.03+np.clip(r/np.percentile(r[350:800,300:780],97),0,1));o=[]
    for a,b in zip(W[:-1],W[1:]):
        p,_=route_through_array(c,(int(round(a[1])),int(round(a[0]))),(int(round(b[1])),int(round(b[0]))),fully_connected=True,geometric=True);o+=[(x,y) for y,x in p][(1 if o else 0):]
    p=np.array(o,float);k=np.ones(7)/7;q=np.pad(p,((3,3),(0,0)),mode="edge");return np.c_[np.convolve(q[:,0],k,"valid"),np.convolve(q[:,1],k,"valid")],r
def dark(f,p,d=7):   # % darker than both sides, along the line
    g=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1);q=rs(p,40);t=np.gradient(q,axis=0);t/=np.hypot(*t.T)[:,None]+1e-9;n=np.c_[-t[:,1],t[:,0]];s=lambda z:cv2.remap(g,z[:,0].astype(np.float32)[None],z[:,1].astype(np.float32)[None],1)[0];return (np.minimum(s(q+d*n),s(q-d*n))-s(q))/s(q)*100
from scipy.ndimage import map_coordinates as mc
from scipy.signal import savgol_filter as sg
def prof(g,q,D):
    t=np.gradient(q,axis=0);t/=np.hypot(*t.T)[:,None]+1e-9;n=np.c_[-t[:,1],t[:,0]];P=q[:,None]+D[None,:,None]*n[:,None];return mc(g,[P[...,1],P[...,0]],order=1,mode="nearest"),n
def centre(f,p,it=3):     # onto the dark centre: minimum of the cross profile after taking out its slope
    g=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1.2);D=np.arange(-8,8.1,.5)
    for _ in range(it):
        L=np.hypot(*np.diff(p,axis=0).T).sum();q=rs(p,max(int(L/3),12));v,n=prof(g,q,D);v=cv2.GaussianBlur(v.astype(np.float32),(1,5),0);a=(v[:,:3].mean(1)+0)[:,None];b=v[:,-3:].mean(1)[:,None];v=v-(a+(b-a)*(D+8)/16);w=np.clip(-v,0,None)*np.exp(-(D/5)**2)[None];m=w.max(1,keepdims=True);w=np.where(w>.6*m,w,0);o=(w*D).sum(1)/(w.sum(1)+1e-6);o=np.where(m[:,0]>1.5,o,np.nan);i=np.arange(len(o));k=np.isfinite(o)
        if k.sum()<5:return p
        o=np.interp(i,i[k],o[k]);p=q+sg(o,min(11,len(o)//2*2-1),2)[:,None]*n;p=np.c_[sg(p[:,0],9,3),sg(p[:,1],9,3)]
    return p
def grow(f,p,end,mx=40):  # follow the dark line past an end while it stays darker than both sides
    g=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1.2);q=p if end else p[::-1];D=np.arange(-3,3.1,.5);miss=0;A=[q[-1]];h=q[-1]-q[-5];th=np.arctan2(h[1],h[0]);h0=q[-5]-q[-10];cv_=np.clip(np.angle(np.exp(1j*(th-np.arctan2(h0[1],h0[0]))))/4,-.05,.05)
    while len(A)*2<mx and miss<3:
        best=None
        for d in np.linspace(-.25,.25,11):
            t=th+cv_/2+d;x=A[-1]+2*np.array([np.cos(t),np.sin(t)]);n=np.array([-np.sin(t),np.cos(t)]);s=lambda o:mc(g,[[x[1]+o*n[1]],[x[0]+o*n[0]]],order=1,mode="nearest")[0];c=(min(s(6),s(-6))-s(0))/s(0)*100-4*abs(d)
            if best is None or c>best[0]:best=(c,x,t)
        miss=miss+1 if best[0]<2 or not(5<best[1][0]<782) else 0;A.append(best[1]);th=best[2]
    A=A[1:len(A)-miss] if miss else A[1:]
    if not A:return p
    q=np.vstack([q,A]);return q if end else q[::-1]
if __name__=="__main__":
    W0=np.array([Z0[0],[(1340-814)/2.2+330,175/2.2+420],[(1470-814)/2.2+330,217/2.2+420],[(1580-814)/2.2+330,205/2.2+420]]);out={}
    p,_=path(42619,W0);out[42619]=p
    for d in(-1,1):
        z=rs(p,24);f=42619
        while 42609<=f+d<=42650:
            n,r=step(z,f,f+d);b=step(n,f+d,f)[0];e=float(np.hypot(*(b-z).T).mean());f+=d
            if r<.7 or e>4:print("lost at",f,"match",round(r,2),"back error",round(e,1));break
            q,_=path(f,n[[0,8,16,23]]);dv=np.array([np.hypot(*(n-a).T).min() for a in q]).max()
            if dv>9:q=n
            out[f]=q;z=rs(q,24)
    for f in out:p=centre(f,out[f]);out[f]=centre(f,grow(f,grow(f,p,1),0),2)
    for f in sorted(out):q=out[f];dk=dark(f,q);print(f,"root",q[0].round(),"tip",q[-1].round(),"length",round(np.hypot(*np.diff(q,axis=0).T).sum()),"darker than sides: first half %.1f, second half %.1f %%"%(np.median(dk[:20]),np.median(dk[20:])))
    json.dump({str(f):(rs(q,40)+[900,0]).round(1).tolist() for f,q in out.items()},open("detect/lash5.json","w"))
    T=[]
    for f in(42612,42615,42619,42624):
        if f not in out:continue
        x0,y0,x1,y1=420,380,740,620;a=cv2.createCLAHE(3,(8,8)).apply(np.minimum(cv2.imread(f"f/{f}.png",0),190))[y0:y1,x0:x1];a=cv2.resize(cv2.cvtColor(a,8),None,fx=2.4,fy=2.4,interpolation=2);b=a.copy();cv2.polylines(b,[((out[f]-[x0,y0])*2.4*16+19).astype(int)],False,(90,255,90),1,16,4);cv2.putText(a,str(f-42608),(6,20),0,.7,(255,255,255),2);T.append(np.vstack([a,b]))
    cv2.imwrite("nets/chk.png",np.hstack(T))
