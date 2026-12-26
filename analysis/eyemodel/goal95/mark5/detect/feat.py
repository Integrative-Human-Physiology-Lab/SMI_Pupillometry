# oriented line filters on the log picture: position x direction x width (an "orientation score"), so crossing structures separate by direction
import cv2,numpy as np,os,json
D="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/mark5/";W=787;SG=(1.5,2.5,4,6.5,10);TH=np.arange(0,180,10)   # th: direction of the line, image x right / y down
def im(f):return cv2.imread(D+f"f/{f}.png",0)
def logim(a):
    a=a.astype(np.float32);g=(a>165)|(a-cv2.GaussianBlur(a,(0,0),12)>40);g=cv2.dilate(g.astype(np.uint8),np.ones((7,7)))>0;w=(~g).astype(np.float32);w[:,W-3:]=0
    b=cv2.GaussianBlur(a*w,(0,0),6)/np.maximum(cv2.GaussianBlur(w,(0,0),6),1e-3);a=np.where(w>0,a,b);return np.log(np.maximum(a,1)+6),g
def ker(s,th,L=None):
    L=L or max(3*s,9);r=int(3*max(s,L*.6));y,x=np.mgrid[-r:r+1,-r:r+1].astype(np.float32);t=np.deg2rad(th);u=x*np.cos(t)+y*np.sin(t);v=-x*np.sin(t)+y*np.cos(t);k=(v*v/s**2-1)*np.exp(-v*v/2/s**2-u*u/2/(L*.6)**2);k-=k.mean();return k/np.abs(k).sum()*2
K={(s,t):ker(s,t) for s in SG for t in TH}
def bank(l):
    """R[scale, direction] > 0 where a dark line of that width runs in that direction (log units, comparable over widths)"""
    return np.stack([np.stack([cv2.filter2D(l,cv2.CV_32F,K[s,t],borderType=cv2.BORDER_REPLICATE) for t in TH]) for s in SG])
def feats(f):
    a=im(f);l,g=logim(a);R=bank(l);m=R.max((0,1));i=R.reshape(-1,*m.shape).argmax(0);sg=np.array(SG)[i//len(TH)];th=TH[i%len(TH)];F=dict(line=m,width=sg,dirn=th.astype(np.float32),dark=-(l-cv2.GaussianBlur(l,(0,0),40)),raw=-l)
    F["fine"]=R[0].max(0);F["wide"]=R[3:].max((0,1));F["wide_minus_fine"]=F["wide"]-F["fine"]
    c=lambda lo,hi:[k for k,t in enumerate(TH) if lo<=t<=hi];F["lean_left"]=R[2:][:,c(100,160)].max((0,1));F["lean_right"]=R[:3][:,c(20,80)].max((0,1));F["left_minus_right"]=F["lean_left"]-F["lean_right"]
    gx=cv2.Sobel(cv2.GaussianBlur(l,(0,0),1),5,1,0);gy=cv2.Sobel(cv2.GaussianBlur(l,(0,0),1),5,0,1);q=np.hypot(gx,gy);F["sharp"]=cv2.GaussianBlur(q,(0,0),3)
    h=l-cv2.GaussianBlur(l,(0,0),1.5);F["texture"]=np.sqrt(cv2.GaussianBlur(h*h,(0,0),4));return F,g,R
