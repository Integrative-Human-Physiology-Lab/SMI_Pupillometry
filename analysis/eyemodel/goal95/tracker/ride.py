"""lash or eyeball line? open-lid frames of each blink clip: does a line's picture stay put when the frame is moved with the LID, or with the EYE (pupil glint/iris = still picture)?
for every inventory line: darkness across the line (middle minus both sides, 5 px) at its place carried by the lid height, against the same place left still. frames where the lid moved 15..90 px from the line's reference frame."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle,cv2
from scipy.ndimage import map_coordinates as MC
I=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"));TT=I["TT"];G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));IM={}
def im(f):
    if f not in IM:
        g=cv2.imread(f"f/{f}.png",0).astype(np.float32);IM[f]=(g-cv2.GaussianBlur(g,(0,0),12))/(cv2.GaussianBlur(np.abs(g-cv2.GaussianBlur(g,(0,0),12)),(0,0),20)+3)
    return IM[f]
def prof(f,q,W=np.arange(-9,10)):
    q=rt.res(np.asarray(q,float),24);d=rt.dirs(q);n=np.c_[-d[:,1],d[:,0]];P=q[:,None]+W[None,:,None]*n[:,None];return MC(im(f),[P[...,1],P[...,0]],order=1,mode="nearest")
def cc(a,b):a=a-a.mean();b=b-b.mean();return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-9))
def best(a,f,q):return max(cc(a,prof(f,q+np.array([u,v]))) for u in(-6,-3,0,3,6) for v in(-6,-3,0,3,6))
R=[]
for i,g in enumerate(G):
    lid=[];still=[]
    for c,k in g.items():
        t=next(t for t in TT[c] if t["id"]==k);F=[f for f in rt.FF[c] if f in t["h"]];s=[f for f in t["seen"] if f in t["h"]]
        if not s:continue
        r=min(s,key=lambda f:S.H[f]);q=np.asarray(t["h"][r],float);a=prof(r,q)
        for f in [f for f in rt.FF[c] if 15<abs(S.H[f]-S.H[r])<90][:6]:lid.append(best(a,f,q+np.array([0,S.H[f]-S.H[r]])));still.append(best(a,f,q))
    R.append((i+1,len(g),len(lid),np.mean(lid) if lid else np.nan,np.mean(still) if still else np.nan))
R=np.array(R);d=R[:,3]-R[:,4];ok=R[:,2]>=4;print("lines with enough lid movement",ok.sum(),"of",len(R));print("ride the lid (lid better by .05)",(d[ok]>.05).sum(),"| stay still",(d[ok]<-.05).sum(),"| undecided",(abs(d[ok])<=.05).sum())
s=lambda L:[(int(a),int(n),round(float(x),2),round(float(y),2)) for a,b,n,x,y in R if a in L]
print("number, frames, lid, still. eyeball by eye:",s((23,28,43,60)));print("clear lashes:",s((2,3,4,5,7,10,13,16)));print("stay still:",[int(a) for a,k,o in zip(R[:,0],d,ok) if o and k<-.05]);np.save(S.K.G95+"tracker/ride.npy",R)
