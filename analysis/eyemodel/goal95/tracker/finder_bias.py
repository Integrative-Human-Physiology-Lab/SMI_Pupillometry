"""do the finder's own lines sit on the dark middle of the lash? darkness profile across every found line, open lid frames: where is the darkest place (within 6 px), signed. known answer first: a dark line painted at a known place."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import cv2,pickle
from scipy.ndimage import map_coordinates as MC
w=np.arange(-12,12.01,.5)
def prof(I,q):q=rt.res(np.asarray(q,float),30);q=q if q[-1,1]>=q[0,1] else q[::-1];d=rt.dirs(q);n=np.c_[-d[:,1],d[:,0]];P=q[:,None]+w[None,:,None]*n[:,None];return MC(I,[P[...,1],P[...,0]],order=1,mode="nearest").mean(0)
def off(v):
    s=[min(v[max(0,k-9):k-6].mean(),v[k+7:k+10].mean())-v[k-1:k+2].mean() if 9<=k<len(v)-9 else -99 for k in range(len(v))];k=max((k for k in range(len(v)) if abs(w[k])<=6),key=lambda k:s[k]);return w[k],s[k],s[len(v)//2]
I=np.full((200,200),120,np.float32);cv2.line(I,(60,40),(120,160),60,4,cv2.LINE_AA);I=cv2.GaussianBlur(I,(0,0),1.5)
for sh in(0,2,-3):q=np.array([[60,40],[120,160]],float);d=(q[1]-q[0])/np.hypot(*(q[1]-q[0]));print("painted line, asked %.0f px beside: measured"%sh,off(prof(I,q+sh*np.array([-d[1],d[0]])))[0])
R=[]
for c in rt.FF:
    F=rt.FF[c]
    for f in F[:15:2]:
        im=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),.8)
        for q in S.C[f]:
            p=np.asarray(q["pts"],float);R.append((c,*off(prof(im,p)),p[:,0].mean()))
R=np.array(R);k=R[:,2]>2;a=R[k,1];print("found lines",len(R),"with a clear dark line near",round(k.mean(),2));print("darkest place beside the found line, px: signed median %.1f, |.| median %.1f, 75%% %.1f, 90%% %.1f"%(np.median(a),*np.percentile(abs(a),[50,75,90])));print("within 1 px %.2f, over 3 px %.2f"%((abs(a)<=1).mean(),(abs(a)>3).mean()));print("signed median per blink",[round(float(np.median(R[k&(R[:,0]==c),1])),1) for c in rt.FF]);print("signed median by place left to right",[round(float(np.median(R[k&(R[:,4]>=x)&(R[:,4]<x+160),1])),1) for x in range(0,787,160)])
print("darkness at the line %.1f, at the darkest place %.1f"%(np.median(R[k,3]),np.median(R[k,2])));print("BIASDONE")
