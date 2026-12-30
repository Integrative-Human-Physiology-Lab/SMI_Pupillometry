"""Look at one blink frame by frame: raw picture above, same with our found lines (cyan) and lid line (orange) below. python run.py tracker/blink_look.py clip first last out.png"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import cv2
c,a,b,out=int(sys.argv[1])-1,int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];T=[]
for i in range(a,b+1):
    f=rt.FF[c][i-1];g=cv2.imread(os.environ["LASH_DATA"]+"/centreline/mark5/f/%d.png"%f,0)[:1080,:787];g=cv2.createCLAHE(2.5,(6,6)).apply(g);A=cv2.cvtColor(g,8);B=A.copy()
    for q in S.C[f]:cv2.polylines(B,[np.int32(np.asarray(q["pts"]))],False,(255,220,0),2,cv2.LINE_AA)
    t=np.asarray(S.K.TOP[f],float)[:787];cv2.polylines(B,[np.int32(np.c_[np.arange(len(t)),t])],False,(0,140,255),3,cv2.LINE_AA)
    for I in(A,B):cv2.putText(I,"%d  %d lines"%(i,len(S.C[f])),(12,50),0,1.5,(0,255,255),3)
    T.append(cv2.resize(np.vstack([A,B]),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
cv2.imwrite(out,np.hstack(T));print(np.hstack(T).shape,[round(float(S.H[rt.FF[c][i-1]])) for i in range(a,b+1)])
