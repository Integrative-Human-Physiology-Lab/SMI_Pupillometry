"""look at a frame pair: raw, found lines + lash line, 3D-predicted (red) on found (cyan). run.py tracker/lid3d_look.py clip ref frame"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lid3d import *
import cv2,glob
c,a,b=(int(v)-1 for v in sys.argv[1:4]);fa,fb=rt.FF[c][a],rt.FF[c][b]
def im(f):
    g=glob.glob(os.environ["LASH_DATA"]+"/**/*%d*.png"%f,recursive=True);g=[q for q in g if cv2.imread(q,0) is not None and cv2.imread(q,0).shape[0]>=1000];print(f,g[:2]);return cv2.imread(g[0],0)[:1080,:787]
def pic(f,L,col,top=True,raw=False):
    I=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(im(f)),cv2.COLOR_GRAY2BGR)
    if raw:return I
    for q in L:cv2.polylines(I,[np.round(np.asarray(q)).astype(int)],False,col,1,cv2.LINE_AA)
    x=np.arange(787);cv2.polylines(I,[np.c_[x,topx(f,x)].astype(int)],False,(0,140,255),2);return I
FA=[q["pts"] for q in S.C[fa]];FB=[q["pts"] for q in S.C[fb]];LA=lashes(fa);X=np.array([raise_(p,s,(A0,0)) for p,s in LA]);sc,m=pose3(X,tree([rt.res(np.asarray(q,float),NP) for q in FB]),lidline(fa),fb);p=proj(movem(X,m));B=pic(fb,FB,(255,255,0))
for q in p:cv2.polylines(B,[np.round(q).astype(int)],False,(60,60,255),1,cv2.LINE_AA)
R=[pic(fa,[],0,raw=True),pic(fa,FA,(255,255,0)),pic(fb,[],0,raw=True),B];o=os.environ["LASH_DATA"]+"/tracker/lid3d_look.png";cv2.imwrite(o,np.hstack([r[150:900] for r in R]));print(o)
