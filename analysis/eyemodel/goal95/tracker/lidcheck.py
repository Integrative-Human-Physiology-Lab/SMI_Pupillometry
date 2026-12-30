"""is the lash line right? movement of the lash band measured straight from the pictures (4 patches of the open reference frame, best match in every frame), against the movement of the line at the same places. run.py tracker/lidcheck.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lid3d import *
import cv2,pickle
I=lambda f:cv2.GaussianBlur(cv2.imread(os.environ["LASH_DATA"]+"/centreline/mark5/f/%d.png"%f,0)[:1080,:787],(0,0),1.5)
XS=(200,330,460,590);O={}
for c,F in (rt.FF.items() if isinstance(rt.FF,dict) else enumerate(rt.FF)):
    a=11;R=I(F[a]);D=np.full((len(F),4,3),np.nan)
    for j,x in enumerate(XS):
        y=int(topx(F[a],np.array([x]))[0]);y0=max(0,y-20);T=R[y0:y+110,x-65:x+65]
        for i,f in enumerate(F):
            J=I(f);x0=max(0,x-65-60);yy=max(0,y0-60);W_=J[yy:y0+130+260,x0:x+65+60];r=cv2.matchTemplate(W_,T,cv2.TM_CCOEFF_NORMED);_,v,_,p=cv2.minMaxLoc(r);D[i,j]=(p[1]+yy-y0,p[0]+x0-(x-65),v)
    ln=np.array([[topx(f,np.array(XS))-topx(F[a],np.array(XS))] for f in F])[:,0];O[c]=(D,ln);ok=(D[...,2]>.75);op=np.r_[0:18];af=np.r_[32:len(F)]
    def s(ix):k=ok[ix];e=np.abs(ln[ix]-D[ix][...,0]);return "sure %3.0f%% picture moved %5.1f line moved %5.1f wrong by median %4.1f, right-hand patch %5.1f"%(100*k.mean(),np.median(D[ix][...,0][k]) if k.any() else np.nan,np.median(ln[ix][k]) if k.any() else np.nan,np.median(e[k]) if k.any() else np.nan,np.median((ln[ix]-D[ix][...,0])[:,3][k[:,3]]) if k[:,3].any() else np.nan)
    print("clip",c+1,"| before:",s(op),"\n        | after :",s(af))
pickle.dump(O,open(os.environ["LASH_DATA"]+"/tracker/lidcheck.pkl","wb"))
A=[(np.abs(O[c][1]-O[c][0][...,0])[(O[c][0][...,2]>.75)]) for c in O];A=np.concatenate(A);print("all sure patches %d: line wrong by median %.1f px, more than 10 px in %.0f%%"%(len(A),np.median(A),100*(A>10).mean()))
