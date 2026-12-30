"""lash line from the pictures: the open reference frame's line carried by the measured movement of 8 patches along the lash band (matchTemplate). where the match is not sure (blink) the old line stays. python run.py tracker/lidpatch.py = two-frame test on all clips, 3D lid / flat, old line / new line"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lid3d import *
import cv2
XS=np.linspace(110,680,8);PIC=lambda f:cv2.GaussianBlur(cv2.imread(os.environ["LASH_DATA"]+"/centreline/mark5/f/%d.png"%f,0)[:1080,:787],(0,0),1.5)
def moves(fr,f,sure=.75):
    R,J=PIC(fr),PIC(f);o=[]
    for x in XS.astype(int):
        y0=max(0,int(topx(fr,np.array([x]))[0])-20);xa=max(0,x-65);xb=min(787,x+65);T=R[y0:y0+110,xa:xb];x0=max(0,xa-60);yy=max(0,y0-90);r=cv2.matchTemplate(J[yy:y0+320,x0:xb+60],T,cv2.TM_CCOEFF_NORMED);_,v,_,p=cv2.minMaxLoc(r);o.append((p[0]+x0-xa,p[1]+yy-y0,v))
    o=np.array(o);k=o[:,2]>sure
    if k.sum()>=4:                    # one lid: a patch far from the smooth trend of the others is a wrong match
        for a in(0,1):
            if k.sum()<4:break
            q=np.polyfit(XS[k],o[k,a],2 if k.sum()>4 else 1);k&=np.abs(o[:,a]-np.polyval(q,XS))<12
    return o,k
def line(fr,f):
    o,k=moves(fr,f)
    if k.sum()<5:return None,o,k
    q=[np.polyfit(XS[k],o[k,a],2) for a in(0,1)];x=np.arange(-60,850.);lim=np.clip(x,XS[k].min(),XS[k].max());X=x+np.polyval(q[0],lim);Y=topx(fr,x)+np.polyval(q[1],lim);return np.interp(np.arange(787),X,Y),o,k
if __name__=="__main__":
    it=rt.FF.items() if isinstance(rt.FF,dict) else enumerate(rt.FF);Z=[];old=S.K.TOP
    for c,F in it:
        fa=F[11];LA=lashes(fa);P=np.array([p for p,_ in LA]);L0=lidline(fa);sf=S.H[fa];PM=P.copy();PM[...,0]=786-PM[...,0];PM[...,1]+=topx(fa,PM[...,0])-topx(fa,786-PM[...,0])
        X=np.array([raise_(p,s,(A0,0)) for p,s in LA]);XM=np.array([raise_(*dist(p,fa),(A0,0)) for p in PM])
        for i in(35,39,43):
            f=F[i];new,o,k=line(fa,f)
            if new is None:print("clip",c+1,"frame",i+1,"not sure (%d patches)"%k.sum());continue
            dd=tree([rt.res(np.asarray(q["pts"],float),NP) for q in S.C[f]]);r=[pose3(X,dd,L0,f)[0]];keep=np.array(old[f],float).copy();S.K.TOP[f]=new;u0=S.H[f];S.H[f]=u0+float((new-keep).mean());pl=rt.PL[f];rt.PL[f]=np.polyfit(np.arange(787),new[:787],1)
            sc,m=pose3(X,dd,L0,f);FL=flat(P,dd,fa,f);r+=[sc,share(rt.ap(FL,P),dd),pose3(XM,dd,L0,f)[0],share(rt.ap(flat(PM,dd,fa,f),PM),dd)];S.K.TOP[f]=keep;S.H[f]=u0;rt.PL[f]=pl
            mv=np.median(o[k,1]);Z.append((c+1,i+1,mv,*r));print("clip %d frame %d moved %4.0f px, %d patches | 3D old line %.2f | new line: 3D %.2f flat %.2f | mirrored 3D %.2f flat %.2f | turn %.1f %.1f %.1f deg slide %.1f %.1f mm"%(c+1,i+1,mv,k.sum(),*r,*np.degrees(m[:3]),*m[3:]))
    Z=np.array(Z);np.save(os.environ["LASH_DATA"]+"/tracker/lidpatch.npy",Z);C=np.unique(Z[:,0]);M=np.array([Z[Z[:,0]==c].mean(0) for c in C]);print("mean over %d clips: 3D old line %.2f | new line 3D %.2f flat %.2f | mirrored %.2f %.2f"%(len(C),*M[:,3:].mean(0)));print("new line better than old in %d of %d clips; 3D better than flat in %d"%((M[:,4]>M[:,3]).sum(),len(C),(M[:,4]>M[:,5]).sum()))
    b=np.abs(M[:,2])>15;print("lid moved more than 15 px (%d clips): 3D %.2f flat %.2f | less: 3D %.2f flat %.2f"%(b.sum(),*M[b][:,4:6].mean(0),*M[~b][:,4:6].mean(0)))
