# Valentin #154: single strands instead of blobs. dark ridges -> skeleton -> cut at junctions -> pieces joined where they run on smoothly; a crossing point belongs to BOTH strands; pieces that run along the lid (its dark margin) are dropped.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import lid_means_fit as L,numpy as np,cv2,itertools,pickle
from skimage.morphology import skeletonize,remove_small_objects
from scipy.ndimage import label,convolve
S=2;X0,X1,Y0=190,787,380
def ridges(i):
    A=np.nan_to_num(L.M[L.FR[i]]["mean"]).astype(np.float32);bad=~np.isfinite(L.M[L.FR[i]]["mean"]);g=np.log(A+4);g[bad]=np.median(g[~bad]);g=cv2.resize(g,None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC);R=np.zeros_like(g);TH=np.zeros_like(g)
    for s in(3.,4.5,6.5,9.):
        b=cv2.GaussianBlur(g,(0,0),s);xx=cv2.Sobel(b,cv2.CV_32F,2,0,ksize=3)*s*s/4;yy=cv2.Sobel(b,cv2.CV_32F,0,2,ksize=3)*s*s/4;xy=cv2.Sobel(b,cv2.CV_32F,1,1,ksize=3)*s*s/4;t=np.sqrt((xx-yy)**2/4+xy**2);l1=(xx+yy)/2+t;l2=(xx+yy)/2-t;r=np.where(l1>0,l1-np.abs(l2),0);k=r>R;R[k]=r[k]
    d=cv2.dilate(bad.astype(np.uint8),np.ones((9,9)));R[cv2.resize(d,(R.shape[1],R.shape[0]),interpolation=cv2.INTER_NEAREST)>0]=0;return R
def strands(i,hi=.075,lo=.035,minlen=34,ang=38):
    R=ridges(i);lid=np.interp(np.arange(787*S)/S,np.arange(787),L.lid[i]);yy=np.arange(R.shape[0])[:,None]/S;zone=(yy>lid[None]-45)&(yy<lid[None]+260)&(yy<760);zone[:,:X0*S]=0;zone[:,775*S:]=0
    m=(R>lo)&zone;lb,n=label(m,np.ones((3,3)));ok=np.unique(lb[(R>hi)&zone]);m=np.isin(lb,ok[ok>0]);sk=skeletonize(m);nb=convolve(sk.astype(int),np.ones((3,3)),mode="constant")*sk-sk;J=cv2.dilate(((nb>=3)&sk).astype(np.uint8),np.ones((3,3)))>0;seg,n=label(sk&~J,np.ones((3,3)));P=[]
    for q in range(1,n+1):
        yx=np.argwhere(seg==q)
        if len(yx)<6:continue
        st=set(map(tuple,yx));dg=lambda p:[(p[0]+a,p[1]+b) for a in(-1,0,1) for b in(-1,0,1) if(a or b) and (p[0]+a,p[1]+b) in st];e=[p for p in st if len(dg(p))<=1];c=min(e or st);o=[c];seen={c}
        while True:
            z=[p for p in dg(o[-1]) if p not in seen]
            if not z:break
            z.sort(key=lambda p:abs(p[0]-o[-1][0])+abs(p[1]-o[-1][1]));seen.update(z);o.append(z[0])
        o=np.array(o,float)[:,::-1]/S;o=o if o[0,1]<=o[-1,1] else o[::-1]
        if len(o)>=6:P.append(o)
    def dirn(p,end):q=p[-14:] if end else p[:14];v=q[-1]-q[0];return v/np.hypot(*v)
    lslope=np.gradient(np.interp(np.arange(787),np.arange(787),cv2.GaussianBlur(L.lid[i].astype(np.float32)[None],(0,0),15)[0]))
    def alonglid(p):
        v=p[-1]-p[0];x=int(np.clip(p[:,0].mean(),0,786));t=np.array([1,lslope[x]]);a=np.degrees(np.arccos(min(1,abs(v@t)/np.hypot(*v)/np.hypot(*t))));return a<28 and (p[:,1]-L.lid[i][p[:,0].astype(int).clip(0,786)]).mean()<70
    P=[p for p in P if not alonglid(p)]
    # joins: end of a piece -> start of another, both pointing on
    CJ=[]
    for a,b in itertools.permutations(range(len(P)),2):
        g=P[b][0]-P[a][-1];d=np.hypot(*g)
        if d>16 or g[1]<-4:continue
        da,db=dirn(P[a],1),dirn(P[b],0);t=np.degrees(np.arccos(np.clip(da@db,-1,1)));t2=np.degrees(np.arccos(np.clip(da@(g/max(d,1e-6)),-1,1))) if d>4 else 0
        if t<ang and t2<ang+12:CJ.append((t+.5*t2+d,a,b))
    nx={};pv={}
    for c,a,b in sorted(CJ):
        if a not in nx and b not in pv:nx[a]=b;pv[b]=a
    # a piece shared by a crossing: loose ends run on through it
    out=[]
    for a in range(len(P)):
        if a in pv:continue
        c=[a]
        while c[-1] in nx and nx[c[-1]] not in c:c.append(nx[c[-1]])
        if c[-1]==a or True:
            alt=[z for z in sorted(CJ) if z[1]==c[-1] and c[-1] not in nx and z[2] not in c]
            if alt:
                c.append(alt[0][2])
                while c[-1] in nx and nx[c[-1]] not in c:c.append(nx[c[-1]])
        out.append(np.vstack([P[z] for z in c]))
    f=[]
    for p in out:
        s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]
        if s[-1]<minlen or p[-1,1]-p[0,1]<.45*s[-1]:continue
        n=max(12,int(s[-1]/3));q=np.c_[[np.interp(np.linspace(0,s[-1],n),s,p[:,k]) for k in(0,1)]].T;e=np.pad(q,((6,6),(0,0)),mode="reflect",reflect_type="odd");f.append(cv2.GaussianBlur(e.astype(np.float32),(1,0),0,sigmaX=1e-3,sigmaY=2.)[6:-6] if False else np.c_[[np.convolve(e[:,k],np.hanning(9)/np.hanning(9).sum(),"same")[6:-6] for k in(0,1)]].T)
    return f,R
if __name__=="__main__":
    o=[]
    for i in(2,5):
        f,R=strands(i);M=np.nan_to_num(L.M[L.FR[i]]["mean"]).clip(0,255).astype(np.uint8);a=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(M),cv2.COLOR_GRAY2BGR)[420:760,X0:787];a=cv2.resize(a,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC);c=a.copy()
        for n,p in enumerate(sorted(f,key=lambda p:p[0,0])):
            h=(n*67)%180;col=tuple(int(t) for t in cv2.cvtColor(np.uint8([[[h,170,255]]]),cv2.COLOR_HSV2BGR)[0,0]);z=((p-[X0,420])*2).round().astype(np.int32);cv2.polylines(c,[z],False,(0,0,0),5,cv2.LINE_AA);cv2.polylines(c,[z],False,col,2,cv2.LINE_AA);t=z[-1];cv2.putText(c,str(n+1),(int(t[0])+4,int(t[1])+14),0,.6,(0,0,0),4,cv2.LINE_AA);cv2.putText(c,str(n+1),(int(t[0])+4,int(t[1])+14),0,.6,col,2,cv2.LINE_AA)
        o.append(np.vstack([a,c]));print("lid height",i,"strands",len(f))
    cv2.imwrite("nets/strands.png",np.hstack(o))
