# faint shadow detector (#136). 1 neighbour frames lined up on the lashes and averaged (noise down). 2 lashes and glints masked, divided by the smooth brightness around. 3 stripe filter: long narrow windows at many directions within 55 deg of vertical and 3 widths, dark middle against BOTH sides. 4 score = darkness / its noise, noise measured from odd minus even frames. 5 kept if score > Z, darker than MIN, long enough.
import sys,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,lash_all as L
from faint_look import rel,fill
from sd_final import white,P_
OFF=(-3,-2,-1,0,1,2,3);Z=4.;MIN=.010;WID=(4,8,14);ANG=np.arange(-55,56,11)
def ker(a,w,l):                  # returns middle, left, right windows (unit sum), a = degrees from vertical
    n=int(l+4*w)|1;c=n//2;y,x=np.mgrid[-c:c+1,-c:c+1].astype(np.float32);t=np.radians(a);u=x*np.cos(t)-y*np.sin(t);v=x*np.sin(t)+y*np.cos(t);g=np.exp(-.5*(v/(l/3.5))**2)*(np.abs(v)<l*.5+w);k=lambda m:(lambda q:q/q.sum())(g*np.exp(-.5*((u-m)/(w*.5))**2));return k(0),k(-1.7*w),k(1.7*w)
K=[(w,a)+ker(a,w,44+2*w) for w in WID for a in ANG]
def load(f,plant=None):
    F=[]
    for d in OFF:
        if L.CL.get(f+d)!=L.CL[f]:continue
        r=rel(f,f+d)
        if r is not None:F.append((d,r[0]*(1 if plant is None else plant),r[1]))
    return F
def stack(F,odd=None):
    G=0;W=0
    for d,g,b in F:
        if odd is not None and d%2!=odd:continue
        w=(~b).astype(np.float32);G=G+g*w;W=W+w
    n=sum(1 for d,_,_ in F if odd is None or d%2==odd);bad=W<max(1,.4*n);g=np.where(bad,0,G/np.maximum(W,1));return np.where(bad,0,g/np.maximum(fill(g,bad,34),1)).astype(np.float32),bad
def filt(g,bad,S=2):
    ok=cv2.resize((~bad).astype(np.float32),None,fx=1/S,fy=1/S,interpolation=3);q=cv2.resize(np.where(bad,0,g),None,fx=1/S,fy=1/S,interpolation=3);o=[]
    for w,a,*k in K:
        r=[]
        for m in k:
            m=cv2.resize(m,None,fx=1/S,fy=1/S,interpolation=3);m=m/m.sum();n=cv2.filter2D(ok,-1,m,borderType=cv2.BORDER_CONSTANT);r.append(np.where(n>.45,cv2.filter2D(q,-1,m,borderType=cv2.BORDER_CONSTANT)/np.maximum(n,1e-3),np.nan))
        o.append(np.minimum(r[1],r[2])-r[0])
    return np.array(o)
def zone(f):
    a,b=L.lidband(f);sm=np.nanmedian(P_[max(f-1,0):f+2],0);w,ir,dk,_,_=white(L.rd(f"f/{f}.png").astype(np.uint8),f,sm,a,b);return w&~ir
def detect(f,plant=None):
    F=load(f,plant);g,b=stack(F);R=filt(g,b);z=cv2.resize(zone(f).astype(np.uint8),(R.shape[2],R.shape[1]),interpolation=0)>0;R=np.where(z[None],R,np.nan)
    if len(F)>=4:
        g0,b0=stack(F,0);g1,b1=stack(F,1);D=(filt(g0,b0)-filt(g1,b1))/2;D=np.where(z[None],D,np.nan);sd=1.48*np.nanmedian(np.abs(D),(1,2))
    else:sd=np.nanstd(R,(1,2))*.6
    sd=np.maximum(sd,.0015);s=np.nan_to_num(R/sd[:,None,None],nan=-9);i=s.argmax(0);sc=s.max(0);d=np.take_along_axis(np.nan_to_num(R),i[None],0)[0];on=(sc>Z)&(d>MIN);n,Lb,St,_=cv2.connectedComponentsWithStats(on.astype(np.uint8),connectivity=8)
    ok=np.zeros(n,bool);ok[1:]=(St[1:,3]>=16)&(St[1:,4]>=60);on=ok[Lb];up=lambda a:cv2.resize(a.astype(np.float32),(787,1080),interpolation=1);return up(on)>.5,up(np.where(on,d,0)),g,b,np.median(sd),len(F)
def paint(f,on,d,old,lash):
    a=np.repeat(np.clip((L.rd(f"f/{f}.png")-8)*1.7,0,255)[...,None],3,2);w=(np.clip(.35+d/.08,0,.8)*on)[...,None];b=a*(1-w)+np.array([255,190,40])*w;w=(.6*old)[...,None];b=b*(1-w)+np.array([255,90,10])*w;b[lash]=b[lash]*.7+np.array([50,190,50])*.3;return b.astype(np.uint8)
if __name__=="__main__":
    T=[]
    for f in(50010,42613,42623,42709,42716,42721):
        on,d,g,b,sd,n=detect(f);q=np.load(f"detect/maps/sb_{f}.npz");old=q["shadow"]&~q["lash"];p=paint(f,on,d,old,q["lash"]);e=np.clip(128-(1-g)*1024,0,255);e[b]=60;e=np.repeat(e[...,None],3,2).astype(np.uint8);print("clip",L.CL[f]+1,f,"frames",n,"noise %.2f %%"%(100*sd),"| old shadow px",old.sum(),"new faint px outside old",(on&~old).sum());T.append(np.hstack([np.repeat(np.clip((L.rd(f"f/{f}.png")-8)*1.7,0,255)[...,None],3,2).astype(np.uint8),e,p])[400:860])
    cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(T),None,fx=.62,fy=.62,interpolation=3))
