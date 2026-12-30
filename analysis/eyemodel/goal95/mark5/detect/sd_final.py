# shadow detector for all clips: sd_label2 + where the white of the eye is: upper lid border and lower lid line found as smooth paths, pupil and iris (with its border) from the pupil track. Shadow is only claimed on the white.
import sys,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import sd_label as S1
from sd_label2 import *
from sd_all import tex,mt
P_=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/frames.npz")["pupil_full"]
def path(c,sm=2.,st=6):          # best smooth left-to-right path through cost image c (rows x cols), lower = better
    h,w=c.shape;A=c[:,0].copy();B=np.zeros((h,w),int)
    for i in range(1,w):
        o=np.stack([np.roll(A,k)+sm*abs(k)*.01+(1e6 if 0 else 0) for k in range(-st,st+1)]);j=o.argmin(0);B[:,i]=j-st;A=o[j,np.arange(h)]+c[:,i]
    y=int(A.argmin());r=[y];cost=A[y]/w
    for i in range(w-1,0,-1):y=int(np.clip(y-B[y,i],0,h-1));r.append(y)
    return np.array(r[::-1]),cost
def lids(g):
    z=cv2.GaussianBlur(np.minimum(cv2.medianBlur(g,5),190).astype(np.float32),(0,0),4)[::4,::6]      # 270 x 132
    up=np.roll(z,4,0);dn=np.roll(z,-5,0);c=-np.clip((up-dn)/40,0,2);c[:45]=0;c[195:]=0;c+=np.where(up<75,.6,0);a,ca=path(c,3.);d=(np.roll(z,6,0)+np.roll(z,-6,0))/2-z;return np.interp(np.arange(787),np.arange(132)*6,a*4.),np.clip(d/10,-.5,1.)
def lower(L):                    # one lower lid line per clip: mean over the third of frames with the highest upper lid
    h=np.array([np.mean(a[300:700]) for a,_ in L]);o=np.argsort(h)[:max(5,len(L)//3)];d=np.mean([L[i][1] for i in o],0);yy=np.arange(270)[:,None];c=-d+.006*np.clip(yy-185,0,None);c[:180]=1.5;c[240:]=1.5;b,cb=path(c,3.,3);return np.interp(np.arange(787),np.arange(132)*6,b*4.),cb
def white(g,f,sm,a,b):
    y=np.arange(1080)[:,None];x=np.arange(787)[None];m=(y>a[None]+6)&(y<b[None]-22);px,py=sm-np.array([900,0]);iris=np.hypot(x-px,y-py)<398 if np.isfinite(px) else np.zeros(m.shape,bool);dk=cv2.morphologyEx((cv2.GaussianBlur(g.astype(np.float32),(0,0),3)<22).astype(np.uint8),cv2.MORPH_OPEN,np.ones((25,25)))>0
    return m&~dk,iris,dk,a,b
def run(ids,g):
    Q={f:parts(g[f]) for f in ids};X={f:tex(g[f]) for f in ids};lid={};I={};LL=[lids(g[f]) for f in ids];low,cb=lower(LL)
    for f,(a_,_) in zip(ids,LL):
        sm=np.nanmedian(P_[max(f-1,0):f+2],0);w,ir,dk,a,b=white(g[f],f,sm,a_,low);I[f]=(w,ir,dk,a,b);lid[f]=float(np.mean(a[300:700]));q=Q[f];q["bad"]=q["bad"]|~w;q["lash"]=q["lash"]&w;q["s"]=np.where(w,q["s"],0)
    E={f:cv2.GaussianBlur(np.where(I[f][1],0,np.clip(Q[f]["d"],0,.35)).astype(np.float32),(0,0),3) for f in ids};PR={}
    def pair(a,b):
        if (a,b) not in PR:
            y0=int(np.clip(np.median(I[a][3][250:600])-10,90,700));PR[a,b]=mt(E[a],E[b],y0,min(y0+190,980),230,700,20,70)
        return PR[a,b]
    M={}
    for f in ids:
        l={f:0.}
        for k in ids:
            if 0<abs(k-f)<=3:
                p=pair(f,k)
                if p[2]>.5:l[k]=float(p[1])
        M[f]=memory(f,Q,l,list(l))
    O={}
    for f in ids:Q[f]["lash"]=M[f]
    for f in ids:
        l={f:0.}
        for k in ids:
            if k!=f and abs(k-f)<=25:
                dx,dy,v=mt(X[f],X[k],690,790,120,540,8,8)
                if v>.35 and abs(dx)<=2 and abs(dy)<=2:
                    p=pair(f,k)
                    if p[2]>.55 and abs(p[1])>=18:l[k]=float(p[1])
        st,n=still2(f,Q,l,list(l));sh=shadow(f,Q,st|I[f][1]);O[f]=(sh,st&~I[f][1],n,I[f],lid[f])
    return Q,O
def draw(g,q,o):
    a,b=paint(g,q,o[0],o[1],"");
    for y,c in((o[3][3],(200,120,255)),(o[3][4],(200,120,255))):cv2.polylines(b,[np.stack([np.arange(787),y],1).astype(np.int32)],False,c,1,16)
    return a,b
if __name__=="__main__":
    import views as V
    C={}
    for c,f in V.L:C.setdefault(c,[]).append(f)
    os.makedirs("v/shadowbelow",exist_ok=True)
    for c in [int(a) for a in sys.argv[1:]] or list(C):
        ids=C[c];g={f:cv2.imread(f"f/{f}.png",0)[:,:787] for f in ids};Q,O=run(ids,g)
        for f in ids:
            a,b=draw(g[f],Q[f],O[f]);o=np.zeros((1080,960,3),np.uint8);o[:,:787]=b;cv2.imwrite(f"v/shadowbelow/{f}.png",o);np.savez_compressed(f"detect/maps/sb_{f}.npz",shadow=O[f][0],lash=Q[f]["lash"],still=O[f][1],s=Q[f]["s"].astype(np.float16))
        l=[O[f][4] for f in ids];print("clip",c+1,"| lid border %.0f to %.0f px, biggest step %.0f"%(min(l),max(l),np.abs(np.diff(l)).max()),"| frames without still test",sum(O[f][2]<2 for f in ids),flush=True)
        p=[ids[int(i)] for i in np.linspace(0,len(ids)-1,8)];cv2.imwrite(f"nets/chk_c{c}.png",np.vstack([np.hstack([cv2.resize(np.hstack([cv2.cvtColor(np.clip((g[f].astype(float)-8)*1.7,0,255).astype(np.uint8),8),cv2.imread(f"v/shadowbelow/{f}.png")[:,:787]])[330:900],None,fx=.55,fy=.55,interpolation=3) for f in p[i:i+2]]) for i in(0,2,4,6)]))
