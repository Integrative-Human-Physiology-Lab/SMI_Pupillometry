# faint.py + rules against false marks: stay 55 px above the lower lid and out of the eye corner, stripe taller than wide-ish, its top must hang on a lash or on a strong shadow (gap <= 40 px). Writes v/faintshadow for all frames; test with planted stripes.
import sys,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,faint as A,lash_all as L
def lashm(f):return cv2.dilate(((L.rd(f"v/lashnet2/{f}.png")>60)|(L.rd(f"v/ucs/{f}.png")>60)).astype(np.uint8),np.ones((5,5)))>0
def old(f):q=np.load(f"detect/maps/sb_{f}.npz");return q["shadow"]&~q["lash"]
Z0=A.zone
def zone(f):
    a,b=L.lidband(f);y,x=np.mgrid[0:1080,0:787];return Z0(f)&(y<b[None]-55)&(x<735)
A.zone=zone
def run(f,plant=None):
    on,d,g,b,sd,n=A.detect(f,plant);l=lashm(f);o=old(f)&~l;on&=~l;a,_=L.lidband(f);y=np.arange(1080)[:,None];hang=cv2.dilate((l|o).astype(np.uint8),np.ones((3,3)))>0;reach=cv2.dilate(hang.astype(np.uint8),np.ones((41,15)),anchor=(7,40))>0
    k,Lb,S,_=cv2.connectedComponentsWithStats((on|0).astype(np.uint8));ok=np.zeros(k,bool)
    for i in range(1,k):
        x0,y0,w,h,ar=S[i]
        if ar<150 or h<28 or w>1.6*h:continue
        s=Lb[y0:y0+h,x0:x0+w]==i;top=s[:max(12,h//4)];ok[i]=(reach[y0:y0+h,x0:x0+w][:len(top)]&top).any()
    return ok[Lb],d,g,b,o,l,sd,n
def paint(f,on,d,o,l):
    a=np.repeat(np.clip((L.rd(f"f/{f}.png")-8)*1.7,0,255)[...,None],3,2);w=(.55*o)[...,None];b=a*(1-w)+np.array([255,90,10])*w;w=((.35+np.clip(d/.1,0,.35))*(on&~o))[...,None];b=b*(1-w)+np.array([255,210,40])*w;b[l]=b[l]*.7+np.array([50,190,50])*.3;return b.astype(np.uint8)
if __name__=="__main__":
    import time;t0=time.time();rng=np.random.default_rng(0);y,x=np.mgrid[0:1080,0:787].astype(np.float32);R={};F=[50000,50010,50035,42613,42620,42625,42955,42985,42705,42709,42716,42721,42727]
    for f in F:
        on,d,g,b,o,l,sd,n=run(f);z=zone(f)&~b;up,lo=L.lidband(f)
        for p in(.01,.02,.03,.05):
            for k in range(3):
                for _ in range(60):
                    cx=rng.uniform(260,680);c=l[:,int(cx)];ys=np.nonzero(c)[0]
                    if len(ys)<5:continue
                    y0=ys.max();yy=slice(int(y0+8),int(y0+80));q=(slice(int(y0+8),int(y0+80)),slice(int(cx-14),int(cx+14)))
                    if y0+90<lo[int(cx)]-55 and z[q].mean()>.95 and (on|o)[q].mean()<.05:break
                else:continue
                m=np.exp(-.5*((x-cx-.15*(y-y0))/5.)**2)*np.clip((y-y0+20)/10,0,1)*np.clip((y0+100-y)/20,0,1);h=run(f,1-p*m)[0]&~on;core=(m>.6)&(y>y0+8)&(y<y0+80);R.setdefault(p,[]).append((h[core].mean(),(h&(m<.05)).sum()))
    for p,v in sorted(R.items()):v=np.array(v);print("planted %.0f %% dark: %d tries, found (half of it or more) %.0f %%, mean length found %.0f %%, extra marks elsewhere %.0f px"%(100*p,len(v),100*(v[:,0]>=.5).mean(),100*v[:,0].mean(),np.median(v[:,1])),flush=True)
    os.makedirs("v/faintshadow",exist_ok=True);N=[]
    for c,f in L.V.L:
        on,d,g,b,o,l,sd,n=run(f);im=np.zeros((1080,960,3),np.uint8);im[:,:787]=paint(f,on,d,o,l);cv2.imwrite(f"v/faintshadow/{f}.png",im);e=np.clip(128-(1-g)*1024,0,255);e[b]=60;im=np.zeros((1080,960),np.uint8);im[:,:787]=e;os.makedirs("v/shadowboost",exist_ok=True);cv2.imwrite(f"v/shadowboost/{f}.png",im);N.append((c+1,(on&~o).sum(),n))
    for c in range(1,6):v=np.array([q for q in N if q[0]==c]);print("clip",c,"frames",len(v),"faint px median",np.median(v[:,1]),"frames with none",(v[:,1]==0).sum(),"frames without neighbours",(v[:,2]<4).sum())
    T=[np.hstack([np.repeat(cv2.imread(f"v/shadowboost/{f}.png",0)[:,:787,None],3,2),cv2.imread(f"v/faintshadow/{f}.png")[:,:787]])[400:860] for f in(50010,42613,42623,42985,42709,42716,42721)];cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(T),None,fx=.75,fy=.75,interpolation=3));print("%.0f s"%(time.time()-t0))
