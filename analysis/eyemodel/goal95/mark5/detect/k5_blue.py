# K's shadow in clip 5 fitted to the detector's blue areas (both arms + the gap), sliders of the page. Fit frame 22, check the others. Score = overlap (Dice) in the band region on visible white.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from k5_fit import *
from k5_near import H
Yg,Xg=np.mgrid[:90,:167];XW,YW=Xg*S+X0,Yg*S+Y0;REG=(XW>90)&(XW<330)&(YW>525)&(YW<690);M={}
for g in FR:
    a=cv2.imread(f"v/clumpshadow/{g}.png").astype(int);b=((a[...,0]-a[...,2]>60)&(a[...,0]>a[...,1]+20)).astype(np.float32)[Y0:Y1,X0:X1];gr=((a[...,1]-a[...,2]>40)&(a[...,1]>a[...,0]+40)).astype(np.float32)[Y0:Y1,X0:X1];s=lambda z:cv2.resize(z,(167,90),interpolation=cv2.INTER_AREA)
    M[g]=(cv2.GaussianBlur(s(b),(0,0),1.),(s(gr)<.3)&REG)
def dice(g,k,l,dx=0,mir=0):
    m=np.zeros((90,167),np.uint8)
    for q in th(g,k,l,dx,mir):
        q=q[np.isfinite(q).all(1)]
        if len(q)>1:cv2.polylines(m,[np.round((q-[900+X0,Y0])/S*16).astype(np.int32)],False,255,5,cv2.LINE_AA,4)
    m=cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),1.);t,ok=M[g];out=m[~REG&(YW>560)].sum();return float(2*np.minimum(m,t)[ok].sum()/(m[ok].sum()+t[ok].sum()+out+1e-6))
def job(a):
    l,dx,mir,s=a;r=np.random.default_rng(s);f=42721;C=[(dice(f,k,l,dx,mir),k) for k in [LO+(HI-LO)*r.random(5) if i%3 else np.clip(H+np.array([1.2,1.2,1.2,1.5,4])*r.normal(size=5),LO,HI) for i in range(3000)]];C.sort(key=lambda q:-q[0]);o=[]
    for v,k in C[:8]:
        st=np.array([.8,.8,.8,.8,3.])
        for i in range(400):
            q=np.clip(k+st*r.normal(size=5)*(r.random(5)<.6),LO,HI);w=dice(f,q,l,dx,mir)
            if w>v:v,k=w,q
            if i%100==99:st=st*.55
        o.append((v,np.round(k,1)))
    return (l,dx,mir)+max(o,key=lambda q:q[0])
if __name__=="__main__":
    print("blue pixels in the band per frame",{g-42699:int((M[g][0]*M[g][1]).sum()) for g in FR});pr=lambda k,l,dx=0,mir=0:" ".join("%d:%.2f"%(g-42699,dice(g,k,l,dx,mir)) for g in FR)
    print("his setting near:",pr(H,"near"))
    with Pool(6) as P:R=P.map(job,[(l,0,0,s) for l in("near","far","temporal") for s in(0,1)]+[(l,dx,0,0) for l in("near","far") for dx in(45,-45,90,-90)]+[(l,0,1,0) for l in("near","far")],chunksize=1)
    for l,dx,mir,v,k in R:print("%-8s shift %4d mirror %d | %.2f"%(l,dx,mir,v),k.tolist(),"| others",pr(k,l,dx,mir))
    b={l:max((r for r in R if r[0]==l and r[1]==0 and r[2]==0),key=lambda r:r[3]) for l in("near","far")};f=42721;v=cv2.imread(f"v/clumpshadow/{f}.png");g=cv2.imread(f"f/{f}.png",0).astype(float);z=2;x0,y0,x1,y1=60,430,480,720;c=cv2.resize(cv2.cvtColor(np.clip((g-8)*1.7,0,255).astype(np.uint8),8)[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=2);w=cv2.resize(v[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=2);T=[]
    for n,l,k,i in(("detector (blue = shadow)","near",None,w),("your setting, near","near",H,c),("fitted to the blue, near","near",b["near"][4],c),("fitted to the blue, far","far",b["far"][4],c)):
        e=i.copy()
        if k is not None:
            for q in th(f,k,l):q=q[np.isfinite(q).all(1)];cv2.polylines(e,[np.round((q-[900+x0,y0])*z).astype(np.int32)],False,(255,220,60),2,16)
        cv2.putText(e,n,(8,24),0,.7,(0,0,0),4,16);cv2.putText(e,n,(8,24),0,.7,(80,255,255),2,16);T.append(e)
    cv2.imwrite("nets/k_shadow_fit_to_blue.png",np.vstack([np.hstack(T[:2]),np.hstack(T[2:])]))
