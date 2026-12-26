from band2 import go;from caster import *
from clump3d import C as CI,IDS,castH,x0,x1,y0,y1
q=[2.4,6,-1.2,-1]
print("Valentin's heights, nothing refitted: mean distance of band 2 to each lash's shadow, all frames")
A=[]
for l,P in Cn.items():
    if min(np.hypot(*np.diff(P[42716][[0,-1]],axis=0).T))<35 or P[42716][:,0].min()>700:continue
    A.append((np.mean([err(BD["band 2"][f],go(P,q,f)) for f in FIT+TEST]),l))
print([(round(a,1),l) for a,l in sorted(A)[:6]])
R=[]
def Hm(p0):u=(p0[:,0]-x0)/(x1-x0);v=(p0[:,1]-y0)/(y1-y0);return np.maximum(2.4+3.6*v-4.8*v*(1-v)+.4*(u-.5),0)
for f in(42710,42716,42722):
    a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);X=(170,470,680,790);a=cv2.resize(a[X[1]:X[3],X[0]:X[2]],None,fx=1.9,fy=1.9,interpolation=2);b=a.copy();k=lambda p:((np.asarray(p)-X[:2]+.5)*1.9).astype(np.int32)
    for l,c in(("my 18",(255,120,255)),("my ?12",(80,220,255))):
        s=go(Cn[l],q,f);cv2.polylines(b,[k(Cn[l][f])],0,c,1,16)
        if np.isfinite(s).all():cv2.polylines(b,[k(s)],0,c,3,16)
        cv2.putText(b,l[3:],tuple(int(v) for v in k(Cn[l][f])[-1]),0,.7,c,2,16)
    cv2.putText(a,str(f),(8,26),0,.8,(255,255,255),2);R.append(np.hstack([a,b]))
cv2.imwrite("nets/chk.png",np.vstack(R))
