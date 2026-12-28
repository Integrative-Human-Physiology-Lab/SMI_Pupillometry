# where does the eye look straight at the camera? iris (limbus) width against its place: width = 2 a cos(turn), place = B + k*10.48*sin(turn). Largest where place = ball centre B.
import json,numpy as np,cv2
from scipy.optimize import least_squares
Z=np.load("detect/gaze_frames.npz");F=Z["f"].tolist();I=dict(zip(F,Z["I"]))
Zf=np.load("../../../fullrec/frames.npz",allow_pickle=True)["pupil_full"]
def pupil(a):
    b=cv2.medianBlur(np.minimum(a,190).astype(np.uint8),7);b[:,:240]=255;b[:,1680:]=255;m=(b<34).astype(np.uint8);m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((25,25)));k,L,S,C=cv2.connectedComponentsWithStats(m)
    if k<2:return None
    i=1+int(S[1:,4].argmax());c,_=cv2.findContours((L==i).astype(np.uint8),0,1);h=cv2.convexHull(max(c,key=len));(x,y),r=cv2.minEnclosingCircle(h);return x,y,S[i,2]/2
def limb(a,p):
    # arcs at the 3 and 9 o'clock side: for each row near the pupil row, radial grey step iris -> white; robust ellipse half width with fixed vertical centre
    g=cv2.GaussianBlur(np.minimum(a,200).astype(np.float32),(0,0),6);o={}
    for s in(-1,1):
        E=[]
        for t in np.radians(np.arange(-28,41,2.)):
            r=np.arange(max(p[2]+60,300),470.);x=p[0]+s*r*np.cos(t);y=p[1]+r*np.sin(t);ok=(x>240)&(x<1680)&(y>0)&(y<1079)
            if ok.sum()<100:continue
            v=cv2.remap(g,x[ok][None].astype(np.float32),y[ok][None].astype(np.float32),1)[0];d=np.convolve(np.gradient(v),np.ones(25)/25,"same")[12:-12];i=int(d.argmax())
            if d[i]>.25 and 3<i<len(d)-4:E.append((x[ok][12+i],y[ok][12+i]))
        o[s]=np.array(E)
    return o
O=[]
for f in F:
    a=I[f];p=pupil(a)
    if p is None or p[2]<120:continue
    o=limb(a,p)
    if min(len(o[-1]),len(o[1]))<10:continue
    P=np.vstack([o[-1],o[1]])
    # ellipse: vertical half axis free but tied to 395 +- 12 (one real iris), centre x,y, half width
    r=least_squares(lambda q:np.r_[(np.sqrt(((P[:,0]-q[0])/q[2])**2+((P[:,1]-q[1])/q[3])**2)-1)*q[2],(q[3]-395)/6],[p[0],p[1],390,395],loss="soft_l1",f_scale=4);q=r.x;res=np.median(np.abs(r.fun[:-1]))
    if res<5:O.append((f,*q,p[0],p[1],res))
O=np.array(O);print("frames measured",len(O));np.save("detect/limbus_width.npy",O)
b=np.round(O[:,1]/20)*20
for v in np.unique(b):
    s=O[b==v];print("iris at x %4d: n %3d half width %.1f +- %.1f (height %.0f), pupil x %.0f"%(v,len(s),np.median(s[:,3]),s[:,3].std(),np.median(s[:,4]),np.median(s[:,5])))
k=57.4*10.48
def fit(O):
    m=lambda q:q[1]*np.sqrt(np.maximum(1-((O[:,1]-q[0])/k)**2,.1));r=least_squares(lambda q:m(q)-O[:,3],[880,395],loss="soft_l1",f_scale=3);return r.x
B=[fit(O[np.isin(np.arange(len(O))//8,np.random.default_rng(i).integers(0,len(O)//8+1,len(O)//8+1))]) for i in range(100)];print("ball centre (raw x), full iris half width:",fit(O).round(1),"range",np.percentile([v[0] for v in B],[2.5,97.5]).round(0))
for c in(784,850,920,980):print("if the centre is",c,"rms px %.1f"%np.sqrt(np.mean([(lambda e:e)(q-np.median(O[:,3]/np.sqrt(1-((O[:,1]-c)/k)**2))*np.sqrt(1-((x-c)/k)**2))**2 for x,q in O[:,[1,3]]])))
T=[]
for f in [O[O[:,1].argmin(),0],O[O[:,1].argmax(),0]]:
    q=O[O[:,0]==f][0];im=cv2.cvtColor(np.minimum(I[int(f)],220).astype(np.uint8),8);cv2.ellipse(im,(int(q[1]),int(q[2])),(int(q[3]),int(q[4])),0,0,360,(80,255,255),2,16);o=limb(I[int(f)],pupil(I[int(f)]))
    for s in o.values():[cv2.circle(im,(int(u),int(v)),5,(80,80,255),-1) for u,v in s]
    T.append(im[:,235:1690])
cv2.imwrite("nets/chk.png",cv2.resize(np.hstack(T),None,fx=.6,fy=.6,interpolation=3))
