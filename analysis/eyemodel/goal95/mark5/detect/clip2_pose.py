# eye pose per frame for clip 2 with the fullrec method: limbus v6 (or pupil from pupiltop's circle fit) + the two lamp reflections, reference L Scratch f530
import numpy as np,cv2,json
from scipy.optimize import least_squares as LS
I=np.load("../phone_map/full.npz")["42609"];C="C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz"
Z=np.load(C);lx,ly,lr=Z["limbus_x"],Z["limbus_y"],Z["limbus_R"];RL=np.array([lx[48685],ly[48685]]);GR=np.array([[528.26,548.73],[1007.29,519.88]]);PP=np.array([566.30+235,506.17]);PX=68.9
def spot(g,x,y,w):
    x,y=int(x),int(y);c=g[max(0,y-w):y+w,max(0,x-w):x+w].astype(np.float32);t=cv2.morphologyEx(cv2.GaussianBlur(c,(0,0),1),cv2.MORPH_TOPHAT,np.ones((41,41),np.uint8));k,l,s,m=cv2.connectedComponentsWithStats((t>60).astype(np.uint8))
    b=[(s[i,4],m[i]) for i in range(1,k) if 100<=s[i,4]<=1200 and .5<s[i,2]/s[i,3]<2]
    if not b:return None
    a,p=max(b,key=lambda q:q[0]);return [round(float(p[0]+max(0,x-w)),1),round(float(p[1]+max(0,y-w)),1),int(a)]
def pupil(g):      # lower-half gradient edge, circle
    b=cv2.GaussianBlur(g.astype(np.float32),(0,0),2);m=(b<32).astype(np.uint8);k,l,s,ce=cv2.connectedComponentsWithStats(m[:,240:1300]);i=1+np.argmax(s[1:,4]);c=ce[i]+[240,0];P=[]
    for t in np.radians(np.arange(15,166,3)):
        r=np.arange(60,420.);x=c[0]+r*np.cos(t);y=c[1]+r*np.sin(t);ok=(y<1078)&(x>240)&(x<1680);v=cv2.remap(b,x[None].astype(np.float32),y[None].astype(np.float32),1)[0][ok];d=np.gradient(v);j=int(np.argmax(d));P.append((x[ok][j],y[ok][j]))
    P=np.array(P);r=LS(lambda q:np.hypot(P[:,0]-q[0],P[:,1]-q[1])-q[2],[*c,230],loss="soft_l1",f_scale=2);e=np.hypot(P[:,0]-r.x[0],P[:,1]-r.x[1])-r.x[2];return r.x,float(np.median(abs(e)))
O={}
for n in list(range(4,19))+list(range(28,42)):
    g=I[n-1];f=42608+n;p,e=pupil(g);R=spot(g,*((1000,528) if n<20 else (1076,601)),32);L=spot(g,*((525,560) if n<20 else (600,625)),60);o=dict(pupil=p.round(1).tolist(),pupil_res=round(e,2),R=R,L=L,limbus=[round(float(q[f]),1) for q in(lx,ly,lr)])
    dgR=None if R is None else (np.array(R[:2])-GR[1])/PX
    if dgR is not None:
        for nm,c0,ref,D in(("pup",p[:2],PP,9.9),("lim",np.array([lx[f],ly[f]]),RL,10.48)):
            if np.isfinite(c0).all():th=((c0-ref)/PX-dgR)/(D-5.96);T=dgR-5.96*th;o[nm]=dict(gaze=(-np.degrees(th)).round(2).tolist(),T=(-T).round(2).tolist())
    O[n]=o;print(n,o)
json.dump(O,open("detect/clip2_pose.json","w"),indent=0)
