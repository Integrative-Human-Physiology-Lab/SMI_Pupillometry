import pickle,numpy as np,cv2
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
O=pickle.load(open("detect/depth_from_motion.pkl","rb"));D=pickle.load(open("detect/layer_data.pkl","rb"));o=[];K={}
def aff(P,v,g=None):
    B=np.c_[P-P.mean(0),np.ones(len(P))];w=np.ones(len(v))
    for _ in range(8):C=np.linalg.lstsq(B*w[:,None],v*w,rcond=None)[0];r=v-B@C;w=1/np.maximum(1,np.abs(r)/(1.5*np.median(np.abs(r))+1e-9))
    return r
for nm in("mt4a","mt4"):
    P,a,b,t0,F=O[nm];b=b*np.sign(np.corrcoef(a,b)[0,1]);z=(a/a.std()+b/b.std())/2;z=aff(P,z);f=F[t0];K[nm]=(P,z,f)
    im=cv2.createCLAHE(3.,(8,8)).apply(cv2.imread(f"f/{f}.png",0));x0,y0=240,430;S=3;g=cv2.resize(cv2.cvtColor(im[y0:y0+300,x0:x0+512],cv2.COLOR_GRAY2BGR),None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC);h=g.copy();lim=np.percentile(np.abs(z),92)
    for p,v in zip(P,z):cv2.circle(h,tuple(int(q) for q in (p-[x0,y0])*S),4,tuple(int(q) for q in cv2.applyColorMap(np.uint8([[np.clip(127+127*v/lim,0,255)]]),cv2.COLORMAP_TURBO)[0,0]),-1,cv2.LINE_AA)
    o.append(np.vstack([g,h]))
cv2.imwrite("nets/depth_view.png",np.hstack(o))
# do the two stretches (before / after the blink, tracked separately) give the same depth? positions brought together by the lid line + best shift
(P,z,f),(Q,y,g)=K["mt4a"],K["mt4"];X=np.arange(787);Pd=np.c_[P[:,0],P[:,1]-np.interp(P[:,0],X,D[min(D,key=lambda q:abs(q-f))]["lid"])];Qd=np.c_[Q[:,0],Q[:,1]-np.interp(Q[:,0],X,D[min(D,key=lambda q:abs(q-g))]["lid"])];T=cKDTree(Pd);best=[]
for dx in range(-12,13,2):
    for dy in range(-12,13,2):d,i=T.query(Qd+[dx,dy]);best.append((d.clip(0,6).mean(),dx,dy))
m,dx,dy=min(best);d,i=T.query(Qd+[dx,dy]);k=d<3;print("frames",f,g,"shift",dx,dy,"matched points",k.sum(),"of",len(Q));u,v=aff(Q[k],z[i[k]]),aff(Q[k],y[k]);r=spearmanr(u,v)[0]
c=[]
for ex in range(-60,61,10):
    if abs(ex)<20:continue
    d2,i2=T.query(Qd+[dx+ex,dy]);k2=d2<3
    if k2.sum()>60:c.append(round(spearmanr(aff(Q[k2],z[i2[k2]]),aff(Q[k2],y[k2]))[0],2))
print("same depth in both stretches (tilt removed): %.2f | matched to a wrong place 20-60 px along the lid:"%r,c)
