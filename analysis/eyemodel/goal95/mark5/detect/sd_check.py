# checks of sd_v2: (1) false alarms on frames with the lid clearly higher that were not used for the lit level; (2) is a stripe in the picture itself or only in the lit level? (3) does it move with the lid (shadow) or not (mark on the eye / lit level)?
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_v2 import *
L,m,c=lit2(42700,42739);used=set(c.tolist());op=np.nanmax(OP[42700:42739]);r=np.random.default_rng(5)
ys,xs=slice(158,195),slice(225+int(330/4),225+int(620/4))      # quarter px: white below the lashes, crop x 330-620, y 632-780
i=np.where(np.isfinite(P).all(1)&(OP>.9)&(P[:,0]<840)&(np.hypot(P[:,0]-1230,0)>388+0))[0];i=np.array([k for k in r.choice(i,3000,False) if k not in used and not 41200<k<44240][:400]);F=[]
for k in i:
    q=cv2.GaussianBlur(np.asarray(Q[k]).astype(np.float32),(0,0),.7)/L;w=q[ys,xs];b=np.hypot(XX[ys,xs]-P[k,0]/4,YY[ys,xs]-P[k,1]/4)<118;w=np.where(b,np.nan,w);w=w/np.nanpercentile(w,75);F.append([np.nanmean(1-w>t) for t in(.03,.05,.08)])
F=np.array(F);print("false alarms, open lid, %d frames: share of the white called > 3 / 5 / 8 %% darker: median %s, worst tenth %s"%(len(F),np.round(np.nanmedian(F,0),3),np.round(np.nanpercentile(F,90,axis=0),3)))
U=up(L)
for y0,y1 in((650,690),(700,740),(745,775)):
    print("rows %d-%d, darkness %% by crop x 340..620 step 20 (frame light map | raw picture against its own neighbours | lit level against its own neighbours)"%(y0,y1))
    x=np.arange(340,621,20);loc=lambda a:100*(1-cv2.GaussianBlur(a[None].astype(np.float32),(0,0),6)[0]/cv2.GaussianBlur(a[None].astype(np.float32),(0,0),45)[0])
    print("   lit level     ",loc(np.nanmean(U[y0:y1],0))[x].round(0).astype(int).tolist())
    for f in(42705,42709,42713,42716,42721,42723):
        X,D,la,eye=detect(f,U);d=np.where(eye,D,np.nan)[y0:y1];g=cv2.medianBlur(cv2.imread(f"f/{f}.png",0)[:,:787],5)[y0:y1].astype(np.float32).mean(0);print("   %2d light %s | raw %s"%(f-42699,(100*np.array([np.nanmean(d[:,a-6:a+7]) for a in x])).round(0).tolist(),loc(g)[x].round(0).astype(int).tolist()))
