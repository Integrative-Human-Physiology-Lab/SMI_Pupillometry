import lash_strip as S,pickle,numpy as np,cv2
from PIL import Image
K=S.K;RR=pickle.load(open(K.OUT+"band.pkl","rb"));o=[q[3] for q in RR if q[0]==2 and q[2]][0];F=[f for q,f in S.FR if q==2];im=[]
for i in list(range(0,-9,-1))+list(range(-7,0)):
    f=F[49+i];g=cv2.cvtColor(cv2.createCLAHE(3.,(8,8)).apply(cv2.imread(f"f/{f}.png",0)),8)[:,:787];y=int(np.clip(S.H[f]-130,0,680));Z=1.15;a=cv2.resize(g[y:y+400],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC);b=a.copy()
    for k,q in enumerate(o[f][0]):cv2.polylines(b,[((K.toxy(f,q)-[0,y])*Z).round().astype(int)],False,tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(k*47)%180,200,255]]]),cv2.COLOR_HSV2BGR)[0,0]),2,cv2.LINE_AA)
    for c,w in(((0,0,0),5),((255,255,255),2)):cv2.putText(a,"%d frames from the low lid"%abs(i),(10,30),0,.8,c,w,cv2.LINE_AA)
    im.append(Image.fromarray(cv2.cvtColor(np.vstack([a,np.full((6,a.shape[1],3),255,np.uint8),b]),4)))
im[0].save(K.OUT+"follow_clip3.gif",save_all=True,append_images=im[1:],duration=[1400]+[650]*(len(im)-1),loop=0);print(im[0].size,len(im))
