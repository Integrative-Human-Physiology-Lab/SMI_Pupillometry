# longer a+b tail and 19 (versions already in hairs.json), dots = dark line measured in the pixels near them, grey = no clear dark line
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from kt3d_ridge import *
FR=(10,16,29,36);T=[]
if __name__=="__main__":
    for h,v in(("A",1),("A",2),("A",3),("F",1)):
        print(PRT[h],"version",v,"share clear beyond the short end:"," ".join("%d:%.0f%%"%(int(f)-42608,100*np.mean((ridge(f,h,v)[3]>.05)[len(rs(HR[f][h][0])):])) for f in HR if int(f)-42608 not in(12,18,28)))
    for n in FR:
        f=str(42608+n);g=cv2.imread(f"f/{f}.png",0)[:,:787];a=np.vstack([np.array(HR[f][h][k],float)-[900,0] for h,k in(("A",3),("B",0),("F",1))]);x0,y0=np.maximum(a.min(0)-40,0).astype(int);x1,y1=np.minimum(a.max(0)+40,[787,1080]).astype(int);s=min(780/(x1-x0),640/(y1-y0))
        c=cv2.resize(cv2.cvtColor(np.clip((g[y0:y1,x0:x1].astype(float)-8)*1.7,0,255).astype(np.uint8),8),None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC);d=c.copy()
        for h,v,k,m in(("A",3,(80,255,255),"a"),("B",0,(80,200,255),"b"),("F",1,(255,120,255),"19")):
            p,q,o,cf=ridge(f,h,v)
            for (x,y),(px,py),t in zip(q,p,cf):
                u=(x,y) if t>.05 else (px,py);cv2.circle(d,(int((u[0]-x0)*s),int((u[1]-y0)*s)),3 if t>.05 else 2,k if t>.05 else (120,120,120),-1,cv2.LINE_AA)
            e=np.array(HR[f][h][0][-1])-[900,0];cv2.circle(d,(int((e[0]-x0)*s),int((e[1]-y0)*s)),9,(255,255,255),2,cv2.LINE_AA);cv2.putText(d,m,(int((p[0,0]-x0)*s)-10,int((p[0,1]-y0)*s)-10),0,.8,k,2,cv2.LINE_AA)
        r=np.zeros((680,1600,3),np.uint8);r[34:34+c.shape[0],:c.shape[1]]=c;r[34:34+c.shape[0],805:805+c.shape[1]]=d;cv2.putText(r,"Clip 2, frame %d"%n,(6,25),0,.8,(255,255,255),2,cv2.LINE_AA);T.append(r)
    cv2.putText(T[0],"white circle = old end, grey = no clear dark line",(805,25),0,.7,(255,255,255),2,cv2.LINE_AA);cv2.imwrite("nets/lash_longer_ab_19.png",np.vstack(T))
