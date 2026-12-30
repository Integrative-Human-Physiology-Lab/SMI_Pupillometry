# do real lashes sit where the 3D shadow layer says the hair is? layer (no lashes used) against the detected lashes at the reference pose, no free shift; slide test and mirrored lashes as controls
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from caster3d import *
def bp(a,s1=1.2,s2=8):return cv2.GaussianBlur(a,(0,0),s1)-cv2.GaussianBlur(a,(0,0),s2)
def lash(c,src):
    fr,_,U,_,_=data(c,30);s=0;w=0
    for f,u in zip(fr,U):
        if np.hypot(*u)>40:continue
        if src=="net":n=np.maximum(cv2.imread(f"v/lashnet2/{f}.png",0),cv2.imread(f"v/ucs/{f}.png",0))[:,:787].astype(np.float32)/255
        else:g=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0)[:,:787].astype(np.float32),(0,0),1.5);n=np.clip(np.log(cv2.GaussianBlur(g,(0,0),14)+5)-np.log(g+5),-.5,.5)
        ly=np.arange(1080)[:,None]-layer.Dt[f]["lid"][None];ok=((ly>5)&(ly<330)&(cv2.imread(f"f/{f}.png",0)[:,:787]<170)).astype(np.float32);n=n*ok;s=s+sh(cv2.resize(n,(394,540),interpolation=3),-u[0],-u[1]);w=w+sh(cv2.resize(ok,(394,540),interpolation=3),-u[0],-u[1])
    a=s/np.maximum(w,1);k=(w>.6*w.max()).astype(np.float32);A=np.zeros((940,600),np.float32);Kk=A.copy();A[200:740,100:494]=bp(a);Kk[200:740,100:494]=k;return A,Kk
def cor(S,W,A,KA,dx,dy):
    M=np.float32([[1,0,dx],[0,1,dy]]);a=cv2.warpAffine(A,M,(600,940));k=(cv2.warpAffine(KA,M,(600,940))>.9)&W
    if k.sum()<1500:return np.nan
    s,t=S[k]-S[k].mean(),a[k]-a[k].mean();return float((s*t).sum()/np.sqrt((s*s).sum()*(t*t).sum()+1e-9))
def go2(a):
    c,ln,h=a;ini();fr,_,U,D,K=data(c,12);C=layer.Dt[fr[0]]["ball"];f0=fr[int(np.hypot(*U.T).argmin())];ref=layer.Dt[f0]["xy"][::60];m=maps(K,poses(U,ref,C),LI[ln],h,C);S,w=learn(D,m,range(len(fr)));W=w>.3*np.percentile(w[w>.5],90);o={}
    for src in("net","dark"):
        A,KA=lash(c,src);G_={(x,y):cor(bp(S,.8),W,A,KA,x,y) for x in range(-40,41,4) for y in range(-40,41,4)};mi=A.copy();mi[:,100:494]=mi[:,100:494][:,::-1];ki=KA.copy();ki[:,100:494]=ki[:,100:494][:,::-1];mr=[cor(bp(S,.8),W,mi,ki,x,y) for x in range(-40,41,8) for y in range(-40,41,8)];z=max(v for k_,v in G_.items() if np.hypot(*k_)<=6);far_=np.array([v for k_,v in G_.items() if np.hypot(*k_)>12]);b=max(G_,key=lambda k_:np.nan_to_num(G_[k_],nan=-9));o[src]=(z,float(np.nanmean(far_)),float(np.nanpercentile(far_,95)),float(np.nanmax(far_)),b,G_[b],float(np.nanmax(mr)))
    return c,ln,h,o,(S,W,int(W.sum()),f0)
if __name__=="__main__":
    J=[(c,l,h) for c in(0,1,4,3) for l,h in(("near",3),("near",3.5),("near",4),("near",5),("far",4),("far",5),("far",6.5))]
    with Pool(3) as P:Z=P.map(go2,J,chunksize=1)
    pickle.dump(Z,open("detect/caster_vs_lash.pkl","wb"))
    for c,l,h,o,x in Z:print("clip %d %-4s %.1f mm area %d"%(c+1,l,h,x[2])," || ".join("%s: in place %+.2f | slid mean %+.2f, 95%% %+.2f, max %+.2f | best at (%d,%d px) %+.2f | mirrored max %+.2f"%(s,*v[:4],v[4][0]*2,v[4][1]*2,v[5],v[6]) for s,v in o.items()))
    ini();T=[]
    for c,l,h,o,x in Z:
        if (l,h)!=("near",3.5) or c==3:continue
        S,W,_,f0=x;g=cv2.createCLAHE(3,(8,8)).apply(cv2.imread(f"f/{f0}.png",0)[:,:787]);g=cv2.cvtColor(g,8);s=np.where(W,S,0)[200:740,100:494];s=cv2.resize(s,(787,1080));r=g.copy();a=np.clip((s-1.5)/4,0,1)[...,None]*.85;r=(r*(1-a)+np.array([60,60,255])*a).astype(np.uint8);q=np.hstack([g,np.full((1080,6,3),255,np.uint8),r]);cv2.putText(q,"clip %d frame %d"%(c+1,f0),(8,400),0,.9,(80,255,255),2);cv2.putText(q,"red = where shadows say hair is (3.5 mm)",(800,400),0,.9,(80,255,255),2);T.append(q[370:800])
    cv2.imwrite("nets/hair_from_shadows.png",np.vstack(T))
