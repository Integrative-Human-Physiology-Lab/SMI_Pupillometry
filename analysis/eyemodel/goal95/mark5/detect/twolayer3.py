# (1) picture: real streaks of unseen frames next to the prediction. (2) does the shadow layer look like the lashes (never used)? slide the lash picture over the layer, with stretch and shear; compare the best match with the lashes of other clips / mirrored lashes
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from twolayer import *
import twolayer as T2
O0={o["c"]:o for o in pickle.load(open("detect/twolayer.pkl","rb"))};BG={0:(1,1.3),1:(1,1.7),4:(1,1.2)}
def data(c,far=20):
    o=O0[c];D=[];K=[]
    for f in o["fr"]:
        d=layer.Dt[f];m=np.ones((540,394),np.uint8);x,y=np.clip(d["xy"].astype(int)//2,0,[393,539]).T;m[y,x]=0;q=cv2.distanceTransform(cv2.erode(m,np.ones((3,3))),2,5)*2;D.append(d["D"].astype(np.float32));K.append(((d["ok"]>0)&(q>far)).astype(np.float32))
    return o["fr"],o["U"]*BG[c],o["U"],D,K
def lashmap(c):   # mean fine lash picture in lid coordinates
    fr,_,U,_,_=data(c);s=0;w=0
    for f,u in zip(fr,U):
        n=np.maximum(cv2.imread(f"v/lashnet2/{f}.png",0),cv2.imread(f"v/ucs/{f}.png",0))[:,:787].astype(np.float32)/255;d=layer.Dt[f];yy=np.arange(1080)[:,None]-d["lid"][None];n[(yy<-5)|(yy>330)]=0;n=cv2.resize(n,(394,540),interpolation=3);s=s+sh(n,-u[0],-u[1]);w+=1
    s=s/w;return cv2.GaussianBlur(s,(0,0),1.2)-cv2.GaussianBlur(s,(0,0),8)
def match(S,Kw,A):
    """best weighted correlation of the layer with the lash picture under shift, vertical stretch, shear"""
    ys,xs=np.nonzero(Kw>0);y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1;s=S[y0:y1,x0:x1];k=(Kw[y0:y1,x0:x1]>0).astype(np.float32);sm=(s*k).sum()/k.sum();s=(s-sm)*k;ns=np.sqrt((s*s).sum());b=(-9,)
    for st in(.8,1,1.25,1.6,2):
        for hr in(-.6,-.3,0,.3,.6):
            M=np.float32([[1,hr,200-hr*270],[0,st,300-st*270+60]]);a=cv2.warpAffine(A,M,(794,900));n=cv2.matchTemplate(a,s,cv2.TM_CCORR);w1=cv2.matchTemplate(a,k,cv2.TM_CCORR);w2=cv2.matchTemplate(a*a,k,cv2.TM_CCORR);N=k.sum();v=np.maximum(w2-w1*w1/N,1e-3);c=n/(ns*np.sqrt(v));cov=v/N;c[cov<.25*np.percentile(cov,90)]=-1
            # shadow must fall 40-330 px below its lash, <= 200 px sideways
            i=np.unravel_index(c.argmax(),c.shape)
            if c[i]>b[0]:b=(float(c[i]),st,hr,int(i[1]),int(i[0]))
    return b
def nul(a):
    c,q=a;ini();fr,M,U,D,K=data(c);B,S=solve(D,K,M*0,M,use=(0,1));w=sum(sh(k,-m[0],-m[1]) for k,m in zip(K,M));Kw=(w>.35*w.max()).astype(np.float32);A=lashmap(q[0]);A=A[:,::-1].copy() if q[1] else A;return c,q,match(S,Kw,A)
if __name__=="__main__":
    ini();W_=[]
    for c,ks in((0,(1,2)),(4,(1,2))):
        fr,M,U,D,K=data(c);n=len(fr);bl=np.arange(n)*4//n
        for k in ks:
            b=np.flatnonzero(bl==k);a=[i for i in range(n) if abs(np.array(fr)[b]-fr[i]).min()>5];B,S=solve([D[i] for i in a],[K[i] for i in a],M[a]*0,M[a],use=(0,1));i=b[len(b)//2];p=sh(S,*M[i]);k_=K[i]>0;r=np.corrcoef(D[i][k_],p[k_])[0,1]
            def im(z):v=np.clip(128-z*14,0,255);v[~k_]=45;return cv2.resize(v.astype(np.uint8),(787,1080))[330:830]
            h=cv2.cvtColor(np.hstack([im(D[i]),np.full((500,8),255,np.uint8),im(p*1.4)]),8);cv2.putText(h,"clip %d frame %d   REAL"%(c+1,fr[i]-{0:49992,4:42699}[c]),(8,30),0,.9,(80,220,255),2);cv2.putText(h,"PREDICTED, never seen (r %.2f)"%r,(805,30),0,.9,(80,220,255),2);W_.append(h)
    cv2.imwrite("nets/shadow_predicted.png",np.vstack([np.hstack(W_[:2]),np.hstack(W_[2:])]) if 0 else np.vstack(W_))
    J=[(c,(q,m)) for c in(0,1,4) for q in(0,1,4) for m in(0,1)]
    with Pool(3) as P:R=P.map(nul,J,chunksize=1)
    for c in(0,1,4):
        print("\nshadow layer of clip",c+1);[print("   against lashes of clip %d%s: %.2f"%(q[0]+1," mirrored" if q[1] else "",v[0]),"stretch %.2f shear %.1f"%v[1:3],"<== own" if q==(c,0) else "") for cc,q,v in R if cc==c]
