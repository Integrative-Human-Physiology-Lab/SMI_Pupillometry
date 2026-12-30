# Valentin's recipe (#129): 1 remove the lashes, 2 boost contrast, 3 smooth along the shadow's direction, 4 memory from lid to lid (neighbour frames shifted by the shadow's own movement)
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_move2 import *
from sd_soft import traced
def nb(a,k,s):return cv2.GaussianBlur(a*k,(0,0),s)/(cv2.GaussianBlur(k,(0,0),s)+1e-4)
def clean(f,img=None):
    g=(G[f] if img is None else img).astype(np.uint8);m=cv2.medianBlur(g,5).astype(np.float32);l=np.log(np.maximum(cv2.GaussianBlur(m,(0,0),1),6))
    thin=cv2.morphologyEx(l,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(17,17)))-l;b=(thin>.08).astype(np.uint8);n,L,st,_=cv2.connectedComponentsWithStats(b);b=np.isin(L,np.where(st[:,4]>40)[0][1:]).astype(np.uint8)
    b|=(l-nb(l,np.ones_like(l),40)<-.28).astype(np.uint8);b=cv2.dilate(b,np.ones((7,7)));b|=cv2.dilate((g>150).astype(np.uint8),np.ones((17,17)))
    sk=cv2.GaussianBlur(m,(0,0),9)>140;b|=cv2.dilate(sk.astype(np.uint8),np.ones((25,25)));k=(b==0).astype(np.float32);w=cv2.GaussianBlur(k,(0,0),5)
    fine=nb(l,k,3);wide=nb(l,k,38);d=wide-fine;d[w<.25]=0;return d,(w>=.25).astype(np.float32),b>0
def along(d,k,n=12,ln=41):
    B=np.full(d.shape,-9.,np.float32)
    for t in np.arange(n)*np.pi/n:
        K=np.zeros((ln,ln),np.float32);c=ln//2;cv2.line(K,(int(round(c-c*np.cos(t))),int(round(c-c*np.sin(t)))),(int(round(c+c*np.cos(t))),int(round(c+c*np.sin(t)))),1.,3);K=cv2.GaussianBlur(K,(0,0),1.5)
        r=cv2.filter2D(d*k,-1,K)/(cv2.filter2D(k,-1,K)+.15*K.sum());B=np.maximum(B,r)
    return B
def shift(a,b,m=26):      # movement of the dark pattern a -> b
    y,x=slice(560,740),slice(120,620);R=cv2.matchTemplate(b[560-m:740+m,120-m:620+m],a[y,x],cv2.TM_CCOEFF_NORMED);_,v,_,q=cv2.minMaxLoc(R);return q[0]-m,q[1]-m,v
def simple(imgs=None,mem=3):
    C={f:clean(f,None if imgs is None else imgs[f]) for f in FR};A={f:along(C[f][0],C[f][1])*C[f][1] for f in FR};st={f:shift(A[f],A[f+1]) for f in FR[:-1]};O={}
    for f in FR:
        num,den=A[f]*C[f][1],C[f][1].copy()
        for s in(1,-1):
            dx=dy=0;k=f
            for j in range(mem):
                if (k+s) not in A:break
                e=st[k] if s==1 else st[k-1]
                if e[2]<.5:break
                dx+=s*e[0];dy+=s*e[1];k+=s;M=np.float32([[1,0,-dx],[0,1,-dy]]);w=.6**(j+1);num=num+w*cv2.warpAffine(A[k]*C[k][1],M,(787,1080));den=den+w*cv2.warpAffine(C[k][1],M,(787,1080))
        o=num/np.maximum(den,.3);O[f]=o
    return O,C,st
if __name__=="__main__":
    O,C,st=simple();print("shadow movement per frame (x,y,match):",{f-42699:(v[0],v[1],round(v[2],2)) for f,v in st.items()});T=[]
    for f in FR:
        g=G[f].astype(float);a=cv2.cvtColor(np.clip((g-8)*1.7,0,255).astype(np.uint8),8);b=a.astype(float);w=(np.clip((O[f]-.015)/.06,0,1)*.8)[...,None];b=b*(1-w)+np.array([255,120,20])*w;m=C[f][2]&(C[f][1]<.5)|C[f][2];cv2.imwrite("v/_sd_%d.png"%f,b.astype(np.uint8)) if 0 else None
        if f in(42709,42710,42716,42721):
            ys=slice(400,840);h=np.hstack([a[ys],np.full((440,6,3),255.),b[ys]]).astype(np.uint8);cv2.putText(h,"clip 5 frame %d"%(f-42699),(8,26),0,.8,(80,255,255),2);cv2.putText(h,"blue = soft dark left after removing thin lashes",(805,26),0,.7,(80,255,255),2);T.append(h)
    cv2.imwrite("nets/shadow_simple.png",np.vstack(T))
