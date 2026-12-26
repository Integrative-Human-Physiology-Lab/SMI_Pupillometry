import numpy as np,cv2,json,sys,os
CL=[(49993,50049,380),(42609,42650,270),(42943,43008,230),(63449,63530,170),(42700,42738,300)];OFF={63449:5};X0,N=1040,640;G=16;GX=np.arange(8,N,G)
_Z=None
def raw(c):
    global _Z
    if _Z is None:_Z=np.load("../phone_map/full.npz")
    a,b,y=CL[c];o=OFF.get(a,0);return _Z[str(a-o)][o:o+b-a+1,y:y+N,X0:X0+N]
def hp(im,s=12):
    L=np.log(np.minimum(im.astype(np.float32),200)+8);L=cv2.GaussianBlur(L,(0,0),1.);h=L-cv2.GaussianBlur(L,(0,0),s);v=np.sqrt(cv2.GaussianBlur(h*h,(0,0),2*s))+.03;return h/v
def u8(h):return np.clip(128+45*h,0,255).astype(np.uint8)
def ridge(h):   # dark line strength
    g=cv2.GaussianBlur(h,(0,0),2.);xx,yy,xy=cv2.Sobel(g,-1,2,0),cv2.Sobel(g,-1,0,2),cv2.Sobel(g,-1,1,1);return (xx+yy)/2+np.sqrt(((xx-yy)/2)**2+xy**2)
W=np.arange(-10,11);PX,PY=np.meshgrid(W,W)
def patches(I,P,r=10,st=1):
    w=np.arange(-r,r+1,st);x,y=np.meshgrid(w,w);P=np.asarray(P,np.float32);q=cv2.remap(I,(P[:,0,None]+x.ravel()).astype(np.float32),(P[:,1,None]+y.ravel()).astype(np.float32),1,borderMode=cv2.BORDER_REPLICATE);q=q-q.mean(1,keepdims=True);return q/(np.linalg.norm(q,axis=1,keepdims=True)+1e-6)
ncc=lambda A,B:(A*B).sum(1)
def samp(F,P):   # field on the 16 px grid at points
    m=((np.asarray(P)-8)/G).astype(np.float32);return np.stack([cv2.remap(F[...,k].astype(np.float32),m[:,0][None],m[:,1][None],1,borderMode=cv2.BORDER_REPLICATE)[0] for k in(0,1)],1)
def lashpts(h,n=400,seed=0):
    R=ridge(h);R[:20]=R[-20:]=0;R[:,:20]=R[:,-20:]=0;yy,xx=np.where(R>=np.quantile(R,.93));k=np.random.default_rng(seed).choice(len(xx),min(n,len(xx)),False);return np.stack([xx[k],yy[k]],1).astype(float)
