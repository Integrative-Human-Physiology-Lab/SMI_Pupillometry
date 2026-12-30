# frame 30: follow each hair above K's edge, extend it as one smooth bend (quadratic in arc length) and see which one meets the tail below K
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from tridfit import *
def maps(n):v=cv2.imread("v/ucs/%d.png"%(42608+n),0).astype(np.float32)/255;return cv2.GaussianBlur(v,(0,0),1.5)
def follow(M,a,b,w=7):       # ridge along the straight guide a-b, dynamic programming sideways
    a,b=np.array(a,float),np.array(b,float);L=np.hypot(*(b-a));t=(b-a)/L;nn=np.array([-t[1],t[0]]);S=np.arange(0,L,2);O=np.arange(-w,w+.1,.5);P=a+S[:,None,None]*t+O[None,:,None]*nn;V=cv2.remap(M,P[...,0].astype(np.float32),P[...,1].astype(np.float32),1);C=-V.copy();B=np.zeros(C.shape,int)
    for i in range(1,len(S)):
        for j in range(len(O)):
            k=np.arange(max(0,j-1),min(len(O),j+2));c=C[i-1,k]+.02*abs(k-j);m=c.argmin();B[i,j]=k[m];C[i,j]+=c[m]
    j=[int(C[-1].argmin())]
    for i in range(len(S)-1,0,-1):j.append(B[i,j[-1]])
    j=np.array(j[::-1]);return P[np.arange(len(S)),j],V[np.arange(len(S)),j]
for n,H,tail in((30,{"C":((584,642),(657,725)),"D":((612,606),(716,750)),"E":((654,627),(744,740))},((734,776),(775,811))),(31,{"C":((592,632),(650,705)),"D":((612,602),(712,748)),"E":((655,622),(742,740))},((728,776),(772,811)))):
    M=maps(n);T_,v=follow(M,*tail,w=5);print("frame",n,"tail support %.2f"%v.mean())
    for k,g in H.items():
        q,v=follow(M,*g);R=[]
        for deg in(1,2):
            s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];c=[np.polyfit(s,q[:,i],deg) for i in(0,1)];e=np.linspace(s[-1],s[-1]+110,200);X=np.c_[np.polyval(c[0],e),np.polyval(c[1],e)];d=np.hypot(*(T_[:,None]-X[None]).transpose(2,0,1)).min(1);R.append("%s misses tail by %.0f px"%(("straight","one bend")[deg-1],d.mean()))
        print("  hair",k,"support %.2f"%v.mean(),R)
