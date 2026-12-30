# same lash, other moment: reference pictures lined up (affine from matched features on lashes/skin), nearest pieces compared. Also only the part ACROSS the lash line (along a straight lash a piece can slide unnoticed). Control: the lined-up picture slid 30-90 px
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from newtest import *
R={n:o for n,k,o in pickle.load(open("detect/relmove.pkl","rb")) if o};N=[n for n in R if n!="new 8.9 min"]
pic=lambda n:cv2.imread(("new/f/%d.png" if n[0]=="n" else "f/%d.png")%R[n]["f0"],0)[:,:787]
def nrm(n):o=R[n];g=cv2.GaussianBlur(pic(n).astype(np.float32),(0,0),2);a,b=cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1);B=lambda z:cv2.GaussianBlur(z,(0,0),5);t=.5*np.arctan2(2*B(a*b),B(a*a)-B(b*b));p=o["P"].astype(int);t=t[p[:,1],p[:,0]];return np.c_[np.cos(t),np.sin(t)]
def align(a,b):
    e=lambda n:np.clip(NT.hp(pic(n))*45+128,0,255).astype(np.uint8);s=cv2.SIFT_create(5000,contrastThreshold=.01);o=[]
    for n in(a,b):P=R[n]["P"];m=np.zeros((1080,787),np.uint8);[cv2.circle(m,tuple(int(v) for v in p),45,255,-1) for p in P];o.append(s.detectAndCompute(e(n),m))
    g=[p for p,q in cv2.BFMatcher().knnMatch(o[0][1],o[1][1],2) if p.distance<.8*q.distance]
    if len(g)<12:return None,0
    M,i=cv2.estimateAffine2D(np.float32([o[0][0][x.queryIdx].pt for x in g]),np.float32([o[1][0][x.trainIdx].pt for x in g]),ransacReprojThreshold=8);return M,int(i.sum()) if M is not None else 0
def comp(a,b,M,off=(0,0)):
    P,Q=R[a]["P"]@M[:,:2].T+M[:,2]+off,R[b]["P"];d=np.hypot(*(P[:,None]-Q[None]).transpose(2,0,1));j=d.argmin(1);g=d.min(1)<9
    if g.sum()<12:return None
    x,y=R[a]["l"][g],R[b]["l"][j[g]];n=NM[b][j[g]];cr=np.corrcoef((x*n).sum(1),(y*n).sum(1))[0,1];return int(g.sum()),float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum())),float(cr)
NM={n:nrm(n) for n in N};A=[];C=[]
for i,a in enumerate(N):
    for b in N[i+1:]:
        M,k=align(a,b)
        if M is None or k<12 or not .7<abs(np.linalg.det(M[:,:2]))<1.4:print("%-12s %-12s could not line up (%d)"%(a,b,k));continue
        r=comp(a,b,M);c=[comp(a,b,M,(rr*np.cos(t),rr*np.sin(t))) for rr in(30,45,60,90) for t in np.arange(8)*np.pi/4];c=[z for z in c if z]
        if r is None or len(c)<6:print("%-12s %-12s lined up (%d) but too few shared pieces"%(a,b,k));continue
        A.append(r);C.append(np.array(c));print("%-12s %-12s lined up on %3d | shared %2d | drift agreement %+.2f, across the lash %+.2f | slid mean %+.2f %+.2f, as good %.0f%% %.0f%%"%(a,b,k,*r,*C[-1][:,1:].mean(0),100*(C[-1][:,1]>=r[1]).mean(),100*(C[-1][:,2]>=r[2]).mean()))
if A:A=np.array(A);print("mean of %d pairs: %.2f, across %.2f | slid %.2f, across %.2f"%(len(A),*A[:,1:].mean(0),*np.mean([c[:,1:].mean(0) for c in C],0)))
