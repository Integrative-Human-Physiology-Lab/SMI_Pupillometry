"""Follow a hand-drawn upper-lid line when it moves far AND bends (blinks) - 2026-12-29, asked for by Valentin.
The GUI's template tracker only slides the line, by at most 40 px; in a blink the lid moves 100-250 px in one frame.
Here each column's vertical brightness profile around the hand line (+-44 px) is looked for in the new frame, any height;
neighbouring columns must agree (best path, dynamic programming), then a robust 5th-order curve. Each frame is found
directly from the hand frame (no chain), so the answer does not depend on the order frames are visited.
find(ref, gray) -> (y at ref['xs'], match).  match = median profile agreement; below MIN_MATCH = not found."""
import cv2,numpy as np
S=4;UP=DN=11;MIN_MATCH=0.6
K=np.arange(-UP,DN+1);STEP=np.r_[np.ones(UP),0,-np.ones(DN)]/np.sqrt(UP+DN)
def prep(g):return cv2.GaussianBlur(cv2.resize(cv2.medianBlur(g,3),None,fx=1/S,fy=1/S,interpolation=cv2.INTER_AREA).astype(np.float32),(0,0),1.6,sigmaY=.8)
def _stack(g,x):
    """normalised profile at every height for each column: (n columns, H heights, profile)"""
    H=g.shape[0];c=cv2.remap(g,np.tile(x.astype(np.float32),(H,1)),np.tile(np.arange(H,dtype=np.float32)[:,None],(1,len(x))),1,borderMode=cv2.BORDER_REPLICATE)
    P=np.stack([c[np.clip(np.arange(H)+k,0,H-1)] for k in K],2).transpose(1,0,2);P=P-P.mean(2,keepdims=True);return P/(np.sqrt((P**2).sum(2,keepdims=True))+12)
def _at(T,y):
    H=T.shape[1];y=np.clip(y,0,H-1.001);a=y.astype(int);w=(y-a)[...,None];i=np.arange(len(T)).reshape((-1,)+(1,)*(y.ndim-1));return T[i,a]*(1-w)+T[i,a+1]*w
def reference(gray,xs,ys):
    T=_stack(prep(gray),np.asarray(xs)/S);r=_at(T,np.asarray(ys)/S);pol=float(np.clip(np.median(r@STEP),-1,1))   # bright above / dark below (or the reverse) as drawn
    return dict(xs=np.asarray(xs,float),ys=np.asarray(ys,float),prof=r,pol=pol)
def _pass(T,ref,y0,R,lam):
    n,H,_=T.shape;D=np.arange(-R,R+1);m=len(D);Y=y0[:,None]+D;V=_at(T,Y);C=-(V*ref['prof'][:,None]).sum(2)-1.2*ref['pol']*(V@STEP);C+=5.*((Y<2)|(Y>H-3))
    A=C[0].copy();B=np.zeros((n,m),int);W=np.arange(-3,4);I=np.arange(m)[:,None]+W;ok=(I>=0)&(I<m);I=I.clip(0,m-1);pen=lam*abs(W)
    for i in range(1,n):Q=np.where(ok,A[I],1e9)+pen;j=Q.argmin(1);B[i]=np.arange(m)+W[j];A=Q[np.arange(m),j]+C[i]
    k=int(A.argmin());p=np.zeros(n,int)
    for i in range(n-1,-1,-1):
        p[i]=k
        if i:k=B[i][k]
    y=y0+D[p];t=np.linspace(-1,1,n);w=np.ones(n);cc=np.polynomial.chebyshev
    for _ in range(8):c=cc.chebfit(t,y,5,w=w);r=y-cc.chebval(t,c);w=1/np.sqrt(1+(r/2)**2)
    return cc.chebval(t,c)
def find(ref,gray):
    T=_stack(prep(gray),ref['xs']/S);y=_pass(T,ref,ref['ys']/S,T.shape[1]-1,.35)
    for R in(25,12):y=_pass(T,ref,y,R,.15)
    return y*S,float(np.median((_at(T,y)*ref['prof']).sum(1)))
