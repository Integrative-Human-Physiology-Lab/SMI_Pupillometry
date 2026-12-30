# two layers, no lash tracing: log image = eye layer (moves with the iris spots) + dark layer (moves k * lash shift). Hold out one frame, predict it.
# held-out frame uses only its iris-spot shift and the shift of the LASHES ABOVE; it is scored on the white of the eye below the lash line.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
from scipy.sparse import coo_matrix,vstack,identity
from scipy.sparse.linalg import lsmr
n=lambda f:(lambda a:a-cv2.GaussianBlur(a,(0,0),25))(cv2.GaussianBlur(np.minimum(im(42608+f),150).astype(np.float32),(0,0),2))
def tr(f0,f,b,m=60):
    x,y,w,h=b;a=n(f);X0=max(0,x-m);Y0=max(0,y-m);r=cv2.matchTemplate(a[Y0:y+h+m,X0:x+w+m],n(f0)[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED);_,s,_,p=cv2.minMaxLoc(r);return np.array([p[0]+X0-x,p[1]+Y0-y],float)
G={"13-17":dict(fr=[13,14,15,16,17],iris=(81,594,65,50),lash=(277,356,130,75),roi=(280,430,300,190)),"8-11":dict(fr=[8,9,10,11],iris=(115,650,65,50),lash=(290,440,130,75),roi=(290,530,300,170))}
st=2
for g,q in G.items():
    fr=q["fr"];f0=11 if 11 in fr else 13;eye={f:tr(f0,f,q["iris"]) for f in fr};lid={f:tr(f0,f,q["lash"]) for f in fr};x0,y0,w,h=q["roi"]
    gx,gy=np.meshgrid(np.arange(x0,x0+w,st),np.arange(y0,y0+h,st));P=np.c_[gx.ravel(),gy.ravel()].astype(float);pad=80;W=(w+2*pad)//st;H=(h+2*pad)//st;N=W*H
    L={}
    for f in fr:
        a=cv2.GaussianBlur(im(42608+f).astype(np.float32),(0,0),1.5);v=a[gy,gx].ravel();lash=cv2.imread(f"v/lashnet/{42608+f}.png",0)[gy,gx];hot=cv2.dilate((a>165).astype(np.uint8),np.ones((9,9)))[gy,gx]
        # below the lash line: from the lowest lash pixel of each column downwards
        ok=np.zeros(gx.shape,bool)
        for c in range(gx.shape[1]):
            i=np.where(lash[:,c]>110)[0];ok[(i.max()+4 if len(i) else 0):,c]=True
        L[f]=(np.log(np.maximum(v,5)),(ok&(hot==0)).ravel())
    def interp(shift,off):
        u=(P-shift-[x0-pad,y0-pad])/st;i=np.floor(u).astype(int);t=u-i;r=np.arange(len(P));R=[];C=[];V=[]
        for dx in(0,1):
            for dy in(0,1):R.append(r);C.append(np.clip(i[:,1]+dy,0,H-1)*W+np.clip(i[:,0]+dx,0,W-1)+off);V.append((t[:,0] if dx else 1-t[:,0])*(t[:,1] if dy else 1-t[:,1]))
        return coo_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),shape=(len(P),2*N)).tocsr()
    I=np.arange(N).reshape(H,W);D=[]
    for off,w_ in((0,.12),(N,.12)):
        for a,b in((I[:,1:],I[:,:-1]),(I[1:],I[:-1])):
            m=a.size;D.append(w_*coo_matrix((np.r_[np.ones(m),-np.ones(m)],(np.r_[np.arange(m),np.arange(m)],np.r_[a.ravel()+off,b.ravel()+off])),shape=(m,2*N)).tocsr())
    D.append(.05*coo_matrix((np.ones(N),(np.arange(N),np.arange(N)+N)),shape=(N,2*N)).tocsr());DD=vstack(D)
    def fit(tr_,k,two=True):
        A=[];b=[]
        for f in tr_:
            y,ok=L[f];M=interp(eye[f],0)+(interp(k*lid[f],N) if two else 0*interp(eye[f],0));A.append(M[ok]);b.append(y[ok]-4.6)
        return lsmr(vstack(A+[DD]),np.concatenate(b+[np.zeros(DD.shape[0])]),maxiter=250)[0]
    def err(z,f,k,two=True):
        y,ok=L[f];M=interp(eye[f],0)+(interp(k*lid[f],N) if two else 0*interp(eye[f],0));return M@z+4.6,y,ok
    z=fit(fr,.8);E=z[:N].reshape(H,W)+4.6;Mk=z[N:].reshape(H,W);k0=pad//st;c=slice(k0,k0+h//st),slice(k0,k0+w//st)
    f=16 if 16 in fr else 9;y,ok=L[f];Ep=(interp(eye[f],0)@z+4.6).reshape(gx.shape);Mp=(interp(.8*lid[f],N)@z).reshape(gx.shape);y=y.reshape(gx.shape);ok=ok.reshape(gx.shape)
    g8=lambda a,lo,hi:cv2.resize((np.clip((a-lo)/(hi-lo),0,1)*255).astype(np.uint8),None,fx=4,fy=4,interpolation=2)
    np.savez('detect/layers_%s.npz'%g,E=Ep,M=Mp,ok=ok,y=y,roi=q['roi'],f=f)
    lo,hi=np.percentile(y[ok],[1,99]);row=[g8(np.where(ok,y,lo),lo,hi),g8(np.where(ok,Ep,lo),lo,hi),g8(np.where(ok,Mp,0),-.3,.3)]
    for r_,t in zip(row,("frame %d"%f,"eye layer","dark layer")):cv2.putText(r_,t,(8,24),0,.8,255,2)
    cv2.imwrite("nets/layers_%s.png"%g,np.hstack(row));print(g,"dark layer in the white, percentiles 5/50/95:",np.percentile(Mp[ok],[5,50,95]).round(2).tolist(),"eye layer spread",np.std(Ep[ok]).round(3),"frame spread",np.std(y[ok]).round(3),"dark layer spread",np.std(Mp[ok]).round(3))
