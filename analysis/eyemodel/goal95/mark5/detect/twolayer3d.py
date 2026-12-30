# two layers, no lash tracing: log image = eye layer (moves with the iris spots) + dark layer (moves k * lash shift). Hold out one frame, predict it.
# held-out frame uses only its iris-spot shift and the shift of the LASHES ABOVE; it is scored on the white of the eye below the lash line.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from open3d import *
from feat import *
MB=json.load(open('detect/bothlid.json'))['M1']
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
    lc=np.array([[q["lash"][0]+q["lash"][2]/2,q["lash"][1]+q["lash"][3]/2]])
    def back(p,f,h):          # pixel p in frame f at height h -> pixel in frame f0, rigid lid
        X,_=lift(p,np.full(len(p),float(h)));m=np.array(MB[str(f)]);m0=np.array(MB[str(f0)]);X=Ro.from_rotvec(m[:3]).inv().apply(X-T-m[3:]);return proj(Ro.from_rotvec(m0[:3]).apply(X)+T+m0[3:])
    aff={}
    for f in fr:              # affine of the lash patch f0 -> f, from the lashes above only
        a0=n(f0);a1=n(f);bx,by,bw,bh=q["lash"];W0=np.float32([[1,0,lid[f][0]],[0,1,lid[f][1]]]);mk=np.zeros(a0.shape,np.uint8);mk[by:by+bh,bx:bx+bw]=1
        try:_,W1=cv2.findTransformECC(a0,a1,W0.copy(),cv2.MOTION_AFFINE,(3,200,1e-6),mk,5)
        except cv2.error:W1=W0
        aff[f]=W1.astype(float)
    def interp(shift,off):
        if isinstance(shift,tuple):
            kind,f,v=shift
            if f==f0:Q=P
            elif kind=="3d":c1=lc+lid[f];Q=back(P,f,v)+(lc-back(c1,f,v))
            else:A_=aff[f][:,:2]*v+np.eye(2)*(1-v);c1=lc[0]@aff[f][:,:2].T+aff[f][:,2];Q=(P-c1)@np.linalg.inv(A_).T+lc[0]
        else:Q=P-shift
        u=(Q-[x0-pad,y0-pad])/st;i=np.floor(u).astype(int);t=u-i;r=np.arange(len(P));R=[];C=[];V=[]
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
            y,ok=L[f];M=interp(eye[f],0)+(interp((k[0],f,k[1]) if isinstance(k,tuple) else k*lid[f],N) if two else 0*interp(eye[f],0));A.append(M[ok]);b.append(y[ok]-4.6)
        return lsmr(vstack(A+[DD]),np.concatenate(b+[np.zeros(DD.shape[0])]),maxiter=250)[0]
    def err(z,f,k,two=True):
        y,ok=L[f];M=interp(eye[f],0)+(interp((k[0],f,k[1]) if isinstance(k,tuple) else k*lid[f],N) if two else 0*interp(eye[f],0));return M@z+4.6,y,ok
    print("\n",g,"eye",{f:eye[f].tolist() for f in fr},"lashes",{f:lid[f].tolist() for f in fr});K=(.8,1.,('3d',0.),('3d',1.),('3d',3.),('aff',.5),('aff',1.));S={}
    for f in fr:
        t=[x for x in fr if x!=f];o={}
        for k in K:p,y,ok=err(fit(t,k),f,k);o[k]=100*np.abs(p-y)[ok].mean()
        p,y,ok=err(fit(t,1,False),f,1,False);one=100*np.abs(p-y)[ok].mean()
        cp=[]
        for ref in(eye,lid):
            c_=[]
            for t_ in t:
                a=np.log(np.maximum(cv2.GaussianBlur(im(42608+t_).astype(np.float32),(0,0),1.5),5));d=ref[f]-ref[t_];v=cv2.remap(a,(gx-d[0]).astype(np.float32),(gy-d[1]).astype(np.float32),1).ravel();c_.append(100*np.abs(v-y)[ok].mean())
            cp.append(min(c_))
        S[f]=[one]+[o[k] for k in K]+cp;print("hold out",f,"n",int(ok.sum()),"err %%: eye layer only %.2f | two layers k=%s: %s | best copied frame, moved with eye %.2f, with lashes %.2f"%(one,K,np.round([o[k] for k in K],2).tolist(),*cp),flush=True)
    print(" mean",np.mean(list(S.values()),0).round(2).tolist())
