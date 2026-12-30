# the shadow layer in 3D: dark spot on the eyeball -> back toward the lamp to a hair point at height h -> turned with the lid to the reference pose -> stored where that hair point is SEEN. Prediction = the same way back. Same frames, masks, blocks and gap as twolayer2 (far > 30 px)
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from twolayer3 import *
from heightrange import caster
for c in(2,3):BG[c]=(1,1)
def ry(P,a,C):a=np.radians(a);q=P-C;c,s=np.cos(a),np.sin(a);return np.stack([c*q[...,0]+s*q[...,2],q[...,1],-s*q[...,0]+c*q[...,2]],-1)+C
def rxx(P,a,C):a=np.radians(a);q=P-C;c,s=np.cos(a),np.sin(a);return np.stack([q[...,0],c*q[...,1]-s*q[...,2],s*q[...,1]+c*q[...,2]],-1)+C
def poses(U,ref,C):
    """turns about the two axes that move the reference lash points by U px"""
    X=lift(ref,np.full(len(ref),2.5),C);p0=proj(X);jx=np.median(proj(ry(X,1,C))-p0,0);jy=np.median(proj(rxx(X,1,C))-p0,0);A=np.stack([jx,jy],1);o=[]
    for u in U:
        q=np.linalg.solve(A,u)
        for _ in range(4):q=q+np.linalg.solve(A,u-np.median(proj(rxx(ry(X,q[0],C),q[1],C))-p0,0))
        o.append(q)
    return np.array(o)
def maps(K,Q,L,h,C):
    o=[]
    for k,q in zip(K,Q):
        y,x=np.nonzero(k>0);S=lift(np.c_[x,y]*2.,np.zeros(len(x)),C);X=caster(S,np.asarray(L,float),h,C);X=ry(rxx(X,-q[1],C),-q[0],C);o.append((y,x,np.nan_to_num(proj(X)/2+[100,200],nan=-99).astype(np.float32)))   # canvas 600 x 940
    return o
def learn(D,m,ix,s=1.2,lam=1.5):
    n=np.zeros(600*940);w=n.copy()
    for i in ix:
        y,x,u=m[i];j=np.round(u).astype(int);g=(j[:,0]>=0)&(j[:,0]<600)&(j[:,1]>=0)&(j[:,1]<940);f=j[g,1]*600+j[g,0];n+=np.bincount(f,D[i][y,x][g],600*940);w+=np.bincount(f,minlength=600*940)
    n,w=(cv2.GaussianBlur(a.reshape(940,600).astype(np.float32),(0,0),s) for a in(n,w));return n/(w+lam),w
from scipy.ndimage import map_coordinates
def pred(S,mi):return map_coordinates(S,[mi[2][:,1],mi[2][:,0]],order=1,mode='constant')
def score(D,m,te,S):
    e=t=0.
    for i in te:y,x,_=m[i];d=D[i][y,x];p=pred(S,m[i]);e+=((d-p)**2).sum();t+=(d*d).sum()
    return 1-e/t
HS=(1.5,2,2.5,3,3.5,4,5,6.5);LI={"near":G["L"]["near"],"far":G["L"]["far"],"free 0,20":light(0,20,60),"free 30,20":light(30,20,60),"free 15,10":light(15,10,60),"free 45,10":light(45,10,60),"camera":light(0,0,83)}
def go(a):
    c,ln=a;ini();fr,_,U,D,K=data(c,30);n=len(fr);fa=np.array(fr);bl=np.arange(n)*4//n;C=layer.Dt[fr[0]]["ball"];f0=fr[int(np.hypot(*U.T).argmin())];ref=layer.Dt[f0]["xy"][::60];R={};rng=np.random.default_rng(0);UU={"real":U,"scr":U[rng.permutation(n)]}
    for kind in("real","scr"):
        Q=poses(UU[kind],ref,C)
        for h in(HS if kind=="real" else(3,)):
            m=maps(K,Q,LI[ln],h,C);v=[]
            for k in range(4):
                b=np.flatnonzero(bl==k);a_=[i for i in range(n) if abs(fa[b]-fr[i]).min()>5];S,_=learn(D,m,a_);v.append(score(D,m,b,S))
            R[kind,h]=v
    return c,ln,R
if __name__=="__main__":
    with Pool(3) as P:Z=P.map(go,[(c,l) for c in range(5) for l in LI],chunksize=1)
    pickle.dump(Z,open("detect/caster3d.pkl","wb"));flat={0:.51,1:.15,2:-.06,3:.69,4:.16}
    for c in range(5):
        A={(l,h):Z_[2]["real",h] for Z_ in Z if Z_[0]==c for l in[Z_[1]] for h in HS};hon=np.mean([A[max(A,key=lambda g:np.mean(np.delete(A[g],q)))][q] for q in range(4)]);print("clip %d | flat %.2f | 3D, light+height chosen on other blocks %.2f"%(c+1,flat[c],hon))
        for Z_ in Z:
            if Z_[0]==c:print("    %-11s"%Z_[1]," ".join("%.1f:%+.2f"%(h,np.mean(Z_[2]["real",h])) for h in HS),"| scrambled %+.2f"%np.mean(Z_[2]["scr",3]))
