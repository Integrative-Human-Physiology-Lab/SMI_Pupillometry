"""lash from the frame before, version 2: the whole lash band is laid on the next frame first (many starts, affine, then a smooth local flow), then each lash's own strip + Kalman (lash_strip.py). check as in lash_strip.py."""
import lash_strip as S,numpy as np,cv2,pickle
K=S.K;_c={}
def band(f):
    if f not in _c:
        g,b=S.load(f);t=b[0][:,1];y=np.arange(g.shape[0])[:,None];d=y-t[None];m=((d>4)&(d<300)).astype(np.uint8)*255;h=g[:,:787];lo=cv2.GaussianBlur(h,(0,0),14);v=cv2.GaussianBlur(h,(0,0),1.5)-lo;s=np.sqrt(cv2.GaussianBlur(v*v,(0,0),20))+2;_c[f]=(np.clip(v/s,-3,3).astype(np.float32),m,t)
    return _c[f]
def cc(a,b,m):m=m>0;a=a[m];b=b[m];return float(np.corrcoef(a,b)[0,1]) if m.sum()>4000 else -1
def lay(a,b):       # map a -> b (2x3), a's band on b
    A,ma,ta=band(a);Bb,mb,tb=band(b);x=np.arange(787);q=4;As=cv2.resize(A,None,fx=1/q,fy=1/q,interpolation=cv2.INTER_AREA);Bs=cv2.resize(Bb,None,fx=1/q,fy=1/q,interpolation=cv2.INTER_AREA);ms=cv2.resize(ma,(As.shape[1],As.shape[0]),interpolation=cv2.INTER_NEAREST);mbs=cv2.resize(mb,(As.shape[1],As.shape[0]),interpolation=cv2.INTER_NEAREST)
    pa=np.polyfit(x,ta,1);pb=np.polyfit(x,tb,1);r=[]
    # lash line on lash line, slide along, stretch down, shear (lashes turn against the line)
    for dx in range(-60,61,6):
        for sy in(.7,.8,.9,1.,1.12,1.25,1.4):
            for sh in(-.5,-.35,-.2,-.1,0,.1,.2,.35,.5):
                # x' = x+dx+sh*(y-la(x)); y' = lb(x')+sy*(y-la(x))
                M=np.array([[1-sh*pa[0],sh,dx-sh*pa[1]],[0,0,0]]);M[1]=pb[0]*M[0]+np.array([-sy*pa[0],sy,-sy*pa[1]+pb[1]]);r.append(M)
    def sc(M,A,B,ma,mb,q):
        W=M.copy();W[:,2]=(M[:,:2]@np.full(2,(q-1)/2)+M[:,2]-(q-1)/2)/q;s=A.shape[::-1];w=cv2.warpAffine(A,W,s);m=cv2.warpAffine(ma,W,s,flags=cv2.INTER_NEAREST)&mb;return cc(w,B,m)
    v=np.array([sc(M,As,Bs,ms,mbs,q) for M in r]);best=(-1,None)
    for i in np.argsort(-v)[:5]:
        try:W=cv2.findTransformECC(Bb,A,cv2.invertAffineTransform(r[i]).astype(np.float32),cv2.MOTION_AFFINE,(3,60,1e-5),mb,5)[1];M=cv2.invertAffineTransform(W).astype(float)
        except cv2.error:M=r[i]
        for N in(M,r[i]):
            z=sc(N,A,Bb,ma,mb,1)
            if z>best[0]:best=(z,N)
    return best
def carry(a,b,X):    # points of a -> b, affine then smooth flow
    z,M=lay(a,b);A,ma,_=band(a);Bb,mb,_=band(b);w=cv2.warpAffine(A,M,A.shape[::-1]);u8=lambda v:np.clip(v*35+128,0,255).astype(np.uint8);D=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);f=D.calc(u8(w),u8(Bb),None);m=(cv2.warpAffine(ma,M,A.shape[::-1])>0).astype(np.float32);k=cv2.GaussianBlur(m,(0,0),12)+1e-3;f=np.stack([cv2.GaussianBlur(np.clip(f[...,i],-20,20)*m,(0,0),12)/k for i in(0,1)],-1)
    fm=np.stack(np.meshgrid(np.arange(A.shape[1]),np.arange(A.shape[0])),-1).astype(np.float32);w2=cv2.remap(w,fm[...,0]-f[...,0],fm[...,1]-f[...,1],cv2.INTER_LINEAR);mm=((m>0)*255).astype(np.uint8)&mb;z2=cc(w2,Bb,mm);Y=X@M[:,:2].T+M[:,2]
    if z2>z:Y=Y+cv2.remap(f.astype(np.float32),Y[:,0].astype(np.float32),Y[:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,2)
    return Y,max(z,z2)
def follow(seq,own=True):
    Q=[S.resamp(c["uv"]) for c in S.C[seq[0]]];n=len(Q);R=[S.strips(seq[0],q[None])[0][0] for q in Q];X=np.zeros((n,8));P=np.tile(np.diag(np.r_[np.zeros(4),np.array([2,.03,.02,.5])**2]),(n,1,1));lost=np.zeros(n);out={seq[0]:(Q,np.ones(n),1.)}
    for a,f in zip(seq,seq[1:]):
        Y,z=carry(a,f,K.toxy(a,np.concatenate(Q)));U=K.touv(f,Y).reshape(n,S.NS,2);Q=[u for u in U]
        if own:Q,co,X,P=S.step(f,Q,R,X,P,lost,joint=False)
        else:co=np.array([S.ncc(S.strips(f,q[None])[0][0],r) for q,r in zip(Q,R)])
        lost=np.where(co>.45,0,lost+1)
        for i in range(n):
            if co[i]>.45:R[i]=.6*S.strips(f,Q[i][None])[0][0]+.4*R[i]
        out[f]=(Q,co,z)
    return out
def run(a):c,t,own=a;cv2.setNumThreads(1);F=[f for q,f in S.FR if q==c];return c,t,own,{**follow(F[t:],own),**follow(F[t::-1],own)}
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    LOW={0:30,1:21,2:49,4:35}
    with ProcessPoolExecutor(8) as ex:RR=list(ex.map(run,[(c,t,o) for o in(True,False) for c,t in LOW.items()]))
    pickle.dump(RR,open(K.OUT+"band.pkl","wb"))
    for own in(True,False):
        print("\n== whole band"+(" + each lash alone" if own else " only"));bk=[];rk=[]
        for c,t,m,o in RR:
            if m!=own:continue
            F=[f for q,f in S.FR if q==c];g={}
            for i,f in enumerate(F):
                if i==t:continue
                d=abs(i-t);b=1 if d<=1 else 3 if d<=3 else 6 if d<=6 else 10 if d<=10 else 99;g.setdefault(b,[]).append((S.online(f,o[f][0]).mean(),np.mean([S.online(f,o[f][0],s).mean() for s in(-36,-28,-20,20,28,36)]),o[f][2]))
            print("clip %d on an independent line (sideways) [band fit]:"%c," | ".join("%s: %.2f (%.2f) [%.2f]"%({1:"1",3:"2-3",6:"4-6",10:"7-10",99:"11+"}[b],*np.mean(g[b],0)) for b in sorted(g)))
            for a in F[:t-3]:
                for b in F[t+4:]:
                    if abs(S.H[a]-S.H[b])<8 and S.H[F[t]]-S.H[a]>60:
                        qa,qb=o[a][0],o[b][0];D=np.array([[np.hypot(*(x-y).T).mean() for y in qa] for x in qb]);k=(S.online(a,qa)>.6)&(S.online(b,qb)>.6)
                        for i in np.where(k)[0]:bk.append((c,D[i,i]<8,D[i].argmin()==i));rk.append(np.mean(np.delete(D[i],i)<8))
        q=np.array(bk,float).reshape(-1,3);print("through the blink, both ends on a real line: %d cases, back within 8 px %.2f, own place nearest %.2f, another lash's place %.3f"%(len(q),q[:,1].mean() if len(q) else 0,q[:,2].mean() if len(q) else 0,np.mean(rk) if rk else 0),{int(c):(int((q[:,0]==c).sum()),float(q[q[:,0]==c,1].mean().round(2))) for c in set(q[:,0])})
    o=[q[3] for q in RR if q[0]==2 and q[2]][0];F=[f for q,f in S.FR if q==2];R=[]
    for i in(0,-2,-3,-4,-5,-6):
        f=F[49+i];im=cv2.cvtColor(cv2.createCLAHE(3.,(8,8)).apply(cv2.imread(f"f/{f}.png",0)),8)[:,:787];b=im.copy()
        for k,q in enumerate(o[f][0]):cv2.polylines(b,[K.toxy(f,q).round().astype(int)],False,tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(k*47)%180,200,255]]]),cv2.COLOR_HSV2BGR)[0,0]),2,cv2.LINE_AA)
        y=int(np.clip(S.H[f]-130,0,680));R.append(np.hstack([im[y:y+400],b[y:y+400]]));cv2.putText(R[-1],"%d frames from the low lid"%abs(i),(8,26),0,.8,(255,255,255),2)
    cv2.imwrite(K.OUT+"band.png",np.vstack([np.hstack(R[k:k+2]) for k in(0,2,4)]));print("BANDDONE")
