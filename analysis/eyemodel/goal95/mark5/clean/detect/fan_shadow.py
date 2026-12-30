# step 3: do shadows cast by the measured lash heights predict the dark pattern on unseen frames, beyond a pattern glued to the lid? rivals: 20 wrong fans (turned sideways, mirrored)
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/clean/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/detect"]
import pickle,numpy as np,cv2,time;from multiprocessing import Pool
import fan_eye as E
LAMPS={k:np.array(v,float) for k,v in E.G["L"].items()};NAMES=["near","far","temporal"];GP=5
yy,xx=np.mgrid[:540,:394];PX=np.c_[xx.ravel()*2.,yy.ravel()*2.]
def dog(S):return cv2.GaussianBlur(S,(0,0),1.5)-cv2.GaussianBlur(S,(0,0),8)
def cast(X,L):
    v=X-L;v/=np.linalg.norm(v,axis=-1)[...,None];q=(v*L).sum(-1);D=q*q-L@L+144;o=E.cam(L+v*(-q-np.sqrt(np.maximum(D,0)))[...,None]);o[D<=0]=-999;return o
def shadow(C,R,t,L):
    u=np.linspace(0,1,120);from_=np.stack([E.comb(E.K-1,i)*u**i*(1-u)**(E.K-1-i) for i in range(E.K)],1);X=np.einsum("ks,hsd->hkd",from_,C)@R.T+t;p=cast(X,L)/2;S=np.zeros((540,394),np.float32)
    for q in p:
        k=(q>-50).all(1)&(q[:,0]<450)&(q[:,1]<600)
        if k.sum()>3:cv2.polylines(S,[np.round(q[k]*8).astype(np.int32)],False,1.,2,cv2.LINE_AA if 0 else 8,3)
    return dog(S)
def turn(C,deg=0,mirror=False):
    C=C.copy();c=C.mean((0,1));az=np.arctan2(c[0],-c[2])
    if mirror:a=np.arctan2(C[...,0],-C[...,2]);r=np.hypot(C[...,0],C[...,2]);a=2*az-a;C=np.stack([r*np.sin(a),C[...,1],-r*np.cos(a)],-1)
    a=np.radians(deg);M=np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]]);return C@M.T
AMP=float(sys.argv[1]) if len(sys.argv)>1 else 0.
def run(c):
    t0=time.time();LD=pickle.load(open("detect/layer_data.pkl","rb"));V=pickle.load(open("clean/detect/fan_data.pkl","rb"))[c];z=pickle.load(open(f"clean/detect/fan_eye_{c+1}.pkl","rb"));ks=z["ks"];E.BALL[:]=np.array(E.G["T"][c])+[-2.78,0,0];V={k:{f:(p if p[0,1]<=p[-1,1] else p[::-1]) for f,p in v.items()} for k,v in V.items()}
    sol=[s for s in z["sol"] if s[0]<1.1*z["sol"][0][0]];fr=[f for f in sorted({f for v in V.values() for f in v}) if sum(f in V[k] for k in ks)>=.5*len(ks) and LD.get(f) is not None];tr=z["tr"];Rs=[]
    for f in fr:i=np.argsort([abs(g-f) for g in tr])[:3];Rs.append(E.poses(sol[0][1],V,ks,f,range(len(ks)),sol[0][2][i])[0])
    Rs=np.array(Rs);RM=E.rot(Rs[:,:3]);TM=Rs[:,3:];n=len(fr);D=np.stack([LD[f]["D"][:540,:394].astype(np.float32) for f in fr]);OK=np.stack([LD[f]["ok"][:540,:394] for f in fr])&(abs(D)<9.5)
    if AMP:   # planted: shadow of the measured fan (lamp 'near') added to the real pictures, sd = AMP x sd of the picture
        SP=[shadow(sol[0][1],RM[i],TM[i],LAMPS["near"]) for i in range(n)];q=np.concatenate([SP[i][OK[i]] for i in range(n)]).std();D=D+AMP*D[OK].std()/max(q,1e-6)*np.stack(SP)
    # pattern glued to the lid: pixels lifted to the eye surface, turned with the lid to the middle pose
    X0=E.lift(PX,0.);mid=n//2;to=[(E.cam(((X0-TM[mid])@RM[mid])@RM[i].T+TM[i])/2).reshape(540,394,2).astype(np.float32) for i in range(n)];fro=[(E.cam(((X0-TM[i])@RM[i])@RM[mid].T+TM[mid])/2).reshape(540,394,2).astype(np.float32) for i in range(n)]
    rm=lambda a,m:cv2.remap(a.astype(np.float32),m[...,0],m[...,1],1,borderValue=0);A=np.stack([rm(np.where(OK[i],D[i],0),to[i]) for i in range(n)]);W=np.stack([rm(OK[i],to[i]) for i in range(n)])
    bl=np.minimum(np.arange(n)//max(n//4,1),3);F_=np.array(fr);near=lambda i:abs(F_-F_[i])<=GP
    def glue(i,ex):
        k=~near(i)&~ex;w=W[k].sum(0);g=A[k].sum(0)/np.maximum(w,.5);g[w<2]=0;return rm(g,fro[i])
    fans=[("real",[s[1] for s in sol])]+[("turn%+d"%d,[turn(s[1],d) for s in sol[:1]]) for d in(-20,-17,-14,-11,-8,-6,-4,4,6,8,11,14,17,20)]+[("mirror%+d"%d,[turn(s[1],d,True) for s in sol[:1]]) for d in(-12,-6,0,6,12,18)]+[("lid height",[C*(13.36/np.linalg.norm(C,axis=2))[...,None] for C in [sol[0][1]]]),("real, one",[sol[0][1]])]
    out={}
    GL={}
    for b in range(4):
        ex=np.array([(abs(F_[i]-F_[bl==b])<=GP).any() for i in range(n)])
        for i in range(n):
            if bl[i]==b or not ex[i]:GL[b,i]=glue(i,ex)
    for nm,Cs in fans:
        S=[np.stack([np.mean([shadow(C,RM[i],TM[i],LAMPS[l]) for C in Cs],0)[OK[i]] for l in NAMES],1) for i in range(n)];r=[]
        for b in range(4):
            ex=np.array([(abs(F_[i]-F_[bl==b])<=GP).any() for i in range(n)]);T=[i for i in range(n) if not ex[i]];H=[i for i in range(n) if bl[i]==b]
            if len(T)<6:continue
            X=np.concatenate([np.c_[GL[b,i][OK[i]],S[i]] for i in T]);y=np.concatenate([D[i][OK[i]] for i in T]);X[:,1:]*=10
            def fit(J):
                from scipy.optimize import nnls
                return nnls(X[:,J].T@X[:,J]+1e-3*np.eye(len(J)),X[:,J].T@y)[0]
            b1,b2,b3=fit([0]),fit([0,1,2,3]),fit([1,2,3]);Xh=np.concatenate([np.c_[GL[b,i][OK[i]],S[i]*10] for i in H]);yh=np.concatenate([D[i][OK[i]] for i in H]);R2=lambda p:1-((yh-p)**2).sum()/(yh**2).sum();cc=lambda p:np.corrcoef(p,yh)[0,1] if p.std()>0 else 0.;r.append((cc(Xh[:,0]*b1[0]),cc(Xh@b2),cc(Xh[:,1:]@b3),R2(Xh[:,0]*b1[0]),R2(Xh@b2),R2(Xh[:,1:]@b3),*b2))
        out[nm]=np.array(r)
    return c,n,out,len(sol),time.time()-t0
if __name__=="__main__":
    with Pool(3) as p:R=p.map(run,[0,1,2,4],chunksize=1)
    pickle.dump(R,open("clean/detect/fan_shadow%s.pkl"%(sys.argv[1] if AMP else ""),"wb"));N=0
    for c,n,o,k,t in R:
        r=o["real"].mean(0);W=[q for q in o if q.startswith(("turn","mirror"))];g=np.array([o[q].mean(0) for q in W]);gain=r[4]-r[3];gw=g[:,4]-g[:,3];N+=gain>0
        print("clip %d, %d frames, %d kept fans, %.0f s | unseen blocks: glued corr %.3f, glued + shadow %.3f, shadow alone %.3f | explained: %.4f -> %.4f (gain %+.4f; wrong fans median %+.4f, best %+.4f; real beats %d of %d) | alone: real beats %d of %d"%(c+1,n,k,t,*r[:3],r[3],r[4],gain,np.median(gw),gw.max(),(gain>gw).sum(),len(W),(r[2]>g[:,2]).sum(),len(W)))
        print("     weights glued/near/far/temporal",r[6:].round(2),"| lid height fan alone %.3f, one fan alone %.3f, gain by block"%(o["lid height"].mean(0)[2],o["real, one"].mean(0)[2]),(o["real"][:,4]-o["real"][:,3]).round(4))
