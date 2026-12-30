# does the recorder's compression hold a slowly drifting faint lash at its old place? each planted lash drifts on its own at constant speed; background still, or jittering as a whole; H.264 as in codec_plant.py. whole-lash place per frame, lag along the drift, stairs, and what alternate frames / first-second half would show
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/codec_plant.py").read();exec(s[:s.index("for noise in(3.,6.):")])
SP=(.02,.05,.1,.2);AM=(4,8,16);L=[(26+i*28.,AM[i%3],1.8,.1,SP[i//3]) for i in range(12)];T=90;PH=np.random.default_rng(1).uniform(0,4,12)
def run(noise,jit,seed):
    r=np.random.default_rng(seed);mv=np.zeros((T,2))
    if jit:mv=np.cumsum(r.normal(0,jit,(T,2)),0);mv-=mv.mean(0);mv=np.clip(mv,-8,8)
    V=[]
    for t in range(T):
        I=95+7*mc(tex,[yy+40-mv[t,1],xx+40-mv[t,0]],order=1)
        for l,p in zip(L,PH):cx=l[0]+p+l[3]*(yy-S/2)*.35+mv[t,0]+l[4]*(t-45);I-=l[1]*np.exp(-.5*((xx-cx)/l[2])**2)
        V.append(np.clip(I+r.normal(0,noise,I.shape),0,255).round().astype(np.uint8))
    return np.array(V),mv
def cen(V,mv):
    y=np.arange(40,S-40,1.);o=np.arange(-8,8.01,.25);sh=np.arange(-4,4.01,.1);K=np.array([np.exp(-.5*((o-s_)/1.8)**2) for s_ in sh]);K-=K.mean(1,keepdims=True);K/=np.linalg.norm(K,axis=1)[:,None];E=np.zeros((12,T))
    for i,(l,p) in enumerate(zip(L,PH)):
        for t in range(T):x=l[0]+p+l[3]*(y-S/2)*.35+mv[t,0]+l[4]*(t-45);P=mc(V[t].astype(float),[np.repeat(y[:,None],len(o),1),x[:,None]+o],order=1).mean(0);P=-(P-np.polyval(np.polyfit(o,P,1),o));C=K@P;j=int(np.clip(C.argmax(),1,len(sh)-2));a,b,c=C[j-1:j+2];E[i,t]=sh[j]+np.clip(.05*(a-c)/min(a-2*b+c,-1e-9),-.05,.05)
    return E
def skip(V):q=(V[1:]==V[:-1]);q=q[:,:,:S//4*4].reshape(T-1,S//4,4,S//4,4).all((2,4));return q[np.r_[0:58,60:T-1]].mean()
print("lag along the drift, px (minus = the picture stays behind); lash darkness 4 / 8 / 16 grey per speed");
for noise in(1.,3.,6.):
    for jit in(0.,.7):
        R={};
        for sd in range(3):
            V,mv=run(noise,jit,sd);base=cen(V,mv)
            for qp in(None,23,26,29):
                v=V if qp is None else enc(V,qp)[0][:T];E=cen(v,mv);R.setdefault(qp,[]).append((E,skip(v)))
        print("\nnoise %.0f grey, whole picture %s"%(noise,"still" if not jit else "jitters .7 px per frame"))
        for qp,q in R.items():
            E=np.mean([e for e,_ in q],0);A=np.array([e for e,_ in q]);f=np.r_[8:58,66:T];g=lambda Z:" | ".join("%.2f px/fr: %s"%(SP[k]," ".join("%+.2f"%Z[k*3+j] for j in range(3))) for k in range(4));print("  %-8s blocks equal to the frame before %.2f; lag %s ; whole-lash error %s"%("raw" if qp is None else "QP %d"%qp,np.mean([w for _,w in q]),g(E[:,f].mean(1)),"%.2f"%np.abs(A[:,:,f]).mean()))
