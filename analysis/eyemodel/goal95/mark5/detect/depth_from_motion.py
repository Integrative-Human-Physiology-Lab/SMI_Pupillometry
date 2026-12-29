# is there DEPTH in the way the lashes move? stiff object seen by a far camera: x_t = A_t [X,Y] + b_t + c_t Z. fit A_t,b_t per frame on the reference positions; what is left must be ONE number Z per point times one 2-vector per frame.
# check: Z from one half of the frames against Z from the other half, on points left out of the per-frame fits (5 folds). control: the same with each frame's leftovers shuffled among neighbouring points (within 12 px)
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import pickle
D=pickle.load(open("detect/layer_data.pkl","rb"))
def resid(T,P,w):   # quadratic-free: affine per frame, robust
    R=np.zeros_like(T);B=np.c_[P-P.mean(0),np.ones(len(P))]
    for t in range(len(T)):
        ww=w.copy()
        for _ in range(4):
            C=np.linalg.lstsq(B*ww[:,None],T[t]*ww[:,None],rcond=None)[0];r=T[t]-B@C;ww=w/np.maximum(1,np.hypot(*r.T)/1.5)
        R[t]=r
    return R
def one(R):    # best single Z: first left vector over points
    M=R.transpose(1,0,2).reshape(R.shape[1],-1);U,S,V=np.linalg.svd(M,full_matrices=False);return U[:,0]*S[0],S[0]**2/(S**2).sum(),S[1]**2/(S**2).sum()
out={}
for nm,fr in(("mt4a",50006),("mt4",50040),("mt5",63507)):
    z=np.load(f"nets/{nm}.npz");F=list(z["frames"]);k=z["fb"]<1.;T=z["tr"][:,k].astype(float);q=min(D,key=lambda f:abs(f-fr));t0=F.index(min(F,key=lambda f:abs(f-q)));P=T[t0];lid=np.interp(P[:,0],np.arange(787),D[q]["lid"]);dd=P[:,1]-lid;s=(dd>-15)&(dd<200)&(P[:,0]<740);T=T[:,s];P=T[t0]
    _,u=np.unique((P/2).round(),axis=0,return_index=True);T=T[:,u];P=T[t0];n=len(P);h=T.shape[0];A,B_=(np.arange(h)<h//2),(np.arange(h)>=h//2);R=resid(T,P,np.ones(n));tv=np.median(np.hypot(*(T-P).transpose(2,0,1)),1)
    za,s1,s2=one(R[A]);zb,q1,q2=one(R[B_]);r=abs(spearmanr(za,zb)[0]);rs=np.random.default_rng(0);nb=cKDTree(P).query_ball_point(P,12);c=[]
    # beyond position: compare after taking out everything smooth in (x,y) (quadratic + cubic), neighbours only
    X=(P-P.mean(0))/P.std(0);Q=np.c_[[X[:,0]**i*X[:,1]**j for i in range(4) for j in range(4-i)]].T;de=lambda v:v-Q@np.linalg.lstsq(Q,v,rcond=None)[0];rr=abs(spearmanr(de(za),de(zb))[0])
    for _ in range(20):
        pm=np.array([rs.choice(v) for v in nb]);y,_,_=one(R[B_][:,pm]);c.append(abs(spearmanr(de(za),de(y))[0]))
    print("%s: %d frames, %d lash points, travel up to %.0f px | left after the flat fit %.2f px rms | one depth explains %.0f %% / %.0f %% of it (2nd: %.0f / %.0f) | depth from first vs second half: %.2f; after removing all smooth trends %.2f (neighbours shuffled %.2f)"%(nm,h,n,tv.max(),np.sqrt((R**2).sum(-1).mean()),100*s1,100*q1,100*s2,100*q2,r,rr,np.mean(c)));out[nm]=(P,za,zb,t0,F)
pickle.dump(out,open("detect/depth_from_motion.pkl","wb"))
