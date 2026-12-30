# is the lash match made by the masks? same pipeline (near lamp, profile fixed) with: noise pictures / other frames' dark pattern / scrambled lid moves, same masks
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from caster_slope import *
SH=(-4,0,4)
def go(a):
    c,kind,seed,ab=a;ini();rng=np.random.default_rng(seed);fr,_,U,D,K=data(c,12);n=len(fr);C=layer.Dt[fr[0]]["ball"];f0=fr[int(np.hypot(*U.T).argmin())];ref=layer.Dt[f0]["xy"][::60];lid=layer.Dt[f0]["lid"]
    if kind=="lid moves scrambled":U=U[rng.permutation(n)]
    if kind=="pictures flipped sideways":D=[d[:,::-1].copy() for d in D]
    if kind=="pattern slid 60-160 px":
        dx,dy=rng.choice([-1,1])*rng.uniform(30,80),rng.uniform(-20,20);D=[cv2.warpAffine(d,np.float32([[1,0,dx],[0,1,dy]]),(394,540),borderMode=cv2.BORDER_REFLECT) for d in D]
    cd=cand(K,poses(U,ref,C),LI["near"],C,lid);S,w=learn(D,pick(cd,*ab),range(n));W=w>.3*np.percentile(w[w>.5],90);A,KA=lash(c,"net") if kind!="lid moves scrambled" else lash0(c);B=bp(S,.8);return c,kind,seed,np.array([[cor(B,W,A,KA,x,y) for x in SH] for y in SH])
_L={}
def lash0(c):return lash(c,"net")
if __name__=="__main__":
    KN=[("real",1),("lid moves scrambled",12),("pictures flipped sideways",1),("pattern slid 60-160 px",24)];ab=(.9,.2)
    with Pool(3) as P:Z=P.map(go,[(c,k,s,ab) for k,n in KN for s in range(n) for c in(0,1,4)],chunksize=2)
    pickle.dump(Z,open("detect/caster_null.pkl","wb"));real=None
    for k,n in KN:
        v=[];j=[]
        for s in range(n):g=[z[3] for z in Z if z[1]==k and z[2]==s];v.append([np.nanmax(q) for q in g]);j.append(np.nanmax(np.mean(g,0)))
        real=j[0] if k=="real" else real;print("%-28s same shift %.2f (max %.2f of %d) | per clip %s | as good as real: %d"%(k,np.mean(j),max(j),n,np.mean(v,0).round(2).tolist(),sum(x>=real for x in j)))
    from scipy.stats import spearmanr;G2=pickle.load(open("detect/caster_joint.pkl","rb"))[1];Q=pickle.load(open("detect/caster_slope.pkl","rb"))[0]
    for c in(0,1,4):
        R=[r for a,l,r in Q if a==c and l=="near"][0];o=[g for a,_,g in G2 if a==c][0];p=np.array([np.mean(R[q]) for q in PF]);m=np.array([np.nanmax(o[q]) if np.isfinite(o[q]).any() else np.nan for q in PF]);g=np.isfinite(m);h=np.array([1.36+q[0]*2+q[1]*4 for q in PF]);print("clip",c+1,"profiles: agreement shadows/lashes %.2f"%spearmanr(p[g],m[g])[0],"| height at 2 mm: shadows best %.1f, lashes best %.1f"%(h[p.argmax()],h[np.nanargmax(m)]))
