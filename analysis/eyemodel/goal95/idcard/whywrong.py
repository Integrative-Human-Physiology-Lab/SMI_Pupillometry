"""is the turning-lid model wrong, or its settings? frames 1-4 from the lowest lid where the search put a lash on a separately found line at BOTH ends: known places. px error of: ride | turn with pose from the lid line | turn with the pose fitted to HALF the lashes, judged on the other half | same freedom without 3D (flat affine, 6 numbers) fitted and judged the same way."""
import posepred as M,lash_strip as S,numpy as np,pickle
from scipy.optimize import least_squares as LS
K=S.K;BP={q[0]:q[3] for q in pickle.load(open(K.OUT+"band.pkl","rb")) if q[2]};rs=np.random.default_rng(0);R={}
E=lambda P,Q:np.array([np.hypot(*(a-b).T).mean() for a,b in zip(P,Q)])
def lifted(Q,f0,h0,k):
    o=[]
    for p in Q:s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]/57.4;o.append(M.lift(p,h0+k*s)[0])
    return o
for c,t in M.LOW.items():
    F=M.FF[c];f0=F[t]
    for i in range(max(0,t-4),min(len(F),t+5)):
        if i==t:continue
        f=F[i];g=(S.online(f,BP[c][f][0])>.7);n=g.sum()
        if n<8:continue
        A=np.array([K.toxy(f0,q) for q in np.array(BP[c][f0][0])[g]]);B=np.array([K.toxy(f,q) for q in np.array(BP[c][f][0])[g]]);d=abs(i-t);dl=S.H[f]-S.H[f0];r=R.setdefault(0 if abs(dl)<15 else 1,{});ad=lambda k,v:r.setdefault(k,[]).extend(v)
        ad("rides the lid line",E([K.toxy(f,K.touv(f0,a)) for a in A],B));z,_=M.pose(f0,f);ad("turn, pose from lid line",E(M.carry(A,z,f0,f),B))
        for _ in range(4):
            q=rs.permutation(n);h,u=q[:n//2],q[n//2:]
            for nm,h0,k in(("turn, pose from half the lashes, standing off as in 12-26",.5,.6),("same, lying flat on the eye",.01,0),("same, twice as steep",.5,1.2),("same, pointing INTO the eye (control)",6.,-.6)):
                X=lifted(A,f0,h0,k);o=min((LS(lambda z:np.r_[np.concatenate([(M.proj((X[j]-M.T)@M.Ro.from_rotvec(z[:3]).as_matrix().T+M.T+z[3:6])-B[j]).ravel() for j in h])/3,z[3:6]*3],np.r_[a,0,0,0,0,0],loss="soft_l1") for a in(0,.2,-.2)),key=lambda o:o.cost);z6=o.x;ad(nm,E([M.proj((X[j]-M.T)@M.Ro.from_rotvec(z6[:3]).as_matrix().T+M.T+z6[3:6]) for j in u],B[u]));ad(nm+" slide mm",[np.linalg.norm(z6[3:6])]);ad(nm+" turn deg per 100 px lid",[np.degrees(z6[0])/(-dl/100)] if abs(dl)>15 else [])
            a=np.concatenate(A[h]);W=np.linalg.lstsq(np.c_[a,np.ones(len(a))],np.concatenate(B[h]),rcond=None)[0];ad("flat move, 6 numbers from half the lashes",E([np.c_[x,np.ones(len(x))]@W for x in A[u]],B[u]))
for b in sorted(R):
    print("\nlid moved",("under 15 px" if b==0 else "15 px or more"),"| px error on lashes with a known place")
    for k,v in R[b].items():print("  %-62s median %.2f, mean %.2f (%d)"%(k,np.median(v) if len(v) else np.nan,np.mean(v) if len(v) else np.nan,len(v)))
print("WHYDONE")
