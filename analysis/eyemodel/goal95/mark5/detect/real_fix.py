# lines sit beside their lashes in other openings. two repairs, scored with the checked ruler (real_off.py):
# A steady: one smooth offset per lash place, learnt on half of the openings, scored on the other half (3 rounds). B own: per frame each lash gets a shift + tilt, learnt on every second piece, scored on the pieces between; strength from half 1. control B: offsets borrowed from another random frame
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from real_off import *
def rs(x,n=2.):d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1]+1e-6,n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
def prof(x,E):   # per lash: places x offsets, steps of 2 px of the list line; soft average over 24 px
    o=[]
    for q in x:n=nrm(q);S=mc(E,[q[:,1,None]+OO*n[:,1:],q[:,0,None]+OO*n[:,:1]],order=1,mode="constant");o.append(S)
    return o
def jobp(a):f,x=a;return prof(x,cv2.imread(T+f"m{f}.png",0).astype(np.float32))
def pk(s,lim=8):   # peak offset + height of a profile
    s=np.where(np.abs(OO)<=lim,s,-1e9);k=int(s.argmax());return OO[k],s[k]-np.median(s[np.abs(OO)<=lim])
def pieces(S,st):return [(a,min(a+st,len(S))) for a in range(0,max(1,len(S)-st//2),st)]
def sc(z):z=np.array(z);g=abs(z[z[:,1]>40,0]);return "median %.2f, under 1 px %.2f, under 2 px %.2f (n %d)"%(np.median(g),(g<1).mean(),(g<2).mean(),len(g))
if __name__=="__main__":
    fs=good;ep=np.cumsum(np.r_[0,np.diff(fs)>60]);h=ep%2;K=len(G[fs[0]]);step_=[max(np.median(np.hypot(*np.diff(G[fs[0]][i],axis=0).T)),.1) for i in range(K)];ST=[max(1,int(round(24/s))) for s in step_]
    with ProcessPoolExecutor(12) as ex:
        def run(D,fr):return list(ex.map(jobp,[(f,D[f]) for f in fr],chunksize=6))
        fin={}
        for tr in(0,1):
            D={f:[q.copy() for q in G[f]] for f in fs};te=[i for i in range(len(fs)) if h[i]!=tr];ti=[i for i in range(len(fs)) if h[i]==tr]
            print("learn on half %d | before, other half: %s"%(tr+1,sc([pk(P[k][a:b].mean(0)) for P in run(G,[fs[i] for i in te]) for k in range(K) for a,b in pieces(P[k],ST[k])])),flush=True)
            for rd in range(3):
                Ps=run(D,[fs[i] for i in ti]);C=[]
                for k in range(K):   # mean profile over openings along the lash, smoothed over ~24 px, best smooth path (Viterbi, 1 step of .5 px per place costs)
                    M=np.zeros_like(Ps[0][k],float);oo=np.unique(ep[ti])
                    for e in oo:M+=np.mean([Ps[j][k] for j,i in enumerate(ti) if ep[i]==e],0)
                    M=g1(M/len(oo),ST[k]/3,axis=0,mode="nearest")-.6*np.abs(OO);n=len(OO);cost=6*np.abs(np.subtract.outer(OO,OO));V=M[0];B=[]
                    for r in M[1:]:q=V[None]-cost;B.append(q.argmax(1));V=q.max(1)+r
                    j=[int(V.argmax())]
                    for b in B[::-1]:j.append(int(b[j[-1]]))
                    C.append(g1(OO[j[::-1]],ST[k]/4,mode="nearest"))
                for f in fs:D[f]=[q+c[:,None]*nrm(q) for q,c in zip(D[f],C)]
                Pt=run(D,[fs[i] for i in te]);print("   A steady, round %d: %s | biggest move this round %.1f px"%(rd+1,sc([pk(P[k][a:b].mean(0)) for P in Pt for k in range(K) for a,b in pieces(P[k],ST[k])]),max(np.abs(c).max() for c in C)),flush=True)
            fin[tr]=D
            r=np.random.default_rng(1);ot=[int(r.choice([j for j,i2 in enumerate(te) if ep[i2]!=ep[i]])) for i in te]
            for lam in(0.,.3,1.,3.):
                res={0:[],1:[],2:[]}
                fitd={}
                for j,P in enumerate(Pt):
                    for k in range(K):
                        pc=pieces(P[k],ST[k]);
                        if len(pc)<2:continue
                        for odd in(0,1):
                            tr_=[p for n,p in enumerate(pc) if n%2==odd];b=(-1e9,0,0);L_=len(P[k])
                            for t in(-2,-1,0,1,2):
                                for s in np.arange(-5,5.01,.5):
                                    z=np.mean([P[k][int((a+c)/2)-max(1,(c-a)//2):int((a+c)/2)+max(1,(c-a)//2)].mean(0)[int(np.clip(round((s+t*((a+c)/L_-1)+8)/.5),0,32))] for a,c in tr_])-lam*(s*s+2*t*t);b=max(b,(z,s,t))
                            fitd[j,k,odd]=b[1:]
                for j,P in enumerate(Pt):
                    for k in range(K):
                        pc=pieces(P[k],ST[k]);L_=len(P[k])
                        if len(pc)<2:continue
                        for odd in(0,1):
                            for n,(a,c) in enumerate(pc):
                                if n%2==odd:continue
                                o,hh=pk(P[k][a:c].mean(0));v=(a+c)/L_-1;s,t=fitd[j,k,odd];s2,t2=fitd[ot[j],k,odd];res[0].append((o,hh));res[1].append((o-s-t*v,hh));res[2].append((o-s2-t2*v,hh))
                print("   B own move, cost %.1f, pieces not used: before %s | after %s | move borrowed from another opening %s"%(lam,sc(res[0]),sc(res[1]),sc(res[2])),flush=True)
    pickle.dump(fin,open(T+"real_fix.pkl","wb"));print("FIXDONE")
