# is the stop rule good over long stretches, and why do chains stop? chains run THROUGH other good frames (up to 25 steps), error known at each of them
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from track_write import *
def lchain(a):
    g,s=a;f=g;x=G[g];o=[];I0=np.load(T+f"p{g}.npy");Ia=I0
    for k in range(1,26):
        f+=s
        if not os.path.exists(T+f"p{f}.npy"):break
        Ib=np.load(T+f"p{f}.npy");y=direct(G[g],step(x,Ia,Ib,None,"flow"),I0,Ib);c=like(G[g],y,I0,Ib);c0=like(x,x,Ia,Ib);mv=float(np.median(np.hypot(*(np.concatenate(y)-np.concatenate(x)).T)));P0=np.concatenate(G[g]);M=np.linalg.lstsq(np.c_[P0,np.ones(len(P0))],np.concatenate(y),rcond=None)[0].T[:,:2]
        o.append((k,f,c,mv,c0,float(np.median(np.hypot(*(np.concatenate(y)-P0).T))),float(np.linalg.det(M)),np.median(dist(y,G[f])) if f in G else np.nan));x=y;Ia=Ib
        if c<.21:break
    return g,s,o
if __name__=="__main__":
    with ProcessPoolExecutor(12) as ex:C=list(ex.map(lchain,[(g,s) for g in good for s in(1,-1)],chunksize=2))
    pickle.dump(C,open(T+"long.pkl","wb"));ep=dict(zip(good,np.cumsum(np.r_[0,np.diff(good)>60])));z=np.load("../../../fullrec/frames.npz",allow_pickle=True)["openness"]
    A=np.array([(ep[g]%2,min(q[2] for q in o[:i+1]),q[7],q[0],q[5]) for g,s,o in C for i,q in enumerate(o) if q[7]==q[7]])
    for lo,hi in((1,1),(2,5),(6,12),(13,25)):
        k=(A[:,3]>=lo)&(A[:,3]<=hi);print("steps %d-%d: n %d |"%(lo,hi,k.sum())," | ".join("like %.2f-%.2f: n %d err %.2f <2px %.2f"%(a,b,len(q),np.median(q) if len(q) else np.nan,(q<2).mean() if len(q) else np.nan) for a,b in((-1,.21),(.21,.4),(.4,.6),(.6,.8),(.8,1)) for q in [A[k&(A[:,1]>=a)&(A[:,1]<b),2]]))
    for t in(.3,.4,.5,.6,.7):q=A[(A[:,0]==0)&(A[:,1]>=t)&(A[:,3]>1)];r=A[(A[:,0]==1)&(A[:,1]>=t)&(A[:,3]>1)];print("limit %.1f, more than one step: half 1 within 2 px %.2f (n %d), half 2 %.2f (n %d, median %.2f)"%(t,(q[:,2]<2).mean(),len(q),(r[:,2]<2).mean(),len(r),np.median(r[:,2])))
    S=[(o[-1],z[g],z[o[-1][1]]) for g,s,o in C if o and o[-1][2]<.21];print("chains",len(C),"stopped by likeness",len(S),"at step (median)",np.median([q[0][0] for q in S]),"| movement in that step px: median %.1f, 25-75 %% %.1f-%.1f"%(np.median([q[0][3] for q in S]),*np.percentile([q[0][3] for q in S],[25,75])),"| likeness before moving %.2f"%np.median([q[0][4] for q in S]),"| eye openness start %.2f, at stop %.2f"%(np.median([q[1] for q in S]),np.median([q[2] for q in S])))
    d=np.array([q[2]-q[1] for q in S]);print("eye closing at stop %.2f, opening %.2f of stops"%((d<-.05).mean(),(d>.05).mean()));print("LONGDONE")
