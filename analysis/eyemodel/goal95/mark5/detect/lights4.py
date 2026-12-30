# lights3.py with the left clump as TWO CROSSING lashes at full length (Valentin, clip 2 frame 25, clip 5 frame 1); the left clump as tracked by missing.py / follow_left.py and without the line right of 19: Lash 5, two lashes left of K, and the split stripe as two branches. Shadow s1a and s1b share the upper part.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import lights as Q
from lights import *
L5=json.load(open("detect/lash5.json"))
def add(HR):
    m=json.load(open("detect/missing.json"));a=[np.array(l["p"]) for l in m["42617"]];sm=lambda q:cv2.GaussianBlur(rs(np.array(q,float),60)[:,None].astype(np.float32),(1,9),0,borderType=cv2.BORDER_REPLICATE)[:,0].astype(float)
    P=dict(M=sm(np.vstack([a[2],[(396,541)],a[4][3:]])),N=sm(np.vstack([a[12],[(376,512),(392,541),(394,570),(395,592)]])));X={"42617":P,"42623":{k:q+[-15,-117] for k,q in P.items()}}   # crossing pair: long end right (seen), short end down (length from frame 25, 55 px, not seen separately here)
    for f,d in X.items():
        for k,q in d.items():HR[f][k]=[None,(np.array(q,float)+[900,0]).tolist(),None,(np.array(q,float)+[900,0]).tolist()]
        HR[f]["H"]=[None,L5[f],None,L5[f]]
add(Q.HR);Q.LS="ABCDEFHMN"
for n,a,b in(("low",[(462,585),(457,622),(459,643),(440,660),(429,681)],[(462,585),(457,622),(459,643),(467,670),(459,702)]),("high",[(453,478),(446,505),(441,527),(430,565),(435,600)],[(453,478),(446,505),(445,527),(449,555),(446,580)])):
    d=Q.WP[n];d.pop("s1",None);Q.ST[n].pop("s1",None);Q.ST[n]["s1a"]=snap(n,a,4);Q.ST[n]["s1b"]=snap(n,b,4)
Q.SN=list(Q.ST["low"])
_r=Q.pairres
def pairres(a):
    kind,arg=a;L=Ld(*arg) if kind=="dir" else LAMP[arg];n1,n2=len(Q.LS),len(Q.SN);out=np.full((n1,n2),99.);H=np.zeros((n1,n2,3));i=np.clip(np.searchsorted(HZ,HP)-1,0,len(HZ)-2);w=(HP-HZ[i])/(HZ[i+1]-HZ[i]);J=np.arange(NP)
    for li,l in enumerate(Q.LS):
        D=np.zeros((2,n2,len(KN)))
        for ni,n in enumerate(("low","high")):
            t=table(rs(Q.HR[FR[n]][l][3 if l!="F" else 1],NP),L);X=t[J[None],i]*(1-w[...,None])+t[J[None],i+1]*w[...,None];X=np.where(np.isfinite(X),X,1e4);X=np.concatenate([X,(X[:,1:]+X[:,:-1])/2],1).astype(np.float32)
            for si,s in enumerate(Q.SN):p=Q.ST[n][s][0][::2].astype(np.float32);D[ni,si]=np.minimum(np.sqrt(((X[:,None]-p[None,:,None])**2).sum(-1).min(2)),40).mean(1)
        z=D.mean(0)+.15*np.abs(KN[:,0]-2*KN[:,1]+KN[:,2])[None];j=z.argmin(1);out[li]=D.mean(0)[np.arange(n2),j];H[li]=KN[j]
    return out,H
GR=[("dir",(az,el)) for az in range(-85,86,5) for el in range(-40,61,5)]+[("lamp",k) for k in LAMP]
def run(a):
    name,S=a;Q.ST=S;return name,np.array([pairres(g)[0] for g in GR])
if __name__=="__main__":
    from scipy.optimize import linear_sum_assignment as lsa
    S0={n:dict(Q.ST[n]) for n in Q.ST};mk=lambda fn:{n:{k:(fn(n,v[0]),v[1]) for k,v in d.items()} for n,d in S0.items()};mx={n:np.mean([v[0][:,0].mean() for v in d.values()]) for n,d in S0.items()}
    F=[("real",S0),("high -30",mk(lambda n,p:p-[30*(n=="high"),0])),("mirrored",mk(lambda n,p:np.c_[2*mx[n]-p[:,0],p[:,1]])),("high +30",mk(lambda n,p:p+[30*(n=="high"),0]))]
    with Pool(3) as P_:RR=P_.map(run,F,chunksize=1)
    nm=dict(zip("ABCDEFHMN",("a","b","c","18","?","19","Lash 5","left long","left short")));n=len(GR)-3
    for name,res in RR:
        def sv(s):c=np.minimum(np.vstack([res[i] for i in s]),15);r,k=lsa(c);return c[r,k].mean(),r,k
        v=np.array([sv((i,))[0] for i in range(len(GR))]);b=int(v[:n].argmin());g=[GR[i][1] for i in np.where(v[:n]<v[:n].min()+.5)[0]];_,r,k=sv((b,))
        c2=min(((sv((b,j))[0],j) for j in range(n)));c3=min(((sv((b,c2[1],j))[0],j) for j in range(n)))
        print("\n%s: 1 light %.2f px at az %d el %d (within .5: az %d..%d el %d..%d)"%(name,v[b],*GR[b][1],min(q[0] for q in g),max(q[0] for q in g),min(q[1] for q in g),max(q[1] for q in g)),"|"," ".join("%s->%s %.1f;"%(Q.SN[j],nm[Q.LS[a]],res[b][a,j]) for a,j in sorted(zip(r,k),key=lambda q:q[1])));print("   +2nd light %.2f (az %d el %d), +3rd %.2f; lamps near %.2f far %.2f temporal %.2f"%(c2[0],*GR[c2[1]][1],c3[0],*v[n:]))
        if name=="real":
            for j,s in enumerate(Q.SN):o=np.argsort(res[b][:,j])[:3];print("   ",s,", ".join("%s %.1f"%(nm[Q.LS[q]],res[b][q,j]) for q in o))
    np.savez_compressed("detect/lights4.npz",**{a.replace(" ","_"):r for a,r in RR})
