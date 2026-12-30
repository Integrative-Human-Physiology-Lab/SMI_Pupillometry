# 1, 2, 3 lights: best assignment of lashes to stripes (one lash makes one stripe per light), real stripes against fake ones with the same freedom
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import lights as Q
from lights import *
from scipy.optimize import linear_sum_assignment as lsa
CAP=15.
def fakes():
    S0={n:{k:(v[0].copy(),v[1]) for k,v in d.items()} for n,d in Q.ST.items()};out={}
    def mk(fn):return {n:{k:(fn(n,k,v[0]),v[1]) for k,v in d.items()} for n,d in S0.items()}
    out["real"]=S0;mx={n:np.mean([v[0][:,0].mean() for v in d.values()]) for n,d in S0.items()}
    out["mirrored"]=mk(lambda n,k,p:np.c_[2*mx[n]-p[:,0],p[:,1]])
    ks=list(S0["low"]);rot={k:ks[(i+2)%6] for i,k in enumerate(ks)}
    out["high set mixed up"]={"low":S0["low"],"high":{k:S0["high"][rot[k]] for k in ks}}
    out["high moved 30 px"]=mk(lambda n,k,p:p+[30 if n=="high" else 0,0]);out["high moved -30 px"]=mk(lambda n,k,p:p-[30 if n=="high" else 0,0]);return out
def solve(res,sets):   # res: lights x lash x stripe; sets: tuples of light index -> cost
    b=(1e9,None,None)
    for s in sets:
        c=np.vstack([res[i] for i in s]);r,k=lsa(np.minimum(c,CAP));v=np.minimum(c,CAP)[r,k].mean()
        if v<b[0]:b=(v,s,[(int(a//len(s)) if False else int(a),int(j)) for a,j in zip(r,k)])
    return b
def run(a):
    name,ST_=a;Q.ST=ST_;A=[("dir",(az,el)) for az in range(-85,86,5) for el in range(-40,61,5)]+[("lamp",k) for k in LAMP];return name,A,np.nan_to_num(np.array([pairres(x)[2] for x in A]),nan=99).mean(-1),np.array([0])
if __name__=="__main__":
    with Pool(3) as P_:RR=P_.map(run,list(fakes().items()),chunksize=1)
    Z=np.load("detect/lights.npz",allow_pickle=True)["h"];D={}
    for name,A,res,_ in RR:
        n=len(A)-3;lab=lambda i:"az %d el %d"%A[i][1] if A[i][0]=="dir" else "lamp "+A[i][1];o=[]
        v1=[solve(res,[(i,)])[0] for i in range(len(A))];b1=int(np.argmin(v1[:n]));o.append((v1[b1],(b1,)))
        # 2 and 3 lights: greedy from many starts, then exchange
        best={2:(9e9,None),3:(9e9,None)};cand=[i for i in np.argsort([np.sort(np.minimum(r,CAP).min(0))[:3].sum() for r in res[:n]])[:160]]
        for i,j in itertools.combinations(cand,2):
            v=np.minimum(np.vstack([res[i],res[j]]).min(0),CAP).mean()
            if v<best[2][0]:v=solve(res,[(i,j)])[0]
            if v<best[2][0]:best[2]=(v,(i,j))
        for k in range(n):
            v=solve(res,[(*best[2][1],k)])[0]
            if v<best[3][0]:best[3]=(v,(*best[2][1],k))
        o+=[best[2],best[3]];print("\n%s stripes"%name)
        for v,s in o:
            _,_,m=solve(res,[s]);print("  %d light(s): %.2f px"%(len(s),v),"|",", ".join(lab(i) for i in s),"|"," ".join("%s->%s(L%d %.1f)"%(LS[a%6],SN[j],a//6+1,min(res[s[a//6]][a%6,j],99)) for a,j in sorted(m,key=lambda q:q[1])))
        L3=list(range(n,n+3));print("  goggle lamps:",", ".join("%s %.2f"%(A[i][1],v1[i]) for i in L3),"| near+temporal %.2f | far+temporal %.2f | all three %.2f"%tuple(solve(res,[s])[0] for s in((n,n+2),(n+1,n+2),(n,n+1,n+2))))
        w=np.array(v1[:n]);g=[A[i][1] for i in np.where(w<w.min()+.5)[0]];print("  one light within 0.5 px of best: %d directions, az %d..%d el %d..%d"%(len(g),min(q[0] for q in g),max(q[0] for q in g),min(q[1] for q in g),max(q[1] for q in g)));D[name]=res
    np.savez_compressed("detect/lights_assign.npz",**{k.replace(" ","_"):v for k,v in D.items()})
