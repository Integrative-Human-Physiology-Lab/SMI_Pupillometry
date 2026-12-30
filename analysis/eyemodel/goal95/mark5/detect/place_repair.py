# M1. own place of the 42 lashes in EVERY opening from the traced lines. planted first: the fan itself with known moves, neighbours, missing parts, extra lines -> how often does a lash land on its neighbour? then real, one frame left out where possible
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/inside_known.py").read();exec(s[:s.index("def feat(")]);exec(s[s.index("def dens("):s.index("for e in(55625")].replace("[rs(x) for x in FL[i]]","[rs(x) for x in FL[i] if len(x)>=8]").replace("in FL[i]])","in FL[i] if len(x)>=8])"))
from concurrent.futures import ProcessPoolExecutor
import sys;ep=np.asarray(D["ep"]);G=[cKDTree(rs(a,1.)) for a in al]
def tree(Ls):
    P=[];V=[]
    for x in Ls:t=np.gradient(x,axis=0);P.append(x);V.append(t/np.hypot(*t.T)[:,None])
    return cKDTree(np.concatenate(P)),np.concatenate(V)
def best(x,T,pen):
    q=[(on(y,T)-pen*c,c,y) for c,y in moves(x)];q.sort(key=lambda z:-z[0]);b=q[0];t=x[-1]-x[0];n=np.array([-t[1],t[0]])/np.hypot(*t);s=lambda y:((y-x)@n).mean();alt=[z[0] for z in q if abs(s(z[2])-s(b[2]))>=3];return b[2],b[0],b[0]-max(alt),s(b[2])   # margin to the best place >= 3 px aside
def plant(a):
    seed,pen=a;r=np.random.default_rng(seed);Y=[];tr=[];nf=int(r.integers(1,4))
    com=r.normal(0,.5,2)
    for x in al:
        t=x[-1]-x[0];t/=np.hypot(*t);n=np.array([-t[1],t[0]]);d=r.normal(0,1.3);tr.append(d);Y.append(x+com+d*n+r.normal(0,2.5)*t)
    T=[]
    for _ in range(nf):
        Ls=[]
        for y in Y:
            z=y+np.cumsum(r.normal(0,.12,y.shape),0)+r.normal(0,.35,2);k=r.random()
            if k<.35:continue
            if k<.7 and len(z)>12:m=int(len(z)*r.uniform(.35,.8));a_=int(r.integers(0,len(z)-m+1));z=z[a_:a_+m]
            if len(z)>5:Ls.append(rs(z))
        for _ in range(14):p=al[r.integers(42)];c=p.mean(0)+r.normal(0,25,2);an=r.uniform(0,np.pi);Ls.append(c+np.linspace(-20,20,28)[:,None]*np.array([np.cos(an),np.sin(an)]))
        T.append(tree(Ls))
    o=[]
    for i,x in enumerate(al):
        y,s_,m,d=best(x,T,pen);t=x[-1]-x[0];n=np.array([-t[1],t[0]])/np.hypot(*t);o.append((s_,m,d-(tr[i]+com@n),nf,tr[i]+com@n))
    return o
def real(e):
    F=np.nonzero(ep==e)[0];T=dens(F);o=[]
    for x in al:
        y,s_,m,d=best(x,T,.012);ho=np.nan
        if len(F)>=2:
            k=len(F)//2;ya,_,_,_=best(x,T[:k],.012);ho=on(ya,T[k:])
        o.append((y,s_,m,d,on(x,T),ho,on(x,T[len(F)//2:]) if len(F)>=2 else np.nan))
    return e,len(F),o
if __name__=="__main__":
    with ProcessPoolExecutor(12) as ex:
        A=np.array([q for r in ex.map(plant,[(k,.012) for k in range(72)]) for q in r]);e=np.abs(A[:,2]);print("PLANTED, all: within 1 px %.2f, wrong by > 2.5 px %.2f | not moved at all would be within 1 px %.2f"%((e<1).mean(),(e>2.5).mean(),(np.abs(A[:,4])<1).mean()),flush=True)
        for s0 in(.35,.5,.65):
            for m0 in(0,.05,.1,.2):
                k=(A[:,0]>s0)&(A[:,1]>m0);print("   accepted when match > %.2f and margin > %.2f: %.2f of the lashes, within 1 px %.2f, wrong lash %.3f, median error %.2f px"%(s0,m0,k.mean(),(e[k]<1).mean(),(e[k]>2.5).mean(),np.median(e[k])))
        R_={};S=[]
        for e_,n,o in ex.map(real,np.unique(ep)):
            R_[int(e_)]=o;S+=[(n,)+tuple(q[1:]) for q in o]
        S=np.array(S);h=np.isfinite(S[:,5]);print("REAL, %d openings: match %.2f (flat %.2f) | on the other half of the frames %.2f (flat %.2f), n %d | sideways move sd %.2f px"%(len(R_),S[:,1].mean(),S[:,4].mean(),S[h,5].mean(),S[h,6].mean(),h.sum(),S[:,3].std()))
        for s0,m0 in((.35,.05),(.5,.1),(.5,.2)):k=(S[:,1]>s0)&(S[:,2]>m0);print("   accepted (match > %.2f, margin > %.2f): %.2f of all, sideways move sd %.2f px"%(s0,m0,k.mean(),S[k,3].std()))
    pickle.dump(dict(R=R_,plant=A),open("detect/place_repair.pkl","wb"));print("REPAIRDONE")
