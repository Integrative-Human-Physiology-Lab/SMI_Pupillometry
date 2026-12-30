# chosen setting (.02). real: only the surer lashes; same lashes flat; and the SAME places tried in ANOTHER opening (if a place is just the general better shape, it helps there too = model error, not a move of this blink)
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/place_joint.py").read();exec(s[:s.index('if __name__=="__main__":')])
f0=int(np.flatnonzero((SI==0)&(LO==0)&(np.abs([p[0] for p in par])<1e-9))[0])
def one(e):
    F=np.nonzero(ep==e)[0]
    if len(F)<2:return None
    T=dens(F);h=len(F)//2;o=[]
    for A,B in((T[:h],T[h:]),(T[h:],T[:h])):
        U,_=cost(A,.012);V=cost(B,0)[1];z,m=solve(U,.02,.4);o.append((z,m,V))
    return int(e),len(F),o
if __name__=="__main__":
    with ProcessPoolExecutor(14) as ex:R=[r for r in ex.map(one,np.unique(ep)) if r]
    r=np.random.default_rng(1);I=np.arange(N);A=[]
    for a,(e,n,o) in enumerate(R):
        for z,m,V in o:
            ot=[R[b] for b in r.permutation(len(R)) if b!=a][:12];W=np.mean([q[2][0][2] for q in ot],0)
            for i in I:A.append((e,n,m[i],V[i,z[i]]-V[i,f0],W[i,z[i]]-W[i,f0],V[i,f0],abs(SI[z[i]]),i,SI[z[i]]))
    A=np.array(A)
    for lab,k0 in(("2-4 frames",A[:,1]<5),("5 and more",A[:,1]>=5)):
        for q in(0,.5,.75):
            k=k0&(A[:,2]>=np.quantile(A[k0,2],q));E=np.unique(A[k,0]);b=np.array([A[k&(A[:,0]==e),3].mean() for e in E]);bs=np.array([r.choice(b,len(b)).mean() for _ in range(2000)]);print("%s, surest %3.0f %%: gain on the unseen half %+.3f (95 %% %+.3f to %+.3f) | the same places in other openings %+.3f | moved more than 1 px %.2f"%(lab,100*(1-q),b.mean(),*np.quantile(bs,[.025,.975]),A[k,4].mean(),(A[k,6]>1).mean()))
    k=A[:,1]>=5;v=np.array([[np.mean(A[k&(A[:,0]==e)&(A[:,7]==i),8]) for i in I] for e in np.unique(A[k,0])]);print("long openings: sd of a lash's place between openings %.2f px, its lasting offset over openings sd %.2f px (chance from the first number: %.2f)"%(v.std(0,ddof=1).mean(),v.mean(0).std(),v.std(0,ddof=1).mean()/np.sqrt(len(v))));print("lasting offsets:",{i:round(x,1) for i,x in enumerate(v.mean(0)) if abs(x)>2});print("two halves of one opening, same lash: places differ by median %.1f px (long), %.1f px (short)"%tuple(np.median([np.abs(SI[o[0][0]]-SI[o[1][0]]) for _,n,o in R if (n>=5)==c]) for c in(True,False)))
