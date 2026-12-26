from export2 import *
def fitmap(f,cen):   # function -> Map with affine fitted near the clump
    V=f(NG);w=np.exp(-((NG-cen)**2).sum(-1)/2/130**2).ravel();X=np.c_[(NG-cen).reshape(-1,2),np.ones(ny*nx)];B=np.linalg.lstsq(X*w[:,None]**.5,V.reshape(-1,2)*w[:,None]**.5,rcond=None)[0];A=B[:2].T;p=B[2];return Map(A,cen,p,V-((NG-cen)@A.T+p))
def cand(a):
    j,cn,c=a;v,A,c2=edge((0,50009,c,j,cn,True));return v,j,A,c2
if __name__=="__main__":
    cen0=np.array(O[0][2],float);G={0:{f:M(0,f) for f in O[0][3]}};info={0:(1.,50009)}
    for c in(1,2,3,4):
        fr=[f for f in sorted(O[c][3])][::1 if c in(1,2) else 2]
        with Pool(3) as p:r=p.map(cand,[(j,cen0,c) for j in fr],chunksize=4)
        r.sort(key=lambda q:-q[0]);print("clip",c+1,"best links to clip 1:",[(round(q[0],2),q[1]) for q in r[:4]],flush=True)
        ms=[]
        for v,j,A,c2 in r[:3]:
            E,q=local(full(0,50009),full(c,j),Map(A,cen0,c2));mj=M(c,j);ms.append((v,j,fitmap(lambda x:inv(mj,None,E(x)),cen0)))
        P=np.vstack([np.array(even(np.array(p)-o,10)) for k,p in S.items() if k.startswith("0|")]);a=ms[0][2](P)
        for v,j,m in ms[1:]:print("   agreement of link via",j,"with the best one: median %.1f px"%np.median(np.linalg.norm(m(P)-a,axis=1)))
        K_=ms[0][2];info[c]=(round(ms[0][0],2),ms[0][1]);G[c]={}
        for f in O[c][3]:mf=M(c,f);G[c][f]=fitmap(lambda x:mf(K_(x)),cen0)
    pickle.dump((G and {c:{f:(m.A,m.c,m.c2,m.R) for f,m in g.items()} for c,g in G.items()},info),open("global.pkl","wb"))
    LS={k.split("|")[2]:v for k,v in S.items() if k.startswith("0|")};import export2
    for c in(1,2,3,4):
        export2.M=lambda c,f:G[c][f];fs=np.linspace(CL[c][0],CL[c][1],14).astype(int);sheet(c,LS,[f for f in fs if f in G[c]],f"lnk{c}.png")
