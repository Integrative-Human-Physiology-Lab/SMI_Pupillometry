from link import *
import export2
if __name__=="__main__":
    D,info=pickle.load(open("global.pkl","rb"));G={c:{f:Map(*q) for f,q in g.items()} for c,g in D.items()};cen0=np.array(O[0][2],float)
    LS={k.split("|")[2]:v for k,v in S.items() if k.startswith("0|")};P=[np.array(even(np.array(p)-o,24)) for p in LS.values()]
    def vis(c,f,m):   # are there lash-like dark lines at all in the clump area?
        h=full(c,f);e=ridge(h);q=m(np.vstack(P));x0,y0=q.min(0)-15;x1,y1=q.max(0)+15;a=e[int(max(0,y0)):int(max(1,y1)),int(max(0,x0)):int(max(1,x1))];return float(np.quantile(a,.93)) if a.size>400 else 0.
    v={c:{f:vis(c,f,G[c][f]) for f in G[c]} for c in G}
    for c in v:print("clip",c+1,"lash strength",[(f,round(v[c][f]*100)) for f in sorted(v[c])][::3])
    # segment after the hidden part of clip 2: direct link
    r=[]
    for f in range(42636,42651):
        s,j,A,c2=cand((f,cen0,1));r.append((s,f,A,c2))
    r.sort(key=lambda q:-q[0]);print("clip 2 second part, direct links",[(round(q[0],2),q[1]) for q in r[:5]])
    Pv=np.vstack(P);ms=[]
    for s,f,A,c2 in r[:3]:
        E,_=local(full(0,50009),full(1,f),Map(A,cen0,c2));ms.append((f,E));print("  direct vs chain at",f,"median %.1f px"%np.median(np.linalg.norm(E(Pv)-G[1][f](Pv),axis=1)))
    f0,E=ms[0];root=M(1,f0)
    for f in range(42636,42651):
        mf=M(1,f);G[1][f]=fitmap(lambda x:mf(inv(root,None,E(x))),cen0)
    export2.M=lambda c,f:G[c][f];sheet(1,LS,[42611]+list(range(42637,42650,2)),"fin1.png")
    pickle.dump(({c:{f:(m.A,m.c,m.c2,m.R) for f,m in g.items()} for c,g in G.items()},v),open("final.pkl","wb"))
