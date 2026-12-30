"""three witnesses per frame: the frame itself (all tools mixed), the memory that came from the past, the memory that came from the future. the memories say where each lash should be from OTHER frames (2 nearest + 3 with the lid most alike), movement by lash line + flow.
every curve is a VERSION. versions on the same line form one lash; the version with the most support is shown first, the others are KEPT under it (K / trident rule).
support per point = share of the other two witnesses with a line there (3.5 px, 20 deg) and the map value; usage: vote.py clips -> final_{clip}.pkl {frame: [ {versions:[(curve, support, witness, id)], ...} ]}"""
from recon import *;from tracer import rs,tang,an,on,judge;from scipy.spatial import cKDTree
def mem(a):
    c,w,f=a;global _C
    W,V=setup() if "_C" not in globals() else _C[:2]
    if "_C" not in globals():globals()["_C"]=[W,V,{}]
    D=_C[2]
    if (c,w) not in D:D[c,w]=pickle.load(open(B+f"recon_{c}_{w}.pkl","rb"))[0]
    L=D[c,w];fr=[g for k,g in FR if k==c and g!=f];m=lambda g:float(V.TOP[g][:787].mean());src=sorted(fr,key=lambda g:abs(g-f))[:2]+[g for g in sorted(fr,key=lambda g:abs(m(g)-m(f))) if abs(g-f)>2][:3];S=[(g,np.array([[1.,0,0],[0,1,0]]),V.field(g,f)) for g in src];o=[]
    for q in L:
        h=type("H",(),{})();h.at=q[6];x,sp=W.predict_(h,S)
        if x is not None and q[1]>=5 and len(x)>=7:o.append((f"{w[0]}{q[0]}",q[1]/q[2],rs(np.asarray(x,float))))
    return a,o
def support(x,others):return np.mean([on(np.concatenate(P),np.concatenate([an(l) for l in P]),cKDTree(np.concatenate(P)),x,an(x),3.5) if P else np.zeros(len(x),bool) for P in others],0)
def fuse(f,own,F,Bk,E,look):
    own=[rs(np.asarray(l,float)) for l in own if len(l)>4];W_=[("own",i,l) for i,l in enumerate(own)]+[("past",i,l) for i,_,l in F]+[("future",i,l) for i,_,l in Bk];by={k:[l for w,_,l in W_ if w==k] for k in("own","past","future")};V=[]
    for w,i,l in W_:
        if len(l)<8:continue
        s=support(l,[by[k] for k in by if k!=w]);v=look(E,l,tang(l));V.append(dict(x=l,w=w,id=i,s=s,v=v,q=float((s+np.clip(v,0,1)*.5).sum())))
    V.sort(key=lambda d:-d["q"]);G=[]
    for d in V:       # same line as a lash already there -> a version of it; else a new lash
        best=None
        for g in G:
            y=g[0]["x"];k=cKDTree(y);h=on(y,an(y),k,d["x"],an(d["x"]),4.).mean();h2=on(d["x"],an(d["x"]),cKDTree(d["x"]),y,an(y),4.).mean()
            if max(h,h2)>=.6 and (best is None or max(h,h2)>best[0]):best=(max(h,h2),g)
        (best[1].append(d) if best else G.append([d]))
    return G
def shown(G,lo):return [g[0]["x"] for g in G if g[0]["s"].mean()>=lo]
def fz(a):
    f,own,F,Bk=a;W,_=setup() if "_L" not in globals() else (_L,None);globals()["_L"]=W;return f,fuse(f,own,F,Bk,emap(f),W.look)
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor;C=[int(x) for x in sys.argv[1:]] or [0,1,2,4];LN=pickle.load(open(B+f"lines_{OFFS}.pkl","rb"));Q=json.load(open(M+"lines.json"))["lines"];T={f:[rs(np.array(q["pts"],float)-[900,0]) for q in Q if q["frame"]==f] for f in CL};f1=lambda r:2*r[0]*r[1]/(r[0]+r[1]+1e-9);A=[]
    with ProcessPoolExecutor(8) as ex:
        LN.update(dict(ex.map(lin,[f for c,f in FR if c in C and f not in LN])));pickle.dump(LN,open(B+f"lines_{OFFS}.pkl","wb"))
        P={a:o for a,o in ex.map(mem,[(c,w,f) for c,f in FR if c in C for w in("forward","backward")],chunksize=4)};X=dict(ex.map(fz,[(f,LN[f],P[c,"forward",f],P[c,"backward",f]) for c,f in FR if c in C],chunksize=4))
    for c in C:pickle.dump({f:X[f] for k,f in FR if k==c},open(B+f"final_{c}.pkl","wb"))
    N=("this frame alone","from the past","from the future","vote, any","vote, half","vote, both");R={n:[] for n in N}
    for f in [f for f in CL if CL[f] in C]:
        c=CL[f];r=[judge(T[f],l) for l in(LN[f],[x for *_,x in P[c,"forward",f]],[x for *_,x in P[c,"backward",f]],shown(X[f],.0),shown(X[f],.35),shown(X[f],.7))];[R[n].append(a) for n,a in zip(N,r)];print(f,*["%s %.2f/%.2f=%.2f w%.2f (%d) |"%(n,a[0],a[1],f1(a),a[2],a[4]) for n,a in zip(N,r)],"versions kept",sum(map(len,X[f])),flush=True)
    for n in N:m=np.mean(R[n],0);print("%-18s covered %.2f right %.2f both %.2f whole %.2f"%(n,m[0],m[1],f1(m),m[2]))
    print("VOTEDONE")
