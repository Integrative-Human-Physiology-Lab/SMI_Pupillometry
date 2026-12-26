# keeps lines.json "tracks" up to date: whenever a drawn lash changes, track it again and compute its cleaned version. argv1 = folder (default the live page)
import sys;DD=sys.argv[1] if len(sys.argv)>1 else ".";ONCE="once" in sys.argv;sys.argv=sys.argv[:1]
import time,traceback
from lashtrack import *;from clean import clean
CL=[(49993,50049),(42609,42650),(42943,43008),(63449,63530),(42700,42738)]
def one(q):
    K={int(k):np.array(v,float)-[900,0] for k,v in q["keys"].items() if len(v)>3};a,b=next(c for c in CL if c[0]<=min(K)<=c[1]);K={k:v for k,v in K.items() if a<=k<=b};best={}
    for k,p in K.items():
        for d in(-1,1):
            f,z=k,rs(p,24)
            while a<=f+d<=b and f+d not in K:
                n,r=step(z,f,f+d);e=float(np.hypot(*(step(n,f+d,f)[0]-z).T).mean());f+=d;z=n
                if r<.8 or e>2:break
                if f not in best or abs(f-k)<best[f][0]:best[f]=(abs(f-k),z)
    C={}
    for k,p in K.items():
        w=clean(p,k,R=9)[0];Z=[]
        for src in (j for j in K if j!=k and abs(j-k)<=3):      # the same lash drawn close by, carried here
            z=rs(clean(K[src],src,R=9)[0],24);g=src;ok=True;d=1 if k>g else -1
            while g!=k:z,r=step(z,g,g+d);g+=d;z=rs(clean(z,g,R=5)[0],24);ok&=r>.8
            if ok:Z.append((abs(src-k),z))
        if len(Z)>1:      # replace a stroke only when two other drawings agree with each other and not with it
            Z.sort(key=lambda t:t[0]);z1,z2=Z[0][1],Z[1][1]
            if gap(z1,z2)<6 and min(gap(z1,w),gap(z2,w))>6:w=clean(z2,k,R=6)[0]
        C[str(k)]=(w+[900,0]).round(2).tolist()
    return {"keys":q["keys"],"f":{str(f):((best[f][1]+[900,0]).round(1).tolist() if f in best else None) for f in range(a,b+1) if f not in K},"clean":C}
while True:
    try:
        M=json.load(open(DD+"/marks.json",encoding="utf8"));T0=json.load(open(DD+"/lines.json")).get("tracks",{});W_={i:q for i,q in M.items() if q["kind"]=="lash" and q["keys"]}
        todo=[i for i in W_ if i not in T0 or T0[i]["keys"]!=W_[i]["keys"] or "clean" not in T0[i]]
        for i in todo:
            t=time.time();o=one(W_[i]);L=json.load(open(DD+"/lines.json"));T0=L.setdefault("tracks",{});T0[i]=o
            for j in [j for j in T0 if j not in W_]:del T0[j]
            json.dump(L,open(DD+"/lines.tmp","w"));os.replace(DD+"/lines.tmp",DD+"/lines.json");print(W_[i]["name"],"tracked in %.0f s"%(time.time()-t),flush=True)
    except Exception:traceback.print_exc();sys.stdout.flush()
    if ONCE:break
    time.sleep(2)
