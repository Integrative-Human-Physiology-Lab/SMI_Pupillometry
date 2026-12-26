"""lashes between passages at equal lid position (PREREG_passages.json between_passages) -> pass_cross.pkl. CPU only (GPU hidden)"""
from gc_pscore import *
from gc_high import match
from multiprocessing import Pool
cv2.setNumThreads(2); PHI=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/lid_phi.npy")
def tie(a):
    p,q,f,g=a; pol=RS[p]["pol"][f]
    try:
        b,v=match(H_(f),H_(g),pol,(-70,70,-70,70),8); A=b[1]; fl=flow(H_(f),H_(g),A); pb=ap(A,pol); s=np.round(b[2]).astype(int); b2,_=match(H_(g),H_(f),pb,(-s[0]-15,-s[0]+15,-s[1]-15,-s[1]+15),3); B=b2[1]; G=flow(H_(g),H_(f),B)
        x,y=np.meshgrid(np.arange(pol[:,0].min(),pol[:,0].max(),12),np.arange(pol[:,1].min(),pol[:,1].max(),12)); z=np.stack([x.ravel(),y.ravel()],1); z=z[[cv2.pointPolygonTest(pol.astype(np.float32),tuple(map(float,t)),False)>=0 for t in z]]; fw=ap(A,z+smp(fl,z)); tb=np.median(np.linalg.norm(ap(B,fw+smp(G,fw))-z,axis=1)); return a,dict(score=b[0],rival=v[0] if v else 0.,tb=float(tb),A=A,fl=fl,B=B,G=G)
    except Exception as e: return a,None
if __name__=="__main__":
    ns=list(PG); FO={n:pickle.load(open(OUT+f"follow_{n}.pkl","rb")) for n in ns}; J=[]
    for i,p in enumerate(ns):
        for q in ns[i+1:]:
            c=sorted((abs(float(PHI[f]-PHI[g])),f,g) for f in FO[p]["main"]["frames"] for g in FO[q]["main"]["frames"]); J+=[(p,q,f,g) for d,f,g in c[:6] if d<=1]
    print("frame pairs",len(J),flush=True)
    with Pool(3) as P: R=dict(P.imap_unordered(tie,J))
    LK=[]; REP={}
    for i,p in enumerate(ns):
        for q in ns[i+1:]:
            c=sorted(((v["score"],k) for k,v in R.items() if v and k[:2]==(p,q)),reverse=True)
            if not c: REP[p,q]="no frame pair"; continue
            k=c[0][1]; h=R[k]; u=h["score"]>=.55 and h["score"]-h["rival"]>=.2 and h["tb"]<=2; f,g=k[2:]; mp,mq=FO[p]["main"],FO[q]["main"]; ip=[j for j in np.flatnonzero(mp["survive"]) if mp["T"][f][2][j]]; iq=[j for j in np.flatnonzero(mq["survive"]) if mq["T"][g][2][j]]; LP=[mp["T"][f][0][j] for j in ip]; LQ=[mq["T"][g][0][j] for j in iq]; go=lambda P:ap(h["A"],P+smp(h["fl"],P)); bk=lambda P:ap(h["B"],P+smp(h["G"],P))
            def link(s): 
                fw=[lands(go(P+s),LQ) for P in LP]; bw=[lands(bk(Q),[P+s for P in LP]) for Q in LQ]; return [(a,b) for a,b in enumerate(fw) if b>=0 and bw[b]==a]
            r=link(np.zeros(2)); d=[len(link(np.array([dx,0.]))) for dx in (-20,-14,-8,8,14,20)]; ok=u and len(r)>=3*max(np.mean(d),1e-9) and len(r)>0; REP[p,q]=dict(frames=[f,g],score=round(h["score"],2),rival=round(h["rival"],2),back=round(h["tb"],1),tie_ok=bool(u),links=len(r),possible=min(len(ip),len(iq)),moved=[int(x) for x in d],used=bool(ok)); print(p,q,REP[p,q],flush=True)
            if ok: LK+=[((p,int(ip[a])),(q,int(iq[b]))) for a,b in r]
    par={}; 
    def root(x):
        while par.setdefault(x,x)!=x: x=par[x]
        return x
    for a,b in LK: par[root(a)]=root(b)
    G={}; [G.setdefault(root(x),[]).append(x) for x in list(par)]; good=[sorted(v) for v in G.values() if len(v)>1 and len({x[0] for x in v})==len(v)]; bad=[v for v in G.values() if len({x[0] for x in v})<len(v)]
    print("lashes seen in >= 2 passages",len(good),"sizes",sorted(map(len,good),reverse=True),"| groups broken up",len(bad)); pickle.dump(dict(rep=REP,groups=good,broken=bad,links=LK),open(OUT+"pass_cross.pkl","wb"))
