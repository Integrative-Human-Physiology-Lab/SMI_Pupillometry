"""tests of PREREG_joint_passage.json. usage: gc_jptest.py <all> <start2> <halfA> <halfB> [Q = restarted single trace exists] -> joint_scores.json"""
from gc_jp import *
import json
J=lambda t:pickle.load(open(OUT+f"joint_{t}.pkl","rb")); EDGE=580; inn=lambda P:[p for p in P if np.median(p[:,0])<EDGE]; DX=(-20,-14,-8,8,14,20)
def singl(f,t=None):
    d=pickle.load(open(OUT+(f"trace_K{t}_P{f}.pkl" if t else f"trace_KP{f}_P{f}.pkl"),"rb")); return np.asarray(d["C"])+[0,Y0],d["par"],np.array([np.median(c) for c in d["con"]])
def pix(C,par,free=False,_c={}):
    """share of the clump's squared deviation from a smooth background that the lashes explain in the raw held-out frame"""
    p=R["pol"][MID]; lo=(np.floor(p.min(0)).astype(int)-14).clip(0); hi=np.minimum(np.ceil(p.max(0)).astype(int)+14,[620,600]); a=F[MID][lo[1]:hi[1],lo[0]:hi[0]]; q=np.zeros(F[MID].shape,np.uint8); cv2.fillPoly(q,[np.round(p).astype(np.int32)],1); m=(mask(F[MID])&(q>0)&(np.arange(620)[None]<EDGE))[lo[1]:hi[1],lo[0]:hi[0]]; It=torch.as_tensor(a.astype(np.float32),device="cuda"); Mt=torch.as_tensor(m.astype(np.float32),device="cuda")
    sse=lambda f:float((((f["model"]-a)*m)**2).sum())
    if "0" not in _c: z=BZ.new_par(1); z["la"][:]=-30; _c["0"]=sse(BJ.fitb(It,Mt,[np.array([[2,2],[6,2],[10,2],[14,2.]])],z,None,its=250,KB=14,bgw=2.,move=False,freeze=True))
    return 1-sse(BJ.fitb(It,Mt,[c-lo for c in C],par,None,its=250,KB=14,bgw=2.,move=False,freeze=not free))/_c["0"]
def cmpr(A,B):
    """share of lashes (both directions) with whole-lash mean distance <= 1, <= 3 px to one line of the other set; dense / open part"""
    o=[]; A,B=inn(A),inn(B)
    for P,Q in ((A,B),(B,A)):
        for i,p in enumerate(P):
            e=min(seg_dist(p,q)[0].mean() for q in Q); d=min(((seg_dist(p,q)[0]>8).mean() for k,q in enumerate(P) if k!=i),default=1.); o.append((e,d<.5,len(p)))
    o=np.array(o,float); f=lambda k:[round(float((o[k,0]<=t).mean()),2) for t in (1,3)]+[round(float(np.median(o[k,0])),2),int(k.sum())] if k.any() else None; return dict(all=f(np.ones(len(o),bool)),dense=f(o[:,1]>0),open=f(o[:,1]==0))
def lines_j(r,g):
    fr=r["frames"]; f=g if g in fr else min(fr,key=lambda x:abs(x-g)); k=fr.index(f); return [q if f==g else go(q,f,g) for c,cn in zip(r["C"][:,k],r["con"]) for q in [resample(bz(c,200))] if len(q)>=20 and np.median(cn)>=4]
def lines_s(f,g,t=None): C,_,cn=singl(f,t); return [q if f==g else go(q,f,g) for c,n in zip(C,cn) for q in [resample(bz(c,200))] if len(q)>=20 and n>=4]
if __name__=="__main__":
    ja,js,h1,h2=[J(t) for t in sys.argv[1:5]]; S={}; sk=lambda C,f:np.asarray(C)@np.asarray(R["S"][f,MID])[:,:2].T+np.asarray(R["S"][f,MID])[:,2]; k=lambda r,f:(r["C"][:,r["frames"].index(f)],{q:v[:,r["frames"].index(f)] for q,v in r["par"].items()}); f1,f2=MID-1,MID+1
    A={}
    for nm,r in (("joint",ja),("joint2",js)):
        c1,p1=k(r,f1); c2,p2=k(r,f2); A[f"{nm} {f1}"]=(sk(c1,f1),p1); A[f"{nm} {f2}"]=(sk(c2,f2),p2); A[f"{nm} mean"]=((sk(c1,f1)+sk(c2,f2))/2,{q:(p1[q]+p2[q])/2 for q in p1})
    for f in (f1,f2): C,p,_=singl(f); A[f"single {f}"]=(sk(C,f),p)
    S["pixels"]={}
    for n,(C,p) in A.items():
        v=pix(C,p); d=[pix(C+[dx,0],p) for dx in DX]; S["pixels"][n]=dict(lashes=len(C),explained=round(v,3),moved=[round(x,3) for x in d],darkness_free=round(pix(C,p,True),3),moved_free=round(float(np.mean([pix(C+[dx,0],p,True) for dx in (-14,14)])),3)); print(n,S["pixels"][n],flush=True)
    T={}; a5,a4=REFF,REFF-1
    T["(a) joint, two starts"]=[(lines_j(ja,g),lines_j(js,g)) for g in (a5,a4)]; T["(b) joint, disjoint halves"]=[(lines_j(h1,g),lines_j(h2,g)) for g in (a5,a4)]; T["single 56294 against 56295"]=[(lines_s(a4,g),lines_s(a5,g)) for g in (a5,a4)]
    if os.path.exists(OUT+f"trace_KQ{a5}_P{a5}.pkl"): T["single 56295, two starts"]=[(lines_s(a5,a5),lines_s(a5,a5,f"Q{a5}"))]
    for n,L in T.items():
        r=[cmpr(*x) for x in L]; c=[cmpr([p+[dx,0] for p in L[0][0]],L[0][1])["all"][:2] for dx in (-20,-14,14,20)]; S[n]=dict(by_frame=r,lines=[len(L[0][0]),len(L[0][1])],chance_1_3=[round(float(x),2) for x in np.mean(c,0)]); print(n,"lines",S[n]["lines"],"| share <=1, <=3, median px, n:",[x["all"] for x in r],"dense",[x["dense"] for x in r],"open",[x["open"] for x in r],"chance",S[n]["chance_1_3"],flush=True)
    q5,q2=np.array([1511,476.])-[1100,60],np.array([1491,516.])-[1100,60]; S["lash8"]={}
    for t,r in zip(sys.argv[1:5],(ja,js,h1,h2)):
        at=lambda g:[resample(bz(c,200)) if g in r["frames"] else go(resample(bz(c,200)),min(r["frames"],key=lambda x:abs(x-g)),g) for c in r["C"][:,r["frames"].index(g if g in r["frames"] else min(r["frames"],key=lambda x:abs(x-g)))]]; P5,P2=at(56295),at(56292); d=sorted((round(max(np.linalg.norm(a-q5,axis=1).min(),np.linalg.norm(b-q2,axis=1).min()),1),i,len(a),round(float(np.median(r["con"][i])),1)) for i,(a,b) in enumerate(zip(P5,P2)))[:3]; S["lash8"][t]=d; print("lash 8 points, larger of the two distances [px, lash, length, contrast]",t,d)
    json.dump(S,open(OUT+f"joint_scores_{sys.argv[1]}.json","w"),indent=1,default=str)
