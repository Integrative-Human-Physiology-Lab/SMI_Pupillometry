"""scores of PREREG_passages.json from follow_<passage>.pkl. CPU only (GPU hidden). usage: gc_pscore.py [passages] -> pass_scores.json"""
import os; os.environ["CUDA_VISIBLE_DEVICES"]=""
import gc_common,mc2_gpu; mc2_gpu._held=mc2_gpu._held or True
from gc_pfollow import *
import json
RS=pickle.load(open(OUT+"pass_skin.pkl","rb")); CL=lambda c:"dark" if c>=16 else "middle" if c>=8 else "faint"
def mean2(P,Q):
    """line half way between two versions of one lash (across the line)"""
    P=resample(P); Q=resample(Q); j=np.linalg.norm(P[:,None]-Q[None],axis=2).argmin(1); t=tang(P); n=np.stack([-t[:,1],t[:,0]],1); d=((Q[j]-P)*n).sum(1); k=(j>0)&(j<len(Q)-1); 
    if k.sum()<5: return P
    d=np.interp(np.arange(len(P)),np.flatnonzero(k),d[k]); return P+n*(d/2)[:,None]
def score(Tr,Pr):
    """per truth line: mean distance to the one best predicted line (uncapped), share within 3 px and 25 deg, index"""
    o=[]; tp=[tang(q) for q in Pr]
    for P in Tr:
        D=[seg_dist(P,q)[0] for q in Pr]; m=[d.mean() for d in D]; j=int(np.argmin(m)); n=np.linalg.norm(P[:,None]-Pr[j][None],axis=2).argmin(1); c=np.abs((tang(P)*tp[j][n]).sum(1))>=np.cos(np.radians(25)); o.append((m[j],float(((D[j]<=3)&c).mean()),float(((D[j]<=1)&c).mean()),j))
    return o
def agg(r):
    """length-weighted"""
    if not r: return None
    w=np.array([x["n"] for x in r],float); e=np.array([x["e"] for x in r]); k=np.array([x["c3"] for x in r])>=.6; return dict(lines=len(r),px=int(w.sum()),mean=round(float((e*w).sum()/w.sum()),2),median_line=round(float(np.median(e)),2),p90_line=round(float(np.percentile(e,90)),2),cov3=round(float((w*[x["c3"] for x in r]).sum()/w.sum()),2),cov1=round(float((w*[x["c1"] for x in r]).sum()/w.sum()),2),chance_mean=round(float((w*[x["ch"] for x in r]).sum()/w.sum()),2),chance_cov3=round(float((w*[x["chc"] for x in r]).sum()/w.sum()),2))
if __name__=="__main__":
    ns=sys.argv[1:] or list(PG); ALL=[]; SV=[]; OUTS={}
    for n in ns:
        X=pickle.load(open(OUT+f"follow_{n}.pkl","rb")); R=RS[n]; a,b,m=R["a"],R["b"],R["mid"]; M=X["main"]; sv=M["survive"]; N=len(sv); o=dict(start=X["ref"],lines=N,survive=int(sv.sum()),by_class={c:[int(sum(sv[i] for i in range(N) if CL(X["con"][i])==c)),int(sum(CL(X["con"][i])==c for i in range(N)))] for c in ("dark","middle","faint")}); o["decoy_survive"]={d:int(v["survive"].sum()) for d,v in X["decoy"].items()}
        E={f:X["ends"][f]["P"] for f in (a,b)}; L_=lambda F_,f:np.mean([lands(F_["T"][f][0][i],E[f])>=0 for i in range(N)]) if f!=X["ref"] else np.nan; o["land_real"]={f:round(float(L_(M,f)),2) for f in (a,b)}; o["land_moved"]={f:round(float(np.mean([L_(v,f) for v in X["decoy"].values()])),2) for f in (a,b)}; o["land_survivors"]={f:round(float(np.mean([lands(M["T"][f][0][i],E[f])>=0 for i in np.flatnonzero(sv)])),2) if sv.any() and f!=X["ref"] else None for f in (a,b)}
        fa=[-1 if X["ends"][a]["lost"][i] else lands(X["ends"][a]["T"][b][0][i],E[b]) for i in range(len(E[a]))]; fb=[-1 if X["ends"][b]["lost"][i] else lands(X["ends"][b]["T"][a][0][i],E[a]) for i in range(len(E[b]))]; mu=[(i,j) for i,j in enumerate(fa) if j>=0 and fb[j]==i]; o["mutual"]=[len(mu),min(len(E[a]),len(E[b]))]; o["one_way"]=[int(sum(j>=0 for j in fa)),len(fa),int(sum(j>=0 for j in fb)),len(fb)]
        H=X["nomid"]; Pr=[]; ix=[]
        for i in range(N):
            v=[ap(np.asarray(R["S"][f,m]),H["T"][f][0][i]) for f in (m-1,m+1) if H["T"][f][2][i]]
            if v: Pr.append(mean2(*v) if len(v)==2 else resample(v[0])); ix.append(i)
        Tr,_,cn=load(m); s=score(Tr,Pr); sh=[score(Tr,[p+[d,0] for p in Pr]) for d in (-110,-70,-30,30,70,110)]; r=[dict(p=n,n=len(P),e=x[0],c3=x[1],c1=x[2],con=float(c),ch=float(np.mean([q[k][0] for q in sh])),chc=float(np.mean([q[k][1] for q in sh]))) for k,(P,x,c) in enumerate(zip(Tr,s,cn))]; ALL+=r; o["held"]=dict(frame=m,step=[round(float(np.linalg.norm(np.median(ap(np.asarray(R["S"][f,m]),R["pts"][f])-R["pts"][f],0))),1) for f in (m-1,m+1)],predicted=len(Pr),**agg(r)); hs=H["survive"]
        q=[(i,p) for i,p in zip(ix,Pr) if hs[i]]; z=score([p for _,p in q],Tr) if q else []; t=[dict(p=n,n=len(p),e=x[0],c3=x[1],c1=x[2],con=float(X["con"][i]),ch=0,chc=0) for (i,p),x in zip(q,z)]; SV+=t; o["held_survivors_only"]=agg(t); OUTS[n]=o; print(n,json.dumps(o),flush=True)
    F_=dict(headline=agg(ALL),by_class={c:agg([x for x in ALL if CL(x["con"])==c]) for c in ("dark","middle","faint")},survivors_only=agg(SV),survivors_by_class={c:agg([x for x in SV if CL(x["con"])==c]) for c in ("dark","middle","faint")},passages=OUTS)
    for k in ("headline","by_class","survivors_only","survivors_by_class"): print(k,json.dumps(F_[k]))
    json.dump(F_,open(OUT+"pass_scores.json","w"),indent=1,default=str)
