"""Export ambiguous linking sites of the REAL T trace for a blind review: crossings_T.json (no scores, candidates shuffled) + crossings_T_key.json (scores, current choice). Never training data.
Curves = those that enter the 3D model. Effect (order of the sites) uses the T trace alone: px of error the metric would book, summed over the curve length, if one linking were
the model and another the truth (largest over candidate pairs, all other sites at the current choice). Neither H1 / H2 nor any review label is read."""
from gc_kbest import *
from gc_gain import dress
import mc2_grab as MG
REACH,CAP,NMAX=40,8,40
f=pickle.load(open(OUT+"trace_T.pkl","rb")); I=f["I"]; mask=f["mask"]; lam=np.max([ST.ridge(I,s)["lam"] for s in (1.5,2.2,3.)],0); cs=[c["P"] for c in traces("T")[1] if not c["hug"] and c["med"]>=2 and c["alpha"]>=.15 and c["len"]>=14]
ps=pieces(cs); ed,X=edges(ps,cs,lam,mask); own={}
for i,c in enumerate(cs):
    for k,p in enumerate(c): own.setdefault(tuple(p),(i,k))
o=[own[tuple(p[0])] for p in ps]; cur=set()
for i in range(len(ps)-1):
    if o[i][0]==o[i+1][0]: cur.add((2*i+1,2*(i+1)))                                            # consecutive pieces of one traced curve = joined by the present linker
ruled_out=cur-set(ed); ed.update({p:0. for p in ruled_out}); S=sites(ed)
def local(P,ends):
    """the site's pieces, at most REACH px from their site ends, joined by the pairs P -> polylines"""
    pc=sorted({e//2 for e in ends}); q=[]
    for i in pc:
        a,b=2*i in ends,2*i+1 in ends; p=ps[i]; q.append(p if a and b else (p[:REACH] if a else p[-REACH:]))
    r={i:k for k,i in enumerate(pc)}; return build(q,{(2*r[a//2]+a%2,2*r[b//2]+b%2) for a,b in P})
def differ(A,B):
    """largest distance of a point to the ONE curve of the other linking that fits its curve best, both ways (the metric's view)"""
    return max(max(min((seg_dist(a,b)[0] for b in V),key=lambda d:d.mean()).max() for a in U) for U,V in ((A,B),(B,A)))
def cost(A,B): return sum(min((seg_dist(a,b)[0] for b in B),key=lambda d:d.mean()).sum() for a in A)
rs=np.random.default_rng(20261225); out=[]; drop=dict(one=0,same=0)
for d,L in S:
    ends={e for p in d for e in p}; now=frozenset(p for p in cur if p in d); allL={P:s for s,P in L}; order=[now]+([frozenset()] if now else [])+[P for s,P in L if P!=now and P]; C=[]
    for P in order:
        if len(C)==CAP: break
        G=local(P,ends)
        if all(differ(G,g)>=3 for _,g in C): C.append((P,G))
    if len(L)<2: drop["one"]+=1; continue
    if len(C)<2: drop["same"]+=1; continue
    pc=sorted({e//2 for e in ends}); r={i:k for k,i in enumerate(pc)}; full=[build([ps[i] for i in pc],{(2*r[a//2]+a%2,2*r[b//2]+b%2) for a,b in P}) for P,_ in C]; eff=max(cost(a,b) for a in full for b in full if a is not b); m=np.mean([X[e] for e in ends],0); k=rs.permutation(len(C)); C=[C[i] for i in k]; pub=[dict(cand="ABCDEFGH"[n],joins=len(P),polylines=[np.round(g[::2] if len(g)%2 else np.r_[g[::2],g[-1:]],1).tolist() for g in G]) for n,(P,G) in enumerate(C)]
    sc=[allL.get(P,0.) for P,_ in C]; rk=np.argsort(np.argsort([-x for x in sc])); out.append(dict(eff=eff,x=m[0],pub=dict(centre_px=m.round(1).tolist(),n_candidates_total=len(L),gap_px=round(float(max(np.linalg.norm(X[a]-X[b]) for a,b in d)),1),candidates=pub),key=dict(effect_px_sum=round(eff,1),n_ends=len(ends),scores={"ABCDEFGH"[n]:round(float(s),3) for n,s in enumerate(sc)},rank_by_score={"ABCDEFGH"[n]:int(v)+1 for n,v in enumerate(rk)},current_choice="ABCDEFGH"[[P for P,_ in C].index(now)],dont_join=next(("ABCDEFGH"[n] for n,(P,_) in enumerate(C) if not P),None),current_uses_a_join_the_rules_now_reject=bool(now&ruled_out))))
# spread: 8 equal strips across the lid take turns, largest effect first inside each; final order = effect
b=np.clip(((np.array([s["x"] for s in out])-min(s["x"] for s in out))/(np.ptp([s["x"] for s in out])+1e-6)*8).astype(int),0,7); q=[sorted([i for i in range(len(out)) if b[i]==k],key=lambda i:-out[i]["eff"]) for k in range(8)]; sel=[]
while len(sel)<min(NMAX,len(out)):
    for l in q:
        if l and len(sel)<NMAX: sel.append(l.pop(0))
sel.sort(key=lambda i:-out[i]["eff"]); note=f"px = picture px of the f531 stack (goal95/centreline/stack_T.npz 'mean'); full raw frame x = picture x + {MG.OFF}, y unchanged. Give every polyline its own colour: at a crossing two linkings can cover the same pixels and differ only in which arm continues which. candidates are in random order. n_candidates_total > number listed: only {CAP} are listed"
json.dump(dict(note=note,sites=[dict(id=f"X{n+1:02d}",**out[i]["pub"]) for n,i in enumerate(sel)]),open(OUT+"crossings_T.json","w")); json.dump({f"X{n+1:02d}":out[i]["key"] for n,i in enumerate(sel)},open(OUT+"crossings_T_key.json","w"),indent=1)
K=[out[i]["key"] for i in sel]; print("curves",len(cs),"pieces",len(ps),"sites",len(S),"dropped",drop,"usable",len(out),"exported",len(sel),"per strip",np.bincount(b[sel],minlength=8),"| of all sites per strip",np.bincount(b,minlength=8)); print("candidates listed",np.bincount([len(out[i]["pub"]["candidates"]) for i in sel]),"cut to 8:",sum(out[i]["pub"]["n_candidates_total"]>CAP for i in sel),"| current = top score",sum(k["rank_by_score"][k["current_choice"]]==1 for k in K),"| current = don't join",sum(k["current_choice"]==k["dont_join"] for k in K),"| don't join missing",sum(k["dont_join"] is None for k in K),"| current join now rejected",sum(k["current_uses_a_join_the_rules_now_reject"] for k in K))
col=[(80,220,255),(90,255,90),(255,140,90),(255,90,255),(90,90,255),(255,255,90)]; s=4; R=45; rows=[]; J=json.load(open(OUT+"crossings_T.json"))["sites"]
for t in J[:10]:
    c=np.array(t["centre_px"]); x0,y0=(c-R).round(); M=np.float32([[s,0,-x0*s],[0,s,-y0*s]]); a=cv2.cvtColor(cv2.warpAffine(u8(I*1.2),M,(2*R*s,2*R*s),flags=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR); row=[a]
    for q in t["candidates"][:5]:
        v=a.copy(); [cv2.polylines(v,[np.round((np.array(p)-[x0,y0])*s).astype(np.int32)],False,col[k%6],2,cv2.LINE_AA) for k,p in enumerate(q["polylines"])]; cv2.putText(v,t["id"]+q["cand"],(5,20),0,.6,(255,255,255),2); row.append(v)
    rows.append(np.hstack(row+[np.zeros_like(a)]*(6-len(row))))
cv2.imwrite(REV+"crossings_check.png",cv2.resize(np.vstack(rows),None,fx=.75,fy=.75,interpolation=cv2.INTER_AREA))
