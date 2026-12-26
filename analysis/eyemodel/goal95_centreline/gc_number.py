"""numbers across the lid range by PREREG_slow.json -> number.json, pictures. Points whose loop (there and back along the route) is > 3 px are left out; a route needs >= 50 % of a line's points."""
from gc_routes import *
from gc_highfig import pan
Z=pickle.load(open(OUT+"routes.pkl","rb")); HL=pickle.load(open(OUT+"high_lines.pkl","rb")); J=json.load(open(OUT+"clump_lines.json")); USE=["R1","R2","R3"]
for r in USE:
    for h in Z[r]: h["F"]=h["F"].astype(np.float32); h["B"]=np.asarray(h["B"]); h["G"]=h["G"].astype(np.float32)
h0=hop(42955,42957,BAND,(-15,15,-20,15)); print("42955->42957",round(h0["score"],2),round(h0["tb"],2))
LOW={f"l{n}":P for n,P in HL["low"].items() if np.mean([cv2.pointPolygonTest(BAND.astype(np.float32),tuple(map(float,p)),True)>-12 for p in P])>.7}; LOW={k:ap(h0["A"],P+smp(h0["F"].astype(np.float32),P)) for k,P in LOW.items()}
M54=HL["MM"]["l",42954]; to55=np.linalg.inv(np.vstack([M54,[0,0,1]]))[:2]
for l in J["lines"]:
    v=l["views"]["clip3"]
    if v.get("xy") and len(v["xy"])>2: P=ap(to55,resample(np.array(v["xy"]))); LOW[f"L{l['line']}{'' if v['id'] is not None else '?'}"]=ap(h0["A"],P+smp(h0["F"].astype(np.float32),P))
HI={f"h{k}":x["P"] for k,x in HL["K"].items() if k not in (4,8,23,49,69,90,91)}; MK=pickle.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/marks.pkl","rb"))
def mk(f,n):
    d=MK.get(f) or MK.get(str(f)) or {}; v=d.get(n); 
    if v is None: return None
    a=np.asarray(v[0] if isinstance(v,(tuple,list)) and np.ndim(v[0])==2 else v,float); return a
def beside(P,Q): dd,_=seg_dist(P,Q); e=np.minimum(np.linalg.norm(P-Q[0],axis=1),np.linalg.norm(P-Q[-1],axis=1)); k=(dd<e-1e-6)|(dd<2); return (float(np.median(dd[k])),float(k.mean())) if k.sum()>=8 else (99.,0.)
def land(P,r):
    q=carry(P,Z[r]); lb=np.linalg.norm(carry(q,Z[r],True)-P,axis=1); return q,lb<=3
def rule(P,s=0,full=False):
    w=[]; D=[]
    for r in USE:
        q,ok=land(P+s,r); 
        if ok.mean()<.5 or ok.sum()<8: w.append(None); D.append((r,"lost",round(float(ok.mean()),2))); continue
        c=sorted((a,k) for k,x in HI.items() for a,o in [beside(q[ok],x)] if o>=.5); hit=c and c[0][0]<=3 and (len(c)<2 or c[0][0]<.5*c[1][0]); w.append(c[0][1] if hit else None); D.append((r,[(k,round(a,1)) for a,k in c[:3]]))
    good=[k for k in w if k]; b=max(set(good),key=good.count) if good else None; res=b if b and good.count(b)==len(USE) else None; return (res,D) if full else res
def spread(P):
    q=[land(P,r) for r in USE]; ok=np.all([o for _,o in q],0); 
    if ok.sum()<8: return 99.
    X=np.stack([a for a,_ in q])[:,ok]; return float(np.median(np.max([np.linalg.norm(X[i]-X[j],axis=1) for i in range(len(X)) for j in range(i)],0)))
if __name__=="__main__":
    r_=mk(42966,"R"); 
    if r_ is not None:
        if r_[:,0].max()<1500: r_=r_+[235,0]
        HI["R"]=resample(r_); print("hook R at 42966",r_[0].round(),r_[-1].round())
    S=[np.array([np.cos(a),np.sin(a)])*r for r in (8,14,20) for a in np.arange(8)*np.pi/4]; own=[k for k in LOW if k[0]=="l"]; T={}
    for k,P in LOW.items(): b,D=rule(P,0,True); T[k]=dict(high=b,routes=D,spread=round(spread(P),1),n=len(P)); print(k,"->",b,"spread",T[k]["spread"],D)
    dec=np.array([[rule(LOW[k],s) is not None for s in S] for k in own]); real=np.mean([T[k]["high"] is not None for k in own]); print(f"pass rate, own low lines: real {real:.2f} of {len(own)} | moved 8/14/20 px {dec[:,:8].mean():.2f} {dec[:,8:16].mean():.2f} {dec[:,16:].mean():.2f}")
    kn=[k for k in LOW if k[0]=="L" and "?" not in k]; d2=np.array([[rule(LOW[k],s) is not None for s in S] for k in kn]); print(f"numbered clump lines: real {np.mean([T[k]['high'] is not None for k in kn]):.2f} of {len(kn)} | moved {d2[:,:8].mean():.2f} {d2[:,8:16].mean():.2f} {d2[:,16:].mean():.2f}")
    json.dump(dict(T=T,real=real,moved=[float(dec[:,i:i+8].mean()) for i in (0,8,16)]),open(OUT+"number.json","w"),indent=1,default=float)
    im=raw(2,42966); F=[pan(im,1290,300,394,270,3,ttl="42966")]
    for r in USE: F.append(pan(im,1290,300,394,270,3,[(k.strip("L?"),land(LOW[k],r)[0]) for k in LOW if k[0]=="L"],r))
    cv2.imwrite(OUT+"REVIEW/carry_routes.png",np.vstack([np.hstack(F[:2]),np.hstack(F[2:])]))
