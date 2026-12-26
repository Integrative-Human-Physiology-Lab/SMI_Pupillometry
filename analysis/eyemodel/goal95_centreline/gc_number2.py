"""fresh bridges (amendment_2) beside the first three routes: per low line and per hypothesis object, where does it land? -> number2.json, REVIEW/carry_fresh.png"""
from gc_number import *
import gc_number as GN
EVS=pickle.load(open(OUT+"events.pkl","rb"))
for e,hs in EVS.items():
    for h in hs: h["F"]=h["F"].astype(np.float32); h["G"]=h["G"].astype(np.float32); h["B"]=np.asarray(h["B"])
    Z[f"E{e}"]=hs; print("E",e,[(h["a"],h["b"],round(h["score"],2),round(h["rival"],2),round(h["tb"],1)) for h in hs])
FR=[f"E{e}" for e in EVS]; ALLR=["R1","R2","R3"]+FR
r_=mk(42966,"R"); HI["R"]=resample(r_+([235,0] if r_[:,0].max()<1500 else [0,0]))
L12=LOW["L12"]; cut=int(np.argmin(np.abs(np.gradient(L12[:,0])-0))) if 0 else int(len(L12)*.45); OBJ={"lash 8 upper (L12 a)":L12[:cut],"l68":LOW["l68"],"l45":LOW["l45"],"lash 8 lower (L12 b)":L12[cut:],"lash 10 (L15)":LOW["L15?"],"rim end L24":LOW["L24?"],"rim end l27":LOW["l27"],"rim l69":LOW["l69"],"L6":LOW["L6"]}
def hit(P,r,s=0):
    q,ok=land(P+s,r)
    if ok.mean()<.5 or ok.sum()<8: return "lost",[]
    c=sorted((a,k) for k,x in HI.items() for a,o in [beside(q[ok],x)] if o>=.5); return (c[0][1] if c and c[0][0]<=3 and (len(c)<2 or c[0][0]<.5*c[1][0]) else None),[(k,round(a,1)) for a,k in c[:2]]
S=[np.array([np.cos(a),np.sin(a)])*r for r in (8,14,20) for a in np.arange(8)*np.pi/4]; TT={}
for n,P in OBJ.items():
    h={r:hit(P,r) for r in ALLR}; tgt="h74" if ("8" in n and "24" not in n and "6" not in n[:2]) or n in ("l68","l45") else "R"; dec=np.mean([[hit(P,r,s)[0]==tgt for s in S] for r in ALLR]); print(n,f"({len(P)} px, target {tgt}; moved lines meet the target {dec:.2f})"); [print("     ",r,v) for r,v in h.items()]; TT[n]=dict(target=tgt,decoy=float(dec),land={r:[v[0],v[1]] for r,v in h.items()})
def cons(P,rs,s=0,need=2,frac=1.):
    v=[hit(P,r,s)[0] for r in rs]; u=[x for x in v if x!="lost"]; g=[x for x in u if x]; b=max(set(g),key=g.count) if g else None; return b if b and len(u)>=need and g.count(b)>=frac*len(u) else None
print("all lines: consensus over the 5 bridges, >= 3 usable and >= 70 % agree"); G={}; keys=list(LOW)
for k in keys:
    b=cons(LOW[k],ALLR,0,3,.7)
    if b: G[k]=b; print("  ",k,len(LOW[k]),"px ->",b,{r:hit(LOW[k],r) for r in ALLR})
own=[k for k in keys if k[0]=="l"]; d=np.array([[cons(LOW[k],ALLR,s,3,.7) is not None for s in S] for k in own]); print(f"own lines: real {np.mean([k in G for k in own]):.3f} | moved 8/14/20 {d[:,:8].mean():.3f} {d[:,8:16].mean():.3f} {d[:,16:].mean():.3f}"); json.dump(dict(objects=TT,consensus=G,moved=[float(d[:,i:i+8].mean()) for i in (0,8,16)],real=float(np.mean([k in G for k in own]))),open(OUT+"number2.json","w"),indent=1,default=str)
im=raw(2,42966); F=[pan(im,1290,300,394,270,3,ttl="42966")]+[pan(im,1290,300,394,270,3,[(k.strip("L?"),land(LOW[k],r)[0]) for k in LOW if k[0]=="L"],r) for r in FR]+[pan(im,1290,300,394,270,3,[(i,land(LOW["L12"],r)[0]) for i,r in enumerate(ALLR)],"lash 8, five bridges (colours)")]
cv2.imwrite(OUT+"REVIEW/carry_fresh.png",np.vstack([np.hstack(F[:2]),np.hstack(F[2:4])]))
