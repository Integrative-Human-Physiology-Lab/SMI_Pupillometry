"""clump_lines.json preliminary 2 = preliminary 1 + lash 8 joined from its two pieces (lines 0 and 12; Valentin's identity) + the arc A as a line of its own + view clip3_high (42966) + single-frame steps 42956-42962.
The numbering rule of PREREG_high.json passed 19 % of the lines against 12-16 % by accident, so only A is numbered in the high view; the rest is null, with a candidate where there is one."""
from gc_clump import *
from gc_online import prof
from scipy.ndimage import uniform_filter1d
J=json.load(open(OUT+"clump_lines_preliminary1.json")); Z=pickle.load(open(OUT+"high_lines.pkl","rb")); V=json.load(open(OUT+"lash_track/valentin_ids.json")); BY={l["line"]:l for l in J["lines"]}; ap=lambda A,p:np.asarray(p,float)@A[:,:2].T+A[:,2]
EYE=[4,8,23,49,69,90,91]; JOIN=[("A",[83,93,85]),("h82",[97,82]),("h63",[63,64])]; CAND={74:(12,"lash 8: 2 of 4 routes; it also leaves the junction under arc A as lash 8 does at 42957 (my reading)")}
def one(g,n,f0,frames=None,sysd=.3):                                       # raw px at frame f0, sd, frames used
    r=Z["raw"][g]; a=r["ids"].index(n); o=r["off"][a]; fr=r["frames"]; ix=[fr.index(f) for f in (frames or fr)]; o=o[ix]; k=np.isfinite(o).sum(0); m=np.nanmean(o,0); h=len(ix)//2
    if len(ix)>1: dh=(np.nanmean(o[:h],0)-np.nanmean(o[-h:],0))/2; rn=np.maximum(np.sqrt(uniform_filter1d(np.nan_to_num(dh,nan=2.)**2,7,mode="nearest")),np.nanstd(o,0)/np.sqrt(np.maximum(k/3,1)))
    else: rn=np.nanmax([np.nanstd(r["off"][a],0),np.full(o.shape[1],.3)],0)
    ok=np.isfinite(m)&(k>=max(1,(len(ix)+1)//2)); q=(r["P"][a]+np.nan_to_num(m)[:,None]*r["N"][a])[ok]+np.array(r["o"],float); return ap(Z["MM"][g[0],f0],q),np.sqrt(rn[ok]**2+max(sysd,.3)**2),rn[ok],float(np.median(r["con"][a]))
def join(parts,key=0):                                                     # pieces in order along x, overlap removed
    parts=[(p[::-1],s[::-1],r[::-1],c) if p[0,key]>p[-1,key] else (p,s,r,c) for p,s,r,c in parts]; parts=[(p[k],s[k],r[k],c) for i,(p,s,r,c) in enumerate(parts) for k in [p[:,key]<parts[i+1][0][0,key]-1 if i+1<len(parts) else np.ones(len(p),bool)]]; P,S,R=[np.concatenate(v) for v in zip(*[(p,s,r) for p,s,r,_ in parts])]; q=[0]
    for i in range(1,len(P)):
        if (P[i,key]-P[q[-1],key])>1.5: q.append(i)
    return P[q],S[q],R[q],float(np.median([c for *_,c in parts]))
im6=raw(2,42966); gl=cv2.dilate(DA.sparkle(im6,np.zeros(im6.shape,bool)).astype(np.uint8),np.ones((5,5),np.uint8)); ALL={n:x["P"] for n,x in Z["K"].items()}
def tip(P,con,own):
    t=P[-1]-P[max(-3,-len(P))]; t/=np.linalg.norm(t); E=P[-1]+t*np.arange(3,13)[:,None]
    if E[:,0].max()>1680: return "lost: picture edge"
    if gl[E[:,1].round().astype(int),E[:,0].round().astype(int)].any(): return "lost: glint"
    if min([seg_dist(E,q)[0].min() for n,q in ALL.items() if n not in own]+[99.])<4: return "lost: runs into another line"
    d=float(np.median(prof(im6,E)[:,1])); return "tip" if d<.25*con else f"lost: still dark beyond ({d:.0f} grey)"
def pack(P,S,R,c,f,**k): return dict(frame=f,xy=P.round(2).tolist(),sd=S.round(2).tolist(),sd_random=R.round(2).tolist(),contrast=round(c,1),seen="measured in this view's raw frames (own frame-to-frame motion, no clump map)",**k)
none=lambda w:dict(id=None,xy=None,why=[w])
for l in BY.values(): l["views"]["clip3_high"]=none("not carried to the high lid"); l["human_identified"]=False
# lash 8
l8,l0=BY[12],BY[0]; note=[]
for n in NAME.values():
    a,b=l0["views"][n],l8["views"][n]
    if a["id"] is None or not b.get("xy"): continue
    A,B=np.array(a["xy"]),np.array(b["xy"]); lo=B[:,1]>A[-1,1]
    if n=="clip3": bad=~lo; note.append(f"clip3: {int(bad.sum())} upper points of line 12 left the lash (up to {seg_dist(B[bad],resample(np.array(V['X_is_4'])))[0].max():.0f} px from Valentin's line) and were removed")
    t=A[-1]-A[max(-4,-len(A))]; t/=np.linalg.norm(t); e=B-A[-1]; across=np.abs(e[:,0]*t[1]-e[:,1]*t[0]); jog=(across>2.5)&(np.linalg.norm(e,axis=1)<16)&lo; lo&=~jog
    if jog.any(): note.append(f"{n}: {int(jog.sum())} points beside the joint left out (jog)")
    g=np.linalg.norm(B[lo][0]-A[-1]) if lo.any() else 99
    if g>24: note.append(f"{n}: gap {g:.0f} px, not joined"); continue
    for k in ("xy","ref","sd","sd_random"): b[k]=a[k]+[v for v,o in zip(b[k],lo) if o]
    b["joined_from"]=[0,12]; note.append(f"{n}: joined, gap {g:.0f} px")
l8["human_identified"]="clip1 and clip3 (42955): Valentin, chosen from numbered candidates; not independent agreement of the tracer"; l8["joined"]=note; l8["clump3d_idlock"]=8
for k in ("frame",): pass
J["lines"]=[l for l in J["lines"] if l["line"]!=0]; print(note)
d8=seg_dist(resample(np.array(V["X_is_4"])),Map(2,42955)(np.array(l8["views"]["clip3"]["ref"])))[0]; print("Valentin's rough line 8 to the traced one: median",np.median(d8).round(1),"max",d8.max().round(1))
# A
U3,U4=one("l",47,42954),one("l",60,42954); cut=U4[0][:,0]>U3[0][:,0].max()+1; lowA=join([one("l",43,42954),U3,(U4[0][cut],U4[1][cut],U4[2][cut],U4[3])])   # 47 = upper strand of the arc; 60 follows the lower strand left of it; d_=seg_dist(lowA[0],U4[0])[0]; two=(lowA[0][:,0]>=U3[0][:,0].min()-1)&(lowA[0][:,0]<=U3[0][:,0].max()+6); lowA=(lowA[0],np.where(two,np.maximum(lowA[1],np.maximum(d_,2.)),lowA[1]),lowA[2],lowA[3]); print('A: points with two strands',int(two.sum()),'sd there',lowA[1][two].round(1).tolist()); dA=seg_dist(resample(np.array(V["A_own_lash"])),ap(Z["MM"]["l",42955],ap(np.vstack([np.linalg.inv(np.vstack([Z["MM"]["l",42954],[0,0,1]]))])[:2],lowA[0])))[0]; print("Valentin's rough line A to the traced one: median",np.median(dA).round(1),"max",dA.max().round(1),"| A low points",len(lowA[0]))
hiA=join([one("h",n,42966,sysd=Z["K"][n]["half"]) for n in (83,93,85)]); N=27
LA=dict(line=N,name="A, the big arc",views_with_identity=2,clump3d_idlock=None,contrast=round(hiA[3],1),human_identified="clip3 (42955): Valentin, a lash of its own, not part of lash 8",root_end="point 0 = upper left end = first point traced; not proven to be the root",views={n:none("not traced yet") for n in NAME.values()})
LA["views"]["clip3"]=pack(*lowA,42954,id=N,why=[]); LA["views"]["clip3_high"]=pack(*hiA,42966,id=N,why=[],id_basis="carried over the jump by 4 of 4 routes (within 2 px) and by shape; NOT confirmed by Valentin at 42966",end=tip(hiA[0],hiA[3],[83,93,85])); J["lines"].insert(0,LA)
done={83,93,85}|set(EYE); G=JOIN[1:]+[(f"h{n}",[n]) for n in sorted(Z["K"]) if n not in {83,93,85,97,82,63,64}|set(EYE)]; HN={}
for nm,ns in G:
    p=[one("h",n,42966,sysd=Z["K"][n]["half"]) for n in ns]; q=join(p) if len(ns)>1 else p[0]
    P,S,R,c=q
    if len(ns)==1 and P[0,1]>P[-1,1]: P,S,R=P[::-1],S[::-1],R[::-1]
    N+=1; cand=CAND.get(ns[0]); vw={n:none("identity below the jump unknown") for n in NAME.values()}; vw["clip3_high"]=pack(P,S,R,c,42966,id=None,why=["identity across the jump 42958-42959 not decided"],candidate=cand,end=tip(P,c,ns)); HN[ns[0]]=N
    J["lines"].append(dict(line=N,name=f"high lid only ({nm})",views_with_identity=0,clump3d_idlock=None,contrast=round(c,1),human_identified=False,root_end="point 0 = upper or left end; not proven to be the root",views=vw))
# single frames
ST={}
for f in range(42959,42963): ST[str(f)]={**{"27":pack(*join([one("hs",n,f,[f]) for n in (83,93,85)]),f)},**{str(k):pack(*join([one("hs",m,f,[f]) for m in dict(JOIN[1:]).get({97:"h82",63:"h63"}.get(n),[n])]) if n in (97,63) else one("hs",n,f,[f]),f) for n,k in HN.items()}}
for f in range(42956,42959): ST[str(f)]={"27":pack(*join([one("ls",n,f,[f]) for n in (43,47)]),f)}
J["steps"]=dict(note="single raw frames; line numbers as in 'lines'. 42959-42962 = the lines of clip3_high followed back (neighbouring frames match at 0.81-0.94), 42956-42958 = A only. Across 42958-42959 only A is linked. 42958 is a smeared frame",frames=ST)
VW=list(NAME.values())+["clip3_high"]; T={}
for n in VW:
    P={l["line"]:np.array(l["views"][n]["xy"]) for l in J["lines"] if l["views"][n].get("xy")}; T[n]=[]
    for i in P:
        for j in P:
            if i<j and len(P[i])>1 and len(P[j])>1:
                k=np.flatnonzero(seg_dist(P[i],P[j])[0]<3); k2=np.flatnonzero(seg_dist(P[j],P[i])[0]<3)
                if len(k) and len(k2): T[n].append(dict(lines=[i,j],points_first=k.tolist(),points_second=k2.tolist()))
J["touching"]=T; J["middle_frames"]["clip3_high"]=42966; J["possible_continuations"]=[c for c in J["possible_continuations"] if 0 not in c]; J["version"]="preliminary 2"; J["high_view"]=dict(excluded_by_eye=EYE,joined_by_eye=[j for j in JOIN],numbering="rule passed 19 % of lines, 12-16 % by accident: not informative, numbers withheld except A",upper_boundary=None)
for l in J["lines"]: l["views_with_identity"]=sum(v["id"] is not None for v in l["views"].values())
json.dump(J,open(OUT+"clump_lines.json","w"),indent=1)
w=[(l,l["views"]["clip3_high"]) for l in J["lines"] if l["views"]["clip3_high"].get("xy")]; sd=np.concatenate([v["sd"] for _,v in w]); print("high view lines",len(w),"sd median",np.median(sd).round(2),"p90",np.percentile(sd,90).round(2),f"<= 0.5 px {100*np.mean(sd<=.5):.0f} %"); [print(l["line"],l["name"],"contrast",v["contrast"],"sd",np.median(v["sd"]).round(2),v["end"],v.get("candidate") or "") for l,v in w]
from gc_highfig import pan
pair=[]
for f,y in ((42955,400),(42966,300)):
    L=[(l["line"],(ap(Z["MM"]["l",42955],l["views"]["clip3"]["xy"]) if 0 else l["views"]["clip3"]["xy"])) for l in J["lines"] if f==42955 and l["views"]["clip3"].get("xy") and l["views"]["clip3"]["id"] is not None] if f==42955 else [(l["line"],v["xy"]) for l,v in w]; f2=42954 if f==42955 else f; pair.append(np.hstack([pan(raw(2,f2),1290,y,394,260,3,ttl=str(f2)),pan(raw(2,f2),1290,y,394,260,3,L)]))
cv2.imwrite(OUT+"REVIEW/clump_lines_v2.png",np.vstack(pair))
