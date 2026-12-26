"""passage_tracks.json: every surviving lash of the six passages, position across the line in every raw frame, uncertainty, independent confirmation, links between passages; picture REVIEW/passage_tracks.png"""
from gc_pscore import *
SC=json.load(open(OUT+"pass_scores.json")); CR=pickle.load(open(OUT+"pass_cross.pkl","rb")); OFF=np.array([1100,60.]); GR_={x:f"G{i+1}" for i,g in enumerate(CR["groups"]) for x in g}; FO={n:pickle.load(open(OUT+f"follow_{n}.pkl","rb")) for n in PG}
def wide(p): return np.median(p[:,0])<580
# uncertainty: tracked line against the independent line it lies on (same frame), per contrast class; both traces' errors are in it
E={c:[] for c in ("dark","middle","faint")}; CF={}
for n,X in FO.items():
    R=RS[n]; T=X["main"]["T"]; L={f:load(f)[0] for f in {R["a"],R["b"],R["mid"]} if f!=X["ref"]}
    for i in np.flatnonzero(X["main"]["survive"]):
        k=0
        for f,q in L.items():
            if not T[f][2][i]: continue
            j=lands(T[f][0][i],q)
            if j>=0: k+=1; E[CL(X["con"][i])].append(float(np.nanmedian(across(T[f][0][i],q[j]))))
        CF[n,i]=(k,len(L))
SD={c:round(float(1.4826*np.median(v)),2) for c,v in E.items()}; print("sd px by class",SD,{c:len(v) for c,v in E.items()}); P=[]; tot={}
for n,X in FO.items():
    M=X["main"]; T=M["T"]; D=[]
    for i in np.flatnonzero(M["survive"]):
        p0=X["P"][i]
        if not wide(p0): continue
        c=CL(X["con"][i]); fr={}
        for f in M["frames"]:
            q=T[f][0][i]; ok=bool(T[f][2][i]); fr[str(f)]=dict(xy=(q[np.unique(np.r_[np.arange(0,len(q),6),len(q)-1])]+OFF).round(2).tolist(),measured=ok,contrast=round(float(T[f][1][i]),1),sd=SD[c] if ok else round(float(np.hypot(SD[c],2.5)),2))
        k,m=CF[n,i]; D.append(dict(track=int(i),contrast=round(float(X["con"][i]),1),contrast_class=c,back_px=[round(float(M["tb"][0][i]),2),round(float(M["tb"][1][i]),2)],independent_confirmations=[k,m],reliable=bool(k>=2),group=GR_.get((n,int(i))),frames=fr))
    if n=="56291":
        q=np.array([1511,476.])-OFF; j=int(np.argmin([np.linalg.norm(X["P"][d["track"]]-q,axis=1).min() for d in D])); D[j]["identified_by_eye"]=dict(lash=12,**{"3d_lash":8},source="Valentin, by eye (56292-56295)"); print("lash 8 = track",D[j]["track"],"confirmations",D[j]["independent_confirmations"],"group",D[j]["group"])
    P.append(dict(passage=n,frames=list(M["frames"]),start_frame=X["ref"],held_out_frame=X["mid"],lines_traced=len(X["P"]),tracks=D,score={k:SC["passages"][n][k] for k in ("survive","decoy_survive","land_real","land_moved","mutual","held")},skin_motion={f"{a}->{b}":(lambda A:(np.hstack([A[:,:2],(A[:,2]+OFF-A[:,:2]@OFF)[:,None]])).round(5).tolist())(np.asarray(v)) for (a,b),v in RS[n]["S"].items() if b==a+1})); tot[n]=(len(D),sum(d["reliable"] for d in D),sum(d["group"] is not None for d in D))
print("tracks, confirmed in >= 2 independent traces, linked to another passage",tot,"sum",np.sum(list(tot.values()),0))
json.dump(dict(version="1",eye="BN_070622 left",coordinates="xy = RAW full-frame px at that frame",use="distance ACROSS the line only; position along a lash is not measured",uncertainty="sd = 1 sd across the line by contrast class, from the tracked line against the independent trace it lies on; larger where not measured in that frame. No human truth",warning="A track is a dark line followed through the lid motion, NOT a proven whole lash: separate traces split the clump differently (see joint_test). Prefer tracks with reliable = true",reliable="an independent single-frame trace has the same line in >= 2 frames",headline=SC["headline"],by_class=SC["by_class"],survivors_only=SC["survivors_only"],groups=CR["groups"],between={f"{a}-{b}":v for (a,b),v in CR["rep"].items()},joint_test="joint_scores_all1.json: rule not met (halves against single frames +10 points at 3 px, -0.6 at 1 px)",passages=P),open(OUT+"passage_tracks.json","w"),default=lambda o:o.item() if hasattr(o,"item") else str(o))
pal=[(80,80,255),(80,255,80),(255,160,60),(60,230,255),(255,80,255),(255,255,80)]; V=[]
for q in P:
    r=[]
    for f in (q["frames"][0],q["start_frame"] if q["start_frame"] not in (q["frames"][0],q["frames"][-1]) else q["held_out_frame"],q["frames"][-1]):
        im=cv2.cvtColor(cv2.resize(np.clip((F[f][200:540,40:600]-30)*1.4,0,255).astype(np.uint8),None,fx=1.4,fy=1.4,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
        for d in q["tracks"]:
            if d["reliable"] or "identified_by_eye" in d: x=(np.array(d["frames"][str(f)]["xy"])-OFF-[40,200]+.5)*1.4; cv2.polylines(im,[np.round(x*16).astype(np.int32)],False,(255,255,255) if "identified_by_eye" in d else pal[d["track"]%6],2 if "identified_by_eye" in d else 1,cv2.LINE_AA,4)
        cv2.putText(im,str(f),(8,20),0,.6,(0,0,0),4); cv2.putText(im,str(f),(8,20),0,.6,(0,255,255),1); r.append(im)
    V.append(np.hstack(r))
cv2.imwrite(OUT+"REVIEW/passage_tracks.png",np.vstack(V))
