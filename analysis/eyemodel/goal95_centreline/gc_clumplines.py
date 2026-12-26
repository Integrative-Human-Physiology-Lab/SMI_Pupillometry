"""clump_lines.json for the 3D clump fit: the shared lash set (trace_KALL_<g>), positions re-measured in the raw frames (raw_ALL_x.pkl), raw full-frame px at the middle frame of each stretch.
Identity per view: number only if the line is on a dark line there (>= 50 % of its length), its distance to the shared (all-stretch mean) line is < half the distance to the nearest OTHER line of the view, and the
independent single-stretch tracer has a line within 2 px median. Else id = null, with the reasons.  Uncertainty per point (across the line, 1 sd, px) = sqrt(random^2 + systematic^2): random = half difference
of the two halves of the frames (rms along +-3 points) or frame scatter / sqrt(n / 3), whichever is larger; systematic = median distance to the independent line (0.3 to 3 px)."""
from gc_clump import *
from gc_online import prof
from scipy.ndimage import uniform_filter1d
import gc_bezsearch  # noqa (cub, pts)
from gc_bezsearch import pts
SOL=os.environ.get("SOL","ALL"); R=pickle.load(open(OUT+f"raw_{SOL}_x.pkl","rb")); D={g:pickle.load(open(OUT+f"trace_K{SOL}_{g}.pkl","rb")) for g in GR}; SH=pickle.load(open(OUT+f"shared_K{SOL}.pkl","rb")); J={g:[c["P"] for c in traces(f"KJ{g}_{g}")[0]] for g in GR}; REF=np.array([X0,Y0],float); N=len(SH["C"])
K3=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/clump3d_idlock.npz")["image50009"]; m0=Map(0,50009); K3=[m0.inv(q+[235,0])-REF for q in K3]                       # their points are picture px = raw x - 235
V={}
for g,r in R.items():
    I=np.load(OUT+f"stack_K{g}.npz")["mean"]; h=len(r["frames"])//2; V[g]={}
    for a,i in enumerate(r["keep"]):
        o=r["off"][a]; n=np.isfinite(o).sum(0); mean=np.nanmedian(o,0); dh=(np.nanmean(o[:h],0)-np.nanmean(o[h:],0))/2; dh=np.sqrt(uniform_filter1d(np.nan_to_num(dh,nan=2.)**2,7,mode="nearest")); se=np.nanstd(o,0)/np.sqrt(np.maximum(n/3,1)); ok=np.isfinite(mean)&(n>=max(3,len(o)//2)); q=r["P"][a]+np.nan_to_num(mean)[:,None]*r["N"][a]
        if ok.sum()<3: continue
        q=q[ok]; pr=prof(I,q); on=(pr[:,2]*(np.abs(pr[:,0])<=1.5)).sum()/pr[:,2].sum(); dj=[np.median(seg_dist(q,p)[0]) for p in J[g]]; V[g][i]=dict(q=q,rnd=np.maximum(dh,se)[ok],on=float(on),con=float(np.median(D[g]["con"][i])),ind=float(min(dj)) if dj else 99.)
for g in V:
    for i,v in V[g].items():
        s=pts(SH["C"][i]); v["own"]=float(np.median(seg_dist(v["q"],s)[0])); v["oth"]=min([float(np.median(seg_dist(v["q"],w["q"])[0])) for j,w in V[g].items() if j!=i and w["con"]>=4 and w["on"]>=.5]+[99.]); w=[]
        if v["con"]<4: w.append("not seen here (contrast < 4 grey)")
        if v["on"]<.5: w.append("not on a dark line here")
        if v["own"]>=.5*v["oth"]: w.append("as near to another line as to its own place")
        if v["ind"]>2: w.append("independent trace of this stretch has no such line")
        c,f=GR[g][0],MID[g]; im=raw(c,f); q=np.round(Map(c,f)(v["q"]+REF)).astype(int); gl=cv2.dilate((im>=235).astype(np.uint8),np.ones((13,13),np.uint8)); gs=gl[q[:,1].clip(0,im.shape[0]-1),q[:,0].clip(0,im.shape[1]-1)].mean(); v["glint"]=float(gs)
        if gs>.25: w.append("runs along a glint: probably not a lash")
        v["why"]=w
NUM={i:i for i in range(N)}
if SOL!="ALL":                                                             # keep the numbers of ALL: mutual nearest shared lines <= 3 px (median both ways, over the shorter); new lines from 101
    C0=[resample(pts(c)) for c in pickle.load(open(OUT+"shared_KALL.pkl","rb"))["C"]]; C1=[resample(pts(c)) for c in SH["C"]]; D_=np.array([[min(np.median(seg_dist(a,b)[0]),np.median(seg_dist(b,a)[0])) for b in C0] for a in C1]); NUM={}; q=101
    for i in range(N):
        j=int(D_[i].argmin())
        if D_[i,j]<=3 and int(D_[:,j].argmin())==i: NUM[i]=j
        else: NUM[i]=q; q+=1
    print("old numbers kept",sorted(j for j in NUM.values() if j<100),"lost",[j for j in range(len(C0)) if j not in NUM.values()],"new",q-101)
L=[]
for i in range(N):
    s=pts(SH["C"][i]); s=s if s[0,1]<=s[-1,1] else s[::-1]; vw={}
    for g in GR:
        v=V[g].get(i)
        if v is None or v["con"]<4 or v["on"]<.25: vw[NAME[g]]=dict(id=None,xy=None,why=(v or {}).get("why",["not measured"])); continue
        q,rn=v["q"],v["rnd"]; 
        if q[0,1]>q[-1,1]: q,rn=q[::-1],rn[::-1]
        sysd=float(np.clip(v["ind"],.3,3.)); mm=Map(GR[g][0],MID[g]); vw[NAME[g]]=dict(id=NUM[i] if not v["why"] else None,why=v["why"],frame=int(MID[g]),xy=(mm(q+REF)).round(2).tolist(),ref=(q+REF).round(2).tolist(),sd=np.sqrt(rn**2+sysd**2).round(2).tolist(),sd_random=rn.round(2).tolist(),seen="measured in this view's raw frames (the map gives only the start)",contrast=round(v["con"],1),on_dark_line=round(v["on"],2),dist_independent_px=round(v["ind"],2),dist_shared_px=round(v["own"],2),dist_nearest_other_px=round(min(v["oth"],99.),1))
    k=[float(np.median(seg_dist(resample(q),s)[0])) for q in K3]; b=int(np.argmin(k)); nid=sum(x["id"] is not None for x in vw.values()); c=[x["contrast"] for x in vw.values() if x.get("contrast")]
    L.append(dict(line=NUM[i],views_with_identity=nid,clump3d_idlock=b if k[b]<=4 else None,clump3d_idlock_distance_px=round(k[b],1),contrast=float(np.median(c)) if c else 0.,ref_mean=(resample(s)[::6]+REF).round(2).tolist(),root_end="point 0 = upper end = first VISIBLE point towards the lid; not proven to be the root",views=vw))
T={}
for g in GR:                                                                   # lines that touch or merge in this view
    P={l["line"]:np.array(l["views"][NAME[g]]["ref"]) for l in L if l["views"][NAME[g]].get("xy")}; T[NAME[g]]=[]
    for i in P:
        for j in P:
            if i<j: d=seg_dist(P[i],P[j])[0]; k=np.flatnonzero(d<3); d2=seg_dist(P[j],P[i])[0]; k2=np.flatnonzero(d2<3); (T[NAME[g]].append(dict(lines=[i,j],points_first=k.tolist(),points_second=k2.tolist())) if len(k)>=2 and len(k2) else None)
CT=[]                                                                           # one lash in two pieces? end of i next to the start of j in the shared lines, same direction
for i in range(N):
    for j in range(N):
        if i==j: continue
        a,b=[(lambda q:q if q[0,1]<=q[-1,1] else q[::-1])(resample(pts(SH["C"][k]))) for k in (i,j)]; ta,tb=a[-1]-a[-10],b[min(9,len(b)-1)]-b[0]; g=float(np.linalg.norm(b[0]-a[-1])); d=float(seg_dist(b[:1],a)[0][0]); cs=float(ta@tb/np.linalg.norm(ta)/np.linalg.norm(tb))
        if cs>.9 and (g<12 or d<3): CT.append([NUM[i],NUM[j]])
L.sort(key=lambda l:-l["views_with_identity"]); vs=os.environ.get("VERSION","preliminary 1")
json.dump(dict(version=vs,eye="BN_070622 left",coordinates="xy = RAW full-frame px at 'frame'; ref = crop px of frame 50009 after removing the clump map",use="distance ACROSS the line only; position along a lash is not measured",identity="id = line number where identity is supported in that view, null where unsure (why); a view without xy = not seen. The clump maps put the views together first, so equal numbers are supported, not proven",uncertainty="sd = 1 sd across the line, px: random (raw frames, halves) and systematic (independent trace) together; precision, no human truth",middle_frames={NAME[g]:int(MID[g]) for g in GR},touching=T,possible_continuations=CT,lid_line=None,held_out="63449-63530 not used",lines=L),open(OUT+os.environ.get("OUTJ","clump_lines.json"),"w"),indent=1)
print(vs,"lines",N,"| views with identity:",{k:sum(l["views_with_identity"]==k for l in L) for k in range(6)}); 
for n in NAME.values(): w=[l["views"][n] for l in L if l["views"][n].get("xy")]; sd=np.concatenate([x["sd"] for x in w]); print(f"{n}: seen {len(w)}, with identity {sum(x['id'] is not None for x in w)}, sd median {np.median(sd):.2f} (p90 {np.percentile(sd,90):.2f}), sd <= 0.5 px: {100*np.mean(sd<=.5):.0f} %")
for k in range(11): print("their lash",k,"-> mine",[(l["line"],l["clump3d_idlock_distance_px"],[n.replace("clip","") for n,x in l["views"].items() if x["id"] is not None]) for l in L if l["clump3d_idlock"]==k] or f"none (nearest {min((round(float(np.median(seg_dist(resample(K3[k]),pts(SH['C'][i]))[0])),1),i) for i in range(N))})")
print("possible continuations",CT)
for l in L:
    if l["line"] in (12,19,18,14,15,7,16): print(l["line"],"theirs",l["clump3d_idlock"],{n:(x["id"],x.get("dist_shared_px"),x.get("dist_nearest_other_px"),x.get("dist_independent_px"),x.get("on_dark_line"),x["why"]) for n,x in l["views"].items()})
