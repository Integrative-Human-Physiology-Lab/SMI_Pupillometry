"""preliminary 3 = 2 + arc A through clip 2 (42612-42625) + the 3D fit's lashes 2 and 4 (lines 102, 103 of ALL3) + the map-free identity check"""
import os,shutil
os.environ["OUTJ"]="_v2tmp.json"
from gc_clump_v2 import *
J=json.load(open(OUT+"_v2tmp.json")); Q=pickle.load(open(OUT+"clip2A.pkl","rb")); r=Q["r"]; W=Q["W"]; ID=pickle.load(open(OUT+"idcheck.pkl","rb")); A27=[l for l in J["lines"] if l["line"]==27][0]
def piece(n,f,win):
    a=r["ids"].index(n); ix=[r["frames"].index(k) for k in win]; o=r["off"][a][ix]; m=np.nanmean(o,0); k=np.isfinite(o).sum(0); ok=k>=1; sd=np.nanstd(r["off"][a][3:9],0); rn=np.maximum(sd/np.sqrt(max(len(ix)/3,1)),.2); return ap(W[f],(r["P"][a]+np.nan_to_num(m)[:,None]*r["N"][a]+[1290,400])[ok]),np.sqrt(rn[ok]**2+.5**2),rn[ok],float(np.median(r["con"][a]))
def arc(f,win):
    a,b,c=[piece(n,f,win) for n in (43,47,60)]; cut=c[0][:,0]>b[0][:,0].max()+1; d=seg_dist(b[0],c[0])[0]; b=(b[0],np.maximum(b[1],np.maximum(d,1.)),b[2],b[3]); return join([a,b,(c[0][cut],c[1][cut],c[2][cut],c[3])])
A27["views"]["clip2"]=pack(*arc(42616,[42615,42616,42617]),42616,id=27,why=[],id_basis="carried from clip3 by one motion of the whole band (score 0.81, best rival 0.29), no clump map; not confirmed by Valentin in clip 2")
for f in range(42612,42626): J["steps"]["frames"][str(f)]={"27":pack(*arc(f,[f]),f)}
J["steps"]["note"]+="; 42612-42625 = clip 2, A only; weakest steps 42619-42620 and 42620-42621 (0.60, 0.57; rivals 0.29, 0.30)"
B3=json.load(open(OUT+"clump_lines_base3.json"))
for n,k in ((102,2),(103,4)):
    l=[x for x in B3["lines"] if x["line"]==n][0]
    for v in ("clip2","clip3"): l["views"][v]=none("the clump map puts this lash where there is no dark line")
    l["views"]["clip3_high"]=none("not carried to the high lid"); l.update(name=f"the 3D fit's lash {k}",clump3d_idlock=k,human_identified=False,selected="my own trace of clip1_before that lies on the 3D fit's lash: the position is mine, the choice of line used theirs"); J["lines"].append(l)
A2=ID["per"]
for l in J["lines"]:
    l["views_with_identity"]=sum(v["id"] is not None for v in l["views"].values())
    if l["line"] in A2: l["mapfree_check_from_clip3"]={g:dict(same_number_nearest=bool(a),distance_px=float(d),next_line_px=float(e)) for g,(a,d,e) in A2[l["line"]].items() if g!="clip1_before"}
J["identity_check_without_maps"]="clip3 -> clip2 9 of 9 numbers nearest to the same number, clip5 6 of 7, clip1_after 6 of 8; clip1_before 2 of 7 but there no single motion stands out (0.25 against 0.23), so not a test. Lines moved 8/14/20 px: 0.70/0.57/0.42"
T={}
for n in list(NAME.values())+["clip3_high"]:
    P={l["line"]:np.array(l["views"][n]["xy"]) for l in J["lines"] if l["views"][n].get("xy") and len(l["views"][n]["xy"])>1}; T[n]=[dict(lines=[i,j],points_first=np.flatnonzero(seg_dist(P[i],P[j])[0]<3).tolist(),points_second=np.flatnonzero(seg_dist(P[j],P[i])[0]<3).tolist()) for i in P for j in P if i<j and (seg_dist(P[i],P[j])[0]<3).any() and (seg_dist(P[j],P[i])[0]<3).any()]
J["touching"]=T; J["version"]="preliminary 3"; shutil.copy(OUT+"clump_lines.json",OUT+"clump_lines_preliminary2.json"); json.dump(J,open(OUT+"clump_lines.json","w"),indent=1); os.remove(OUT+"_v2tmp.json")
for n in (27,102,103): l=[x for x in J["lines"] if x["line"]==n][0]; print(n,{g:(v["id"],len(v["xy"]),float(np.median(v["sd"]).round(2)),v["why"]) if v.get("xy") else v["why"] for g,v in l["views"].items()})
F=[]
for f,c in ((42616,1),(42620,1),(42622,1),(42624,1)):
    q=np.array(J["steps"]["frames"][str(f)]["27"]["xy"]); y=int(q[:,1].mean()-90); F.append(np.hstack([pan(raw(c,f),1330,y,330,170,3,ttl=str(f)),pan(raw(c,f),1330,y,330,170,3,[(27,q)])]))
for g,c,f in (("clip1_before",0,50006),("clip5",4,42716)):
    L=[(l["line"],l["views"][g]["xy"]) for l in J["lines"] if l["line"] in (102,103,14,12) and l["views"][g].get("xy")]; q=np.concatenate([p for _,p in L]); x,y=q.min(0).astype(int)-25; F.append(np.hstack([pan(raw(c,f),x,y,330,170,3,ttl=g),pan(raw(c,f),x,y,330,170,3,L)]))
h=min(a.shape[1] for a in F); cv2.imwrite(OUT+"REVIEW/clump_lines_v3.png",np.vstack([np.hstack([F[i][:,:h],F[i+1][:,:h]]) for i in (0,2,4)]))
