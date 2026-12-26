"""clump_lines.json preliminary 4 (candidate identities only, no number changed), contact sheet of the passages, frame declaration"""
from gc_number import *
import shutil
from gc_tie import slow
for k in ("l68","l45","l50"):
    c=sorted((round(float(a),1),round(float(o),2),n) for n,x in LOW.items() if n[0]=="L" for a,o in [beside(LOW[k],x)] if o>0)[:3]; print(k,"beside at low lid (median px, share, line)",c)
ROWS=[("1818-1830 slowest; ties to clip 3 weak",[1818,1821,1824,1827,1830]),("56291-56295 fresh bridge, usable",[56291,56292,56293,56294,56295]),("43599-43601 fresh bridge, usable",[43599,43600,43601]),("62399-62404 route R1",[62399,62400,62401,62402,62403]),("56624-56632 route R2",[56624,56625,56627,56629,56630]),("43398-43413 route R3",[43398,43402,43406,43410,43413]),("18165-18172 route R4, fails",[18165,18167,18169,18171,18172])]
phi=np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/lid_phi.npy"); R=[]
for t,fs in ROWS:
    c=[]
    for f in fs:
        im=slow(f); im=np.asarray(im); im=im if im.shape[1]>1500 else np.pad(im,((0,0),(900,0))); a=cv2.cvtColor(np.clip(im[150:640,1200:1740]*1.25,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR); a=cv2.resize(a,None,fx=.75,fy=.75,interpolation=cv2.INTER_AREA); cv2.putText(a,f"{f}  {phi[f]:.1f}",(6,360),0,.55,(80,255,255),1); c.append(a)
    while len(c)<5: c.append(np.zeros_like(c[0]))
    r=np.hstack(c); cv2.putText(r,t,(6,20),0,.6,(0,0,0),5); cv2.putText(r,t,(6,20),0,.6,(80,255,80),1); R.append(r)
cv2.imwrite(OUT+"REVIEW/slow_passages.png",np.vstack(R))
N2=json.load(open(OUT+"number2.json")); p=json.load(open("PREREG_slow.json"))
p["RESULT_amendment_2"]={"deviations":"after the first pass gave one usable event, chains were retried with 1-frame steps and up to 4 candidate end frames per side (allowed step was <= 3); 56293 became usable only then. gc_number2.py's 'consensus' pools R1-R3 with the fresh events, which the rule did not allow, so it is not used as a test","fresh_bridges":"2 usable (56291-56295, 43599-43601); the rule needs 3, so the rule is NOT met for any line","H1":"NOT CONFIRMED by the rule, but favoured: in both fresh bridges the upper piece of lash 8 (0.7, 2.6 px; next line 14-16) and l68 (0.3, 0.2 px) lie beside h74; first routes: l68 3/3, upper piece 1/3 and lost in 2, l45 1 of 5. Lines moved 8-20 px meet h74 in 4-6 %. Lower piece of lash 8 meets no traced high line in any bridge","H2":"NOT SUPPORTED, not decidable: lash 10 meets R in 0 of 5 bridges (lost in 4, 13.8 px from h66 in 1); rim end L24 meets R only in R3, L6 only in 43599","pooled_five_bridges_uninformative":{"real":N2["real"],"moved_8_14_20":N2["moved"]}}
for q in ("PREREG_slow.json",OUT+"PREREG_slow.json"): json.dump(p,open(q,"w"),indent=1)
d=json.load(open(OUT+"clump_lines.json"))
if d["version"]=="preliminary 3": shutil.copy(OUT+"clump_lines.json",OUT+"clump_lines_preliminary3.json")
h=[l for l in d["lines"] if l.get("name")=="high lid only (h74)"]; assert len(h)==1
h[0]["candidate_identity"]={"lash":12,"3d_lash":8,"status":"candidate, NOT confirmed (2 fresh bridges, 3 required)"}
d["version"]="preliminary 4"
d["lid_jump_link"]=dict(status="no new number; the only change from preliminary 3 is one candidate",H1=p["RESULT_amendment_2"]["H1"],H2=p["RESULT_amendment_2"]["H2"],bridges={"fresh":["56291-56295","43599-43601"],"first":["62399-62403","56625-56630","43398-43413"]},use="fit with and without the candidate; do not count it as an identified lash")
json.dump(d,open(OUT+"clump_lines.json","w"))
fr=set()
for n in ("slow_frames_0","slow_frames_1","slow_b_0","br_0","br_1","ev_0","ev_1"):
    z=np.load(OUT+n+".npz")
    for k in z.files: fr|=set(range(int(k),int(k)+(len(z[k]) if z[k].ndim==3 else 1)))
fr=sorted(fr); rg=[]
for g in fr:
    if rg and g==rg[-1][1]+1: rg[-1][1]=g
    else: rg.append([g,g])
f=json.load(open(OUT+"FRAMES_USED.json")); f["lid_jump_bridges_2026-12-25"]={"what":"even blocks only; searched, registered and used to carry lines; nothing fitted","quarter_res_search":"all allowed even-block frames with lid angle 10.5-16.5 deg","decoded_ranges":rg}; json.dump(f,open(OUT+"FRAMES_USED.json","w"),indent=1)
print(d["version"],len(d["lines"]),len(rg),"ranges")
