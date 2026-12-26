"""preliminary 5: h74 = lash 8 identified by eye (Valentin). CPU only: the GPU is hidden, so no slot is taken"""
import os; os.environ["CUDA_VISIBLE_DEVICES"]=""
import gc_common, mc2_gpu; mc2_gpu._held=mc2_gpu._held or True
from gc_number import *
import shutil
E=pickle.load(open(OUT+"events.pkl","rb"))[56293]
for h in E: h["F"]=h["F"].astype(np.float32); h["G"]=h["G"].astype(np.float32); h["B"]=np.asarray(h["B"])
Z["t92"]=E[:2]; assert E[1]["b"]==56292; X=np.array([1491,516.]); r=[]
for k,P in LOW.items():
    q,ok=land(P,"t92"); r.append((round(float(np.linalg.norm(q-X,axis=1).min()),1),k,round(float(ok.mean()),2)))
print("clip 3 lines carried to 56292, distance to the marked point:",sorted(r)[:8]); d12=[x for x in r if x[1]=="L12"][0]
if len(sys.argv)>1:
    d=json.load(open(OUT+"clump_lines.json")); 
    if d["version"]=="preliminary 4": shutil.copy(OUT+"clump_lines.json",OUT+"clump_lines_preliminary4.json")
    ev=dict(point_56292=[1491,516],point_56295=[1511,476],my_unsteered_track_56295_to_56292_px=.6,line_in_56295_to_point_px=1.9,line_56295_to_h74_at_42966_px=.7,next_line_at_42966_px=16.,clip3_line12_carried_to_56292_px=d12[0],written_rule="still NOT met (2 fresh bridges, 3 required); identity rests on the eye identification plus the map 56295 -> 42966")
    h=[l for l in d["lines"] if l.get("name")=="high lid only (h74)"][0]; h.pop("candidate_identity",None); h["identified_by_eye"]=dict(lash=12,**{"3d_lash":8},status="identified by eye",source="Valentin, by eye (56292-56295)",evidence=ev)
    l=[l for l in d["lines"] if l["line"]==12][0]; l["same_lash_at_high_lid"]=dict(line=h["line"],view="clip3_high",source="Valentin, by eye (56292-56295)")
    d["version"]="preliminary 5"; d["lid_jump_link"].update(status="h74 = lash 8 identified by eye (Valentin); line numbers and coordinates unchanged since preliminary 3",H1="identified by eye; the written rule stays not met",use="lash 8 may be used at 42966 as a human identification; report it as such"); json.dump(d,open(OUT+"clump_lines.json","w")); print(d["version"],h["line"])
