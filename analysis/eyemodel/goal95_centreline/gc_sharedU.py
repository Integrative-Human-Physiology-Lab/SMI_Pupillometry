"""Coverage variant for clump_lines.json (not one of the pre-written test arms): shared set ALL + every line that only a single-stretch trace found (> 3 px median from all others), two passes of moves. -> ALL2"""
from gc_shared import *
C=[c for c in pickle.load(open(OUT+"shared_KALL.pkl","rb"))["C"]]; n0=len(C)
for g in "bacde":
    f=pickle.load(open(OUT+f"trace_KJ{g}_{g}.pkl","rb"))
    for c,con in zip(f["C"],f["con"]):
        p=resample(pts(c))
        if len(p)<20 or np.median(con)<4: continue
        if min(np.median(seg_dist(p,resample(pts(q)))[0]) for q in C)>3: C.append(c)
print("start",n0,"+",len(C)-n0,"lines seen by one stretch only",flush=True); run(list("bacde"),24,"ALL2",start=C)
