import json,numpy as np
from collections import Counter,defaultdict
A={}
for l in open("answers_raw.txt",encoding="utf8"):
    if l.startswith("{"):
        d=json.loads(l).get("data")
        if d: A[d["card"]]=d
K={k["id"]:k for k in json.load(open("key.json"))};z=np.load("../casters_nasal_20261225_v2.npz");print(len(A),z.files)
T=defaultdict(Counter);J=defaultdict(int);out=[]
P=z["px_f531"];ob=z["observed"]
for i,k in K.items():
    T[k["kind"]][A[i]["a"]]+=1;J[k["kind"]]+=A[i]["j"]
    q=np.array(k["f531"]);L=np.hypot(*np.diff(q,axis=0).T).sum();s=k["strand"];d=k["kind"]=="decoy"
    out.append(dict(card=i,kind=k["kind"],strand=None if d else s,answer=A[i]["a"],jumps=A[i]["j"],len_px=round(float(L)),conf=None if d else int(z["confidence"][s]),contrast=None if d else round(float(z["contrast_grey"][s]),1),rooted=None if d else bool((~ob[s]).any() or z["rooted"][s]) if "rooted" in z.files else None,mean=q.mean(0).round().tolist()))
json.dump(out,open("answers_joined.json","w"),indent=0)
for k in T: print(k,dict(T[k]),"jumps",J[k])
for v in("lash","unsure","not"):
    s=[o for o in out if o["answer"]==v and o["kind"]!="decoy"];print(v,len(s),"len",np.median([o["len_px"] for o in s]),"contrast",np.median([o["contrast"] for o in s]))
for c in(2,1,0):print("conf",c,Counter(o["answer"] for o in out if o["conf"]==c and o["kind"]!="normal"))
for lo,hi in((0,25),(25,50),(50,999)):print("len",lo,hi,Counter(o["answer"] for o in out if o["kind"] in("side2","side_other") and lo<=o["len_px"]<hi))
for o in out:
    if o["kind"]=="decoy" and o["answer"]!="not" or o["kind"]=="normal" and o["answer"]!="lash" or o["jumps"]:print(o)
dt=np.diff(sorted(a["t"] for a in A.values()))/1000;print("sec/card",np.median(dt))
