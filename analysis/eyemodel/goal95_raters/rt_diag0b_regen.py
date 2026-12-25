"""Regenerates the round 0b items from their seed for rt_diag0b_vis.py (rt_plant.py as of commit e89be99) -> _work/re0b.pkl"""
import json,pickle,numpy as np,rt_plant as P
from rt_common import *
if __name__=="__main__":
    it,_=P.known(P.QUOTA,720000); K=json.load(open(KEYDIR+"round0b/key.json"))["items"]; ok=0; L=[(u,np.array(i["line"]),i) for u,i in K.items()]; out=[]
    for x in it:
        l=x["tr"][x["a"]]; m=[(u,i) for u,q,i in L if i["frame"]==x["meta"]["frame"] and i["cls"]==x["cls"] and abs(q.mean(0)-l.mean(0)).max()<1]; ok+=len(m)==1
        if m: out.append((m[0][0],x))
    print("matched",ok,"of",len(it)); pickle.dump(out,open(ROOT+"_work/re0b.pkl","wb")); print("REGEN DONE")
