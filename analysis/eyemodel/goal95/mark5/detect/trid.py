import json,numpy as np,cv2
d=json.load(open("lines.json"));L=d["lines"];print(L[0].keys() if isinstance(L[0],dict) else L[0])
for q in L:
    if q.get("view")=="clip2" or "clip2" in str(q.get("view")):print({k:(v if not isinstance(v,(list,dict)) else (type(v).__name__,len(v))) for k,v in q.items()})
print({k:(type(v).__name__,list(v)[:6] if isinstance(v,dict) else len(v)) for k,v in d["tracks"].items()})
