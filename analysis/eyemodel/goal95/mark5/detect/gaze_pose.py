# eye turn (deg) and eye shift (mm) in the eye-turn clips, with the full-recording method (limbus + the two lamp reflections) -> detect/gaze_pose.json
import sys,json;sys.path.insert(0,"D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/code")
import numpy as np,fr_pose as P
Z=np.load("detect/gaze_frames.npz");I=dict(zip(Z["f"].tolist(),Z["I"]));O={}
for a,b in((10020,10140),(31060,31180)):
    for f in range(a,b):
        try:O[f]=P.pose(f,I[f][:,235:1686].copy())
        except Exception as e:O[f]=dict(src="error "+type(e).__name__)
    S=[O[f] for f in range(a,b)];print("\n",a,{s:sum(o["src"]==s for o in S) for s in {o["src"] for o in S}},"limbus known in",int(np.isfinite(P.LX[a:b]).sum()))
    for f in range(a,b,6 if a>20000 else 4):
        o=O[f];print(f,o["src"],"turn",np.round(o.get("gaze",[np.nan]*2),1).tolist(),"shift",np.round(o.get("T",[np.nan]*3)[:2],2).tolist(),"limbus",np.round(o.get("limbus_full",[np.nan]),0).tolist() if o.get("limbus_full") else (np.round([P.LX[f],P.LY[f]],0).tolist()),"reflections",np.round(o["glints_full"],0).tolist() if o.get("glints_full") else None)
json.dump({str(k):v for k,v in O.items()},open("detect/gaze_pose.json","w"))
