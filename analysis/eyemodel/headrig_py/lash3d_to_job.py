"""Convert measured 3D lashes (LASH_MATCH/depth) into the lash job's Lash3DFile json (LashMultiFrameJob.lashes3dFile).
Job format: {"space": "rig"|"eye"|"world", "source": str, "lashes": [{"frame": int (-1 = all), "id": str, "x": [...], "y": [...],
"z": [...], "width": mm (root), "widthTip": mm, "transmit": 0..1}]}, mm, polyline from the ROOT (on the lash line) to the tip.
RIG frame = st.transform local = geom_bn.py's frame (eye centre at the origin, gaze-independent, mm).
Accepted input (whatever the depth agent writes): a list, or a dict with a list under "lashes"/"polylines"; each lash either
{"pts"|"points"|"xyz": [[x,y,z],...]} or {"x":[],"y":[],"z":[]}; optional frame, id, width|width_mm|diameter_mm,
width_tip|widthTip, transmit|translucency|transmission. Polylines whose first point is farther from the eye centre than the last
are reversed (root first). usage: lash3d_to_job.py in.json out.json [space=rig] [frame_default=-1]"""
import sys, json, numpy as np
src, dst = sys.argv[1:3]; space = sys.argv[3] if len(sys.argv) > 3 else "rig"; fdef = int(sys.argv[4]) if len(sys.argv) > 4 else -1
D = json.load(open(src)); L = D if isinstance(D, list) else (D.get("lashes") or D.get("polylines") or [])
if isinstance(D, dict) and D.get("space"): space = D["space"]
out = []
for i, l in enumerate(L):
    P = np.array(l.get("pts") or l.get("points") or l.get("xyz") or np.stack([l["x"], l["y"], l["z"]], 1), float)
    if len(P) < 2: continue
    if np.linalg.norm(P[0]) > np.linalg.norm(P[-1]) + 1.0: P = P[::-1]   # root = the end nearer the eye
    g = lambda *ks, d=None: next((l[k] for k in ks if k in l and l[k] is not None), d)
    out.append(dict(frame=int(g("frame", d=fdef)), id=str(g("id", d=i)), x=P[:, 0].tolist(), y=P[:, 1].tolist(), z=P[:, 2].tolist(),
                    width=float(g("width", "width_mm", "diameter_mm", d=-1)), widthTip=float(g("widthTip", "width_tip", d=-1)),
                    transmit=float(g("transmit", "translucency", "transmission", d=0.0))))
json.dump(dict(space=space, source=src, lashes=out), open(dst, "w")); print(len(out), "lashes ->", dst, "space", space)
