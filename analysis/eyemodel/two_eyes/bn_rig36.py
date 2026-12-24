"""TWO_EYES: the LEFT unit's LED pair refit on BN_070622_L alone with the nasal LED at the two-eye distance (geometry.json r_n;
direction free, temporal free), BN anchor gauge, pose (dz per block) refit -> parts/bn_rig36.json; then the f531 pose with it
(f531_pose.py reads it). For the Unity demo only: the cross-eye analysis itself used the shared rig's poses."""
import os, sys, json, numpy as np
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import fit as F
G = json.load(open("D:/Komisaruk_Lab/Iris Study/TWO_EYES/parts/geometry.json")); r = G["r_nasal_L"]
S, L, P = F.full_state("L"); rid = "BN_070622_L"; F.ROUNDS = 3
Lt, Ln, poses, info = F.fit_rig("L", [rid], L, {rid: dict(P[rid])}, ("anchor",), kind=("r", None, r), tag="BN n r=%.1f" % r)
o = dict(r_n=r, LED_temporal=Lt, LED_nasal=Ln, geometry=F.geom(Lt, Ln), pose=poses[rid], heldout=F.score(rid, poses[rid], Lt, Ln), shared_heldout=S["heldout"][rid]["both_median"], info=info)
json.dump(F.js(o), open("D:/Komisaruk_Lab/Iris Study/TWO_EYES/parts/bn_rig36.json", "w"), indent=1)
print("BN rig at r_n %.1f: held-out %s (shared %.2f)" % (r, o["heldout"]["both_median"], o["shared_heldout"]), F.geom(Lt, Ln)["temporal"]["az_el_r"], F.geom(Lt, Ln)["nasal"]["az_el_r"])
