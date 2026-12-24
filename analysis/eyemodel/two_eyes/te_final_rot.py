"""TWO_EYES: SEP pinned (IOD prior), r_n and the inter-unit rotation (yaw, pitch) FREE, fitted to N2 of both eyes: does N2 alone
recover the rotation the LED fits imply, at a physical unit separation? -> parts/final_rot.json"""
import sys, json, numpy as np
from scipy.optimize import least_squares
sys.argv = [sys.argv[0], "shared", "none"]
exec(open(__file__.replace("te_final_rot.py", "te_fit.py")).read().split("res = dict(tag=TAG")[0])
out = {}
for sep in (60.0, 64.0, 68.0):
    o = least_squares(lambda x: vec([x[0], sep, x[1], x[2]], "rotfit"), [36.0, -5.0, 5.0], bounds=([12, -20, -20], [300, 20, 20]), diff_step=1e-3, max_nfev=150)
    sc = score([o.x[0], sep, o.x[1], o.x[2]], "rotfit"); out[str(sep)] = dict(r_n=o.x[0], yaw=o.x[1], pitch=o.x[2], cost=o.cost, held={k: v.get("held", v.get("train"))["median_px"] for k, v in sc.items()}, scores=sc,
                                                                           sources={k: v.tolist() for k, v in sources([o.x[0], sep, o.x[1], o.x[2]], "rotfit").items()})
    print("SEP", sep, "r %.1f yaw %.2f pitch %.2f cost %.2f" % (o.x[0], o.x[1], o.x[2], o.cost), out[str(sep)]["held"], flush=True)
out["LED_rotation"] = RREL_INFO; json.dump(out, open(C.OUT + "parts/final_rot.json", "w"), indent=1, default=float)
