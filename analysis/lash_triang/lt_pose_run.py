"""fit lid poses (lt_pose.fit, BEND_SD 8) for a frame range; CPU, one process. usage: lt_pose_run.py g0 g1 step"""
import sys, os, json, numpy as np, lt_common as C, lt_pose as P
P.BEND_SD = 8.0; P.TWO_EDGE = os.environ.get("LT_TWO_EDGE", "0") == "1"
g0, g1, st = map(int, sys.argv[1:4]); Pm, Pr = P.margin_model(); prev = None
for g in range(g0, g1 + 1, st):
    try:
        d = P.fit(g) if prev is None else P.fit(g, init=None)
        E = P.edge_map(C.frame(g)); q, _ = C.project(Pm, P.view(d)); s = P.segment_offsets(E, q)
        d["segments"] = [{k: x[k] for k in ("x_mid", "offset_px", "contrast")} for x in s]; json.dump(d, open(P.PD + f"pose_g{g}.json", "w"), indent=1)
        good = [x["offset_px"] for x in s if x["contrast"] >= 5]
        print(g, "a_r %.2f roll %.2f E %.1f" % (d["a_r"], d["roll"], d["edge_mean_fit"]), "clear segs %d med|off| %.1f" % (len(good), np.median(np.abs(good)) if good else np.nan), flush=True)
    except Exception as e: print(g, "ERR", e, flush=True)
C.log_inputs(P.PD + f"inputs_md5_{g0}_{g1}.json")
