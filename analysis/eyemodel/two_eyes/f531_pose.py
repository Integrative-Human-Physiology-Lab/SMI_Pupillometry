"""TWO_EYES: the BN f531 eye pose re-solved with the two-eye rig's LEFT nasal LED at its N2-derived distance (limbus + both main
glints; the limbus = the rig_refit input's fitted limbus px, the real glints), RIG_REFIT model, m 1, roll 0, dz of the rig_refit input); predicted Unity px of N, T and the cross glint N2 at that pose.
Updates UNITY_VIEW2/two_eyes_input.json (eyeT, gaze for the demo) and writes parts/f531_two_eyes.json"""
import json, numpy as np
import te_core as C
rig = C.rig; M = C.M
a = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/rig_refit_input.json")); fn = "D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/two_eyes_input.json"; t = json.load(open(fn))
ob = dict(a["observed_unity_px"], limbus=a["predicted_unity_px"]["limbus"]); pic = lambda k: np.array([[1450.0 - ob[k][0], ob[k][1]]])
D = dict(LIM=pic("limbus"), GT=pic("T"), GN=pic("N")); Lt, Ln, Lx = np.array(t["leftTemporal"]), np.array(t["leftNasal"]), np.array(t["rightNasal"])
dz = np.array([float(a["eyeT"][2])]); P = M.solve_multi(dz, Lt, Ln, D, (1, 1, 1))
lim, gt, gn = M.model(P, dz, Lt, Ln); Tn = np.r_[P[0, 2:4], 0] + dz[0] * M.FW
fr = dict(P=P, dz=dz, pose=dict(m=1.0, roll=0.0)); px, _, _ = C.glint_px(fr, Lx)
res = dict(pose_gaze=P[0, :2].tolist(), eyeT=Tn.tolist(), was=dict(eyeT=a["eyeT"], gaze=[a["gazeX"], a["gazeY"]]),
           unity_px=dict(limbus=[1450 - lim[0, 0], lim[0, 1]], T=[1450 - gt[0, 0], gt[0, 1]], N=[1450 - gn[0, 0], gn[0, 1]], N2=[1450 - px[0, 0], px[0, 1]]),
           observed_unity_px=ob, N2_real_unity_px=[ob["N"][0] - 63.0, ob["N"][1] - 1.0])
print(json.dumps(res, indent=1, default=float))
t.update(eyeT=Tn.tolist(), gazeX=float(P[0, 0]), gazeY=float(P[0, 1]), f531_predicted_unity_px=res["unity_px"], f531_N2_real_unity_px=res["N2_real_unity_px"])
json.dump(t, open(fn, "w"), indent=1); json.dump(res, open(C.OUT + "parts/f531_two_eyes.json", "w"), indent=1, default=float)
