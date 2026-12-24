"""RIG_REFIT model prediction of BN_070622 LEFT f531 (RAW part-0 48686) glints, for the Unity glint check.
Shared LEFT LEDs + BN_070622_L pose (m 1, roll 0, dz(t) interpolated at f531) + the medium glint as the temporal LED's
mirror image in the plate at D mm from the (virtual) lens along the camera axis (medium.py convention, D = 20: BN 1.6 px).
Per-frame eye pose (gaze 2 + T x/y 2) solved from the f531 limbus centre + ONE glint (as the refit), and the joint
limbus + both glints pose (used for Unity). Writes UNITY_CHECK/predict_f531.json."""
import sys, json, numpy as np
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import rrmodel as M, fit as F, medium as MD, glintdet as GD, cv2, cornea_model as CM
OUT = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/"; D_PLATE = 20.0; G531 = 48686
# optional cornea: python predict_f531.py <cornea json with "cornea": {Rx, Ry, Q} and "pose_BN_070622_L"> -> BN-cornea prediction
CJ = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else None
if CJ: c_ = CJ["cornea"]; CM.patch(Rx=c_["Rx"], Ry=c_["Ry"], Q=c_["Q"], R=c_["Rx"])
P = json.load(open("D:/Komisaruk_Lab/Iris Study/RIG_REFIT/PROPOSED_RIG_ALL.json"))["units"]["LEFT"]
Lt, Ln = np.array(P["LED_temporal"]["pos_mm"]), np.array(P["LED_nasal"]["pos_mm"]); pose = P["per_recording_pose"]["BN_070622_L"]
d = F.data("BN_070622_L"); t531 = G531 / 30.0
zb = np.array([(CJ["pose_BN_070622_L"]["dz"] if CJ else pose["dz_by_train_block_mm"])[str(b)] for b in d["pblocks"]]); dz = float(np.interp(t531, d["ptimes"], zb))
g = cv2.imread(OUT + "real_f531_picture.png", 0)
obs = dict(T=GD.main_glint(g, (293, 548)), N=GD.main_glint(g, (773, 520)), M=GD.medium_glint(g, (678, 534)))
LIM = np.array([553.1631469726562, 528.590576171875])   # f531 calibrated limbus centre (geom_bn REF_PIX)
D = dict(LIM=LIM[None], GT=np.array([[obs["T"]["x"], obs["T"]["y"]]]), GN=np.array([[obs["N"]["x"], obs["N"]["y"]]]))
c, n = MD.plate("L", D_PLATE); V = MD.reflect(Lt, c, n)
def glints(Pp):
    gz = Pp[:, :2]; T = np.c_[Pp[:, 2:4], np.zeros(len(Pp))] + dz * M.FW[None]
    return [M.proj(M.glint_union(gz, T, L))[0].tolist() for L in (Lt, Ln, V)] + [M.proj(M.rig.axis_point(gz, T, M.rig.D_LIM))[0].tolist()]
res = {}
for nm, use in (("limbus+T", (1, 1, 0)), ("limbus+N", (1, 0, 1)), ("limbus+T+N", (1, 1, 1))):
    Pp = M.solve_multi(dz, Lt, Ln, D, use); gt, gn, gm, lim = glints(Pp)
    res[nm] = dict(gaze_deg=Pp[0, :2].tolist(), T_xy_mm=Pp[0, 2:4].tolist(), T_mm=(np.r_[Pp[0, 2:4], 0] + dz * M.FW).tolist(), pred=dict(T=gt, N=gn, M=gm, limbus=lim))
gt, gn, gm, lim = glints(np.zeros((1, 4))); res["gauge (gaze 0, T 0)"] = dict(gaze_deg=[0, 0], T_mm=(dz * M.FW).tolist(), pred=dict(T=gt, N=gn, M=gm, limbus=lim))
# the previous Unity LED state (MirrorGlintDemo positions) at gaze 0 / T 0: does the model reproduce Unity's earlier glints?
TO = np.array([19.8, -2.1, -21.4]); a, e = np.radians(45.2), np.radians(1.1); NO = 29 * np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
res["previous Unity LEDs, gaze 0, T 0"] = dict(pred=dict(T=M.proj(M.glint_union(np.zeros((1, 2)), np.zeros((1, 3)), TO))[0].tolist(), N=M.proj(M.glint_union(np.zeros((1, 2)), np.zeros((1, 3)), NO))[0].tolist()))
out = dict(frame="BN_070622 LEFT f531 = RAW part-0 %d" % G531, picture_px="full - 235; Unity (unflipped VirtualCam) x = 1450 - x", dz_mm=dz, plate_D_mm=D_PLATE,
           plate_point_mm=c.tolist(), plate_normal=n.tolist(), LED_temporal=Lt.tolist(), LED_nasal=Ln.tolist(), LED_temporal_image=V.tolist(),
           camera=dict(C0=M.rig.C0.tolist(), FW=M.rig.FW.tolist(), UP=M.rig.UP.tolist(), RT=M.rig.RT.tolist(), F_px=M.rig.F, vfov_deg=float(2 * np.degrees(np.arctan(540 / M.rig.F)))),
           observed=obs, solutions=res)
out["cornea"] = CJ["cornea"] if CJ else dict(Rx=7.89, Ry=7.89, Q=0.0); json.dump(out, open(OUT + ("predict_f531_bn.json" if CJ else "predict_f531.json"), "w"), indent=1)
np.set_printoptions(precision=2, suppress=True)
print("dz", dz, "obs", {k: (round(v["x"], 1), round(v["y"], 1)) for k, v in obs.items()})
for k, v in res.items(): print(k, {kk: np.round(vv, 2) for kk, vv in v.items() if kk != "pred"}, {kk: np.round(vv, 1) for kk, vv in v["pred"].items()})
