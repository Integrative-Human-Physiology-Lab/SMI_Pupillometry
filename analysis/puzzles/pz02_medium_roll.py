"""Puzzles 2 + 3: does the medium glint (the temporal LED's image in the hot-mirror plate, HOT_MIRROR / RIG_REFIT medium.py) tell
whether the per-wearing 'image roll' is a SENSOR twist or an LED-RING twist?

Physics. RIG_REFIT models the roll as an image rotation about the principal point. That is exactly the same as rotating the WHOLE
world (eye, LEDs AND plate) about the camera axis with an unrotated image. Hypotheses:
  A  (f = 0)  the sensor/lens twists (DE20001763U1 focus by sensor movement): LEDs, plate and eye are as in RIG_REFIT -> the
              medium glint = glint of reflect(L_t; plate), image rotated by the roll (= medium.py).
  B  (f = 1)  the LED ring twists about the camera axis while the camera and the plate stay together: the direct glints are
              unchanged (same as A), but the plate is NOT rotated with the world, i.e. in A's frame the plate is rotated by -beta
              (beta = the world rotation equivalent to the image roll; its sign is found numerically below).
  f = -1      the same magnitude with the other sign (unphysical: a check that f = 1 is not winning by chance).
Poses (gaze, T, per recording m, roll, dz(t)) come from RIG_REFIT parts/L_shared.json and are solved ONCE per recording from the
limbus + one main glint (both directions, medium.py's rule); the medium glint never enters a pose. D (lens-to-plate) and r (temporal
LED distance from the globe centre, along the shared-fit direction) are ONE value for all recordings (scanned), the hypotheses
differ only in f. RIG_REFIT data only (read-only). usage: python pz02_medium_roll.py -> PUZZLES/p2/medium_roll.json"""
import sys, os, json, numpy as np
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import fit as F, rrmodel as M, medium as MD
OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p2/"; os.makedirs(OUT, exist_ok=True)
AX = F.FWU; C0 = M.rig.C0
def rot_axis(v, deg):
    """rotate vector(s) v about the camera axis (direction AX through C0; v relative to C0) by deg (Rodrigues)"""
    a = np.radians(deg); k = AX; v = np.asarray(v, float)
    return v * np.cos(a) + np.cross(k, v) * np.sin(a) + np.outer(v @ k, k).reshape(v.shape) * (1 - np.cos(a))
def roll_sign():
    """world rotation beta (about the camera axis) that reproduces an image roll of +1 deg: +1 or -1"""
    P = C0 + 60 * AX + np.array([[5.0, 3.0, 0.0], [-4.0, 2.0, 1.0], [2.0, -6.0, 0.5]])
    M.ROLL = 1.0; a = M.proj(P); M.ROLL = 0.0
    out = {}
    for s in (1, -1): out[s] = np.abs(M.proj(C0 + rot_axis(P - C0, s * 1.0)) - a).max()
    return min(out, key=out.get), out
SGN, chk = roll_sign(); print("world rotation = %+d x image roll (residual %s px)" % (SGN, {k: round(v, 4) for k, v in chk.items()}), flush=True)
S, (Lt0, Ln0), POSES = F.full_state("L"); u = Lt0 / np.linalg.norm(Lt0)
DS = (8, 12, 16, 20, 24, 28, 32, 40); RS = (24, 28, 31, 33, 36, 40, 50)
if os.environ.get('FAST'): DS = (12, 16, 20, 24, 28, 32); RS = (26, 28, 31, 33, 36)
rec = {}
for rid in S["rids"]:
    if not os.path.exists(F.OUT + "glints/%s_med.npz" % rid): continue
    D = MD.med_data(rid)
    if len(D["g"]) < 20: continue
    pose = POSES[rid]; M.MAG = pose["m"]; M.ROLL = pose.get("roll", 0.0)
    dz = F.dz_frames(rid, D, pose["dz"]); en, et, Pa, Pb = M.cross(dz, Lt0, Ln0, D)
    rec[rid] = dict(D=D, dz=dz, P=(Pa, Pb), m=pose["m"], roll=pose.get("roll", 0.0)); M.MAG = 1.0; M.ROLL = 0.0
    print(rid, len(D["g"]), "frames, roll %.2f" % rec[rid]["roll"], flush=True)
def miss(rid, Dp, r, f):
    d = rec[rid]; c, n = MD.plate("L", Dp); n = rot_axis(n, -f * SGN * d["roll"]); V = MD.reflect(r * u, c, n)
    M.MAG = d["m"]; M.ROLL = d["roll"]; M.BR.clear(); e = []
    try:
        for P in d["P"]:
            gz = P[:, :2]; T = np.c_[P[:, 2:4], np.zeros(len(P))] + d["dz"].reshape(-1, 1) * M.FW[None]; e.append(M.proj(M.glint_union(gz, T, V)) - d["D"]["GM"])
    finally: M.MAG = 1.0; M.ROLL = 0.0
    e = np.vstack(e); return float(np.median(np.linalg.norm(e, axis=1))), np.median(e, 0)
res = {}
FS = [float(v) for v in os.environ.get('FS', '0,1,-1').split(',')]
for f in FS:
    grid = []
    for Dp in DS:
        for r in RS:
            per = {rid: miss(rid, Dp, r, f)[0] for rid in rec}; grid.append(dict(D=Dp, r=r, median_of_medians=float(np.median(list(per.values()))), per=per))
    best = min(grid, key=lambda g: g["median_of_medians"]); bn = min(grid, key=lambda g: g["per"].get("BN_070622_L", 1e9))
    vec = {rid: miss(rid, best["D"], best["r"], f)[1].round(1).tolist() for rid in rec}
    res["f=%+.2f" % f] = dict(best=best, best_for_BN=dict(D=bn["D"], r=bn["r"], per=bn["per"]), median_miss_vector_at_best=vec, grid=grid)
    print("f=%+.2f best D %d r %d: median %.1f px; per %s" % (f, best["D"], best["r"], best["median_of_medians"], {k: round(v, 1) for k, v in best["per"].items()}), flush=True)
    print("      at BN's best cell D %d r %d: %s" % (bn["D"], bn["r"], {k: round(v, 1) for k, v in bn["per"].items()}), flush=True)
res["roll"] = {rid: rec[rid]["roll"] for rid in rec}; res["world_rotation_sign"] = SGN
json.dump(res, open(OUT + "medium_roll%s.json" % os.environ.get("TAG", ""), "w"), indent=1)
