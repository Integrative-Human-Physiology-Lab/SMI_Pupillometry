"""Lash-job input for seeded (3D-triangulated) lashes: frames' pose from the limbus calibration, lid = the two-line BORDER
(blink_lids2 f*_lidBorder.npy), seed lashes from strands3 (BN_seed_lashes.json). usage: seed_job_input.py frames_dir seeds.json out.json frames"""
import sys, json, numpy as np
d, sj, out = sys.argv[1:4]; FR = [int(v) for v in sys.argv[4].split(",")]
CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz"
CLIP = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.json"
z = np.load(CAL, allow_pickle=False); clip = json.load(open(CLIP)); s0 = int(round(clip["video_start_s"] * float(z["fps"])))
def lim(i):
    k = s0 + i; v = np.array([z["limbus_x"][k] - 235, z["limbus_y"][k], z["limbus_R"][k]]); return v if np.all(np.isfinite(v)) else None
ref = lim(531); F = []
for i in FR:
    a = np.load(f"{d}/f{i:05d}.npz", allow_pickle=False); L = lim(i); pc = a["pupil_carried"]; cx, cy = (L[0], L[1]) if L is not None else (pc[0], pc[1])
    c = np.load(f"{d}/f{i:05d}_lidBorder.npy"); xs = np.linspace(cx - 1.45 * 391, cx + 1.45 * 391, 40)
    F.append(dict(frame=i, pupilX=float(cx), pupilY=float(cy), lidX=[float(v) for v in xs], lidY=[float(v) for v in np.polyval(c, xs)]))
S = [q for q in json.load(open(sj)) if q["frame"] in FR]
J = dict(frames=F, refPupilX=float(ref[0]), refPupilY=float(ref[1]), pxPerMm=float(ref[2] / 5.85), seeds=[0], seedLashes=S, width=726, height=540, focusMm=70, reflections=True)
json.dump(J, open(out, "w")); print({i: sum(q["frame"] == i for q in S) for i in FR}, "seed lashes")
