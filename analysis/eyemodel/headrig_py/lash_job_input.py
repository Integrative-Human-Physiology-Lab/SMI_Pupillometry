"""Build the lash_multiframe job input from MEASURED per-frame data (fixed inputs; only lash parameters are free):
eye pose = the recording's limbus calibration (calib npz: limbus_x/y/R full-frame px -> picture px (-235); clip frame i ->
recording frame round(video_start_s * fps) + i, the +-1 frame lag noted in ILLUM_BATCH not corrected), fallback the
step-A pupil; lid contour = GUI ref / detector (step A, lid2 from the event pass when better); reference = BN f531.
usage: lash_job_input.py frames_dir out.json frame,frame,..."""
import sys, json, numpy as np
d, out = sys.argv[1:3]; frames = [int(v) for v in sys.argv[3].split(",")]
CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz"
CLIP = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.json"
z = np.load(CAL, allow_pickle=False); clip = json.load(open(CLIP)); s0 = int(round(clip["video_start_s"] * float(z["fps"])))
def lim(i):
    k = s0 + i
    if k >= len(z["limbus_x"]): return None   # past the end of the calibration (e.g. f1253): step-A pupil fallback
    v = np.array([z["limbus_x"][k] - 235, z["limbus_y"][k], z["limbus_R"][k]]); return v if np.all(np.isfinite(v)) else None
ref = lim(531); F = []; used = []
for i in frames:
    a = np.load(f"{d}/f{i:05d}.npz", allow_pickle=False); lid = a["lid"]; src = str(a["lid_src"])
    try:
        e = np.load(f"{d}/f{i:05d}_ev.npz", allow_pickle=False)
        if str(e["lid2_src"]) == "auto_blink2": lid, src = e["lid2"], "auto_blink2"
    except FileNotFoundError: pass
    L = lim(i); pc = a["pupil_carried"]
    pose = ("calib_limbus", L[0], L[1]) if L is not None else ("pupil_stepA", pc[0], pc[1])
    cx = pose[1]; xs = np.linspace(cx - 1.45 * 391, cx + 1.45 * 391, 40); ys = np.polyval(lid, xs)
    F.append(dict(frame=i, pupilX=float(pose[1]), pupilY=float(pose[2]), lidX=[float(v) for v in xs], lidY=[float(v) for v in ys]))
    used.append(dict(frame=i, phase=str(a["phase"]), eye_pose=pose[0], limbus=None if L is None else [float(v) for v in L], lid=src, blink_label=int(z["blink"][s0 + i]) if s0 + i < len(z["blink"]) else -1))
J = dict(frames=F, refPupilX=float(ref[0]), refPupilY=float(ref[1]), pxPerMm=float(ref[2] / 5.85), seeds=[0])
json.dump(J, open(out, "w")); json.dump(used, open(out.replace(".json", "_inputs_used.json"), "w"), indent=1); print(json.dumps(used, indent=0)[:1500])
