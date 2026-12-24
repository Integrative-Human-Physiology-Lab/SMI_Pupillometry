"""Puzzle 6c: are the RIGHT recorder's PTS gaps lost IMAGES or only timestamp jumps?
Physics: the later gaps recur every ~240 s = 1 slot in 14 400 frames = 69 ppm, the REC recorder's known +73 ppm clock error vs
LabChart. If the recorder's clock runs ahead and it skips a timestamp, the image sequence is continuous: the frame-to-frame change
across the gap equals its neighbours'. If an image was dropped, the change across the gap is that of 2 (or n+1) frame intervals:
with moving content (eye micro-motion, ~always present) the mean |dI| scales ~ with the interval.
Test: for every gap of 3 long REC files, decode 24 frames around it (ffmpeg -ss to 0.3 s before, sequential), compute the mean |dI| in
the eye region for each consecutive pair; ratio = |dI| across the gap / median of the 10 neighbouring pairs. Control: the same at
random non-gap positions. Also frame 0 -> 1 (the start gap). -> PUZZLES/p6/gap_frames.json"""
import os, json, subprocess, numpy as np
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p6/"; S = json.load(open(OUT + "pts_summary.json"))
def frames(f, t0, n=24):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.4f" % max(t0, 0), "-i", f, "-frames:v", str(n), "-vf", "showinfo", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True)
    pts = [float(l.split("pts_time:")[1].split()[0]) for l in raw.stderr.decode(errors="ignore").splitlines() if "pts_time:" in l]
    A = np.frombuffer(raw.stdout, np.uint8); A = A[:len(A) // (1080 * 1920) * 1080 * 1920].reshape(-1, 1080, 1920)
    return A[:, 200:900, 500:1450].astype(np.float32), np.array(pts[:len(A)]) + max(t0, 0) * 0
rng = np.random.default_rng(2); res = {}
for rel in ["BN_071622/BN_071622_REC_0001.mp4", "ML_070222/RIGHT_ML_070222_REC_0002.mp4", "NS_071322/RIGHT_NS_071322REC_0001.mp4"]:
    f = RAW + rel; g = [x for x in S[rel]["gaps"] if x["frame"] > 2]; out = dict(gaps=[], control=[])
    for kind, times in (("gaps", [x["pts"] for x in g]), ("control", list(rng.uniform(60, S[rel]["dur"] - 60, 10)))):
        for tg in times:
            A, pts = frames(f, tg - 0.3)
            if len(A) < 20: continue
            d = np.array([np.mean(np.abs(A[i + 1] - A[i])) for i in range(len(A) - 1)]); dt = np.diff(pts) if len(pts) == len(A) else np.full(len(d), np.nan)
            j = int(np.argmax(dt)) if kind == "gaps" and np.isfinite(dt).all() else len(d) // 2
            nb = np.r_[d[max(0, j - 5):j], d[j + 1:j + 6]]
            out[kind].append(dict(t=round(tg, 2), dt_ms=round(1000 * float(dt[j]), 1) if np.isfinite(dt[j]) else None, ratio=round(float(d[j] / np.median(nb)), 3)))
    A, pts = frames(f, 0.0, 8); d = [float(np.mean(np.abs(A[i + 1] - A[i]))) for i in range(len(A) - 1)]
    out["start"] = dict(dI=[round(v, 3) for v in d], ratio_0_1=round(d[0] / np.median(d[1:]), 3))
    out["median_ratio_gaps"] = float(np.median([x["ratio"] for x in out["gaps"]])); out["median_ratio_control"] = float(np.median([x["ratio"] for x in out["control"]]))
    res[rel] = out; print(rel, "gap ratio median %.2f (n %d) | control %.2f | start 0->1 ratio %.2f" % (out["median_ratio_gaps"], len(out["gaps"]), out["median_ratio_control"], out["start"]["ratio_0_1"]),
                          [x["ratio"] for x in out["gaps"]], flush=True)
json.dump(res, open(OUT + "gap_frames.json", "w"), indent=1)
