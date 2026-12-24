"""Puzzle 6 (recorder timing): every video packet's PTS (ffprobe, no decode) for every RAW video of the study. Per file: fps,
frame count, duration, the PTS gaps (missing frame slots: dt > 1.5 / fps) with their positions, and the index-vs-time error
index / fps - PTS at the end and at its worst. RAW read-only. usage: python pz06_pts.py -> PUZZLES/p6/pts_summary.json"""
import os, glob, json, subprocess, numpy as np
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p6/"; os.makedirs(OUT, exist_ok=True)
res = {}
for f in sorted(glob.glob(RAW + "*/*.mp4")):
    rel = f[len(RAW):].replace("\\", "/")
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", f], capture_output=True, text=True).stdout
    t = np.sort(np.array([float(x) for x in o.split() if x and x != "N/A"]))
    if len(t) < 10: continue
    dt = np.diff(t); fps = round(1 / np.median(dt)); slot = 1 / fps; gaps = np.where(dt > 1.5 * slot)[0]
    missing = np.round(dt[gaps] / slot).astype(int) - 1; err = np.arange(len(t)) * slot - t   # index-based time minus true (PTS) time
    res[rel] = dict(fps=fps, n=len(t), dur=float(t[-1] + slot), n_gaps=int(len(gaps)), missing_slots=int(missing.sum()),
                    gaps=[dict(frame=int(i + 1), pts=round(float(t[i + 1]), 3), missing=int(m)) for i, m in zip(gaps[:40], missing[:40])],
                    index_err_end_ms=round(1000 * float(err[-1]), 1), index_err_min_ms=round(1000 * float(err.min()), 1), dup_or_back=int((dt < 0.5 * slot).sum()))
    print(rel, fps, len(t), "gaps", len(gaps), "missing", int(missing.sum()), "err end %.0f ms" % (1000 * err[-1]), flush=True)
json.dump(res, open(OUT + "pts_summary.json", "w"), indent=1)
