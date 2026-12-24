"""Build the GUI lid-review queue from s90border (corrected two-line lid border, all analysis frames). v2, 2026-12-24.
Same items, priorities, ids and fields as v1 (LID_COVARIATE/review_queue/build_queue.py, kept as
queue_v1_preframefix.json); only 'frame' changes: v1 used round((x - labchart_start_s) * fps), which on the RIGHT
recorder is 4-16 frames off the image s90border measured (PTS gaps, FINALFIX/RIGHT_EYE_FIX.md). v2 maps each record
frame through its decoded raw index to the clip frame the GUI shows (clipframe.py). 'frame_v1' keeps the old number.
A frame is queued if its border is doubtful: relocated by the temporal check, not measured (eye not closed), or the
pupil outline is partly under the lid (occl > 0.02). Frames whose pupil the analysis rejected are skipped. Priority 1 =
onset windows (-4..+8 s around the stimulus) of the claimed effects; 2 = other onset windows; 3 = everything else.
usage: python build_lid_queue.py  -> D:/Komisaruk_Lab/Iris Study/LID_COVARIATE/review_queue/queue.json"""
import os, sys, glob, json, numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clipframe as cf
ROOT = "D:/Komisaruk_Lab/Iris Study"; OUT = ROOT + "/LID_COVARIATE/review_queue/queue.json"
CLAIMED = ["R Nipple", "L Nipple", "L Scratch", "Deep Breath"]
clips = [dict(json.load(open(j)), json=j, mp4=j[:-5] + ".mp4") for j in glob.glob(ROOT + "/TASK_CLIPS/*/*.json")]
items = []; miss = 0; outside = 0
for f in sorted(glob.glob(ROOT + "/LID_COVARIATE/s90border/*.npy")):
    sub, eye = os.path.basename(f)[:-4].rsplit("_", 1); B = np.load(f, allow_pickle=True).item()
    for cond, v in B.items():
        M = {k: v["M"][:, i] for i, k in enumerate(v["cols"])}; x = v["x"]
        C = [c for c in clips if c["subject"] == sub and c["eye"] == eye and c["task"] == cond
             and c["labchart_start_s"] <= np.nanmedian(x) <= c["labchart_end_s"]]
        if not C: miss += 1; continue
        c = C[0]; on = c["labchart_start_s"] + (c["stim_on_clip_s"] if c["stim_on_clip_s"] is not None else 3.0)
        sel = [i for i in range(len(x)) if not (M["pupil_rejected"][i] == 1 or M["closed"][i] == 1)]
        if not sel: continue
        fr2, _, raw = cf.map_x_to_clip(c, x[sel]); fr2 = dict(zip(sel, fr2)); raw = dict(zip(sel, raw))
        for i in sel:
            why = []
            if M["relocated"][i] == 1: why.append("relocated")
            if M["border_meas"][i] != 1: why.append("border not measured")
            if np.isfinite(M["occl"][i]) and M["occl"][i] > 0.02: why.append("pupil %.0f%% under lid" % (100 * M["occl"][i]))
            if not why: continue
            if fr2[i] < 0: outside += 1; continue
            t = x[i] - on; inwin = -4 <= t <= 8
            pr = 1 if (inwin and cond in CLAIMED) else (2 if inwin else 3)
            items.append(dict(priority=pr, subject=sub, eye=eye, task=cond, clip=c["mp4"], frame=int(fr2[i]),
                              frame_v1=int(round((x[i] - c["labchart_start_s"]) * c["fps"])), raw_index=int(raw[i]),
                              x_labchart=round(float(x[i]), 4), t_from_onset=round(float(t), 2),
                              why=", ".join(why), border=[float(M["ba"][i]), float(M["bb"][i]), float(M["bc"][i])],
                              pupil=[float(M["cx"][i]), float(M["cy"][i]), float(M["Rr"][i])]))
items.sort(key=lambda d: (d["priority"], d["subject"], d["eye"], d["task"], d["frame_v1"]))   # v1 order
# ids = the v1 ids of the same items (v1 also listed 20 frames that lie BEFORE/AFTER their clip, frame < 0 or >= n: the
# GUI could not show them; they are dropped here, so ids have gaps but never change meaning)
V1 = os.path.join(os.path.dirname(OUT), "queue_v1_preframefix.json")
key = lambda d: (d["subject"], d["eye"], d["task"], d["frame_v1"] if "frame_v1" in d else d["frame"])
v1id = {key(d): d["id"] for d in json.load(open(V1))["items"]} if os.path.exists(V1) else {}
for k, d in enumerate(items): d["id"] = v1id.get(key(d), 100000 + k)
json.dump(dict(built_from="LID_COVARIATE/s90border", version=2,
               frame_rule="clip frame the GUI shows = decoded raw index of the record frame (frametime PTS) - clip start "
                          "(GUI _clipSource); frame_v1 = old round((x - labchart_start_s) * fps)",
               n=len(items), items=items), open(OUT, "w"), indent=0)
d = np.array([it["frame"] - it["frame_v1"] for it in items]); e = np.array([it["eye"] for it in items])
print("queue items", len(items), "| by priority", dict(Counter(it["priority"] for it in items)), "| blocks without a clip", miss,
      "| frames outside clip", outside)
for E in ("LEFT", "RIGHT"):
    print(E, "frame - frame_v1:", dict(sorted(Counter(d[e == E].tolist()).items())))
