"""Focused GUI review queue for the NIPPLE conditions, before the pre-specified shape re-analysis (2026-12-24).
(WORKING/PRESPEC_SHAPE_REANALYSIS_DRAFT.md: primary = L Nipple and R Nipple onset, left eye; right eye secondary.)

Per subject x eye x {L Nipple, R Nipple} task clip (TASK_CLIPS/<subject>/):
- 'onset grid': the record frame nearest to every 0.5 s from -4 to +8 s around the stimulus onset as the record defines
  it (on = stim_on_s, else label_s + 3; the s90 window convention); 25 frames, kept even if the record excluded them
  (blink / no pupil), so the blink exclusion is checked too;
- 'largest deviation': the 5 record frames (>= 1 s apart) whose outline deviates most in SHAPE from the clip's baseline.
  Shape = harmonics k = 2, 3 of the record's gradient profile R(theta) (primary edge), fitted per frame on its valid
  angles (>= 60 % of 360), scaled to the baseline mean radius (size-normalised, k = 0/1 = size/centre removed);
  baseline = the record's rest band on-15 .. on-4 s; deviation = |coefficients - baseline mean| in px.
Record = the corrected FINALFIX2: FINALFIX2v2_LEFT (left), FINALFIX2_RIGHT (right), gradient.
Clip frame = the frame the GUI shows for that record frame (clipframe.py: decoded raw index -> GUI _clipSource).
Priority 1 = left eye, 2 = right eye. Ids are 'N0000'.. strings (no clash with the lid queue's integer ids in the shared
GUI_RECORDS/_review_queue/progress.json).
GUI fields: 'border' (lid prefill, the GUI requires it) = s90border's lid at the same frame when measured, otherwise a
flat line 1.6 radii above the pupil centre (hides nothing); 'pupil' = [cx, cy, mean R]. The GUI has no pupil-outline
prefill, so the record's ellipse is stored as 'record_ellipse' [cx, cy, full width, full height, angle deg] (cv2) for
reference only.
usage: python build_nipple_queue.py  -> D:/Komisaruk_Lab/Iris Study/REVIEW_NIPPLE/queue.json"""
import os, sys, glob, json, numpy as np, cv2
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clipframe as cf
ROOT = "D:/Komisaruk_Lab/Iris Study"; OUTD = ROOT + "/REVIEW_NIPPLE"
REC = {"LEFT": ROOT + "/FINALFIX/FINALFIX2v2_LEFT", "RIGHT": ROOT + "/FINALFIX/FINALFIX2_RIGHT"}
TASKS = ["L Nipple", "R Nipple"]; GRID = np.arange(-4, 8.001, 0.5); NDEV = 5; MINVALID = 0.6
TH = np.deg2rad(np.arange(360)); K = [2, 3]
DES = np.column_stack([np.ones(360), np.cos(TH), np.sin(TH)] + [f(k * TH) for k in K for f in (np.cos, np.sin)])


def shape_coef(r):
    """k = 2, 3 cos/sin coefficients relative to the mean radius (dimensionless), None if < 60 % valid angles."""
    m = np.isfinite(r)
    if m.mean() < MINVALID: return None
    c, *_ = np.linalg.lstsq(DES[m], r[m], rcond=None)
    return c[3:] / c[0], c[0]


clips = [dict(json.load(open(j)), json=j, mp4=j[:-5] + ".mp4") for j in glob.glob(ROOT + "/TASK_CLIPS/*/*.json")]
items = []; log = []
for eye in ("LEFT", "RIGHT"):
    for f in sorted(glob.glob(REC[eye] + "/gradient/*_windows.npy")):
        sub = os.path.basename(f)[:-len("_windows.npy")]; Wd = np.load(f, allow_pickle=True).item()
        bf = ROOT + "/LID_COVARIATE/s90border/%s_%s.npy" % (sub, eye)
        Bd = np.load(bf, allow_pickle=True).item() if os.path.exists(bf) else {}
        df = REC[eye] + "/_diag/%s_diag.npy" % sub
        Dg = np.load(df, allow_pickle=True).item() if os.path.exists(df) else {}
        for task in TASKS:
            if task not in Wd: log.append("%s %s %s: not in record" % (sub, eye, task)); continue
            w = Wd[task]; b = w["block"]; x = w["x"]; Rp = w["R"]; Cc = w["C"]
            on = b["stim_on_s"] if b["stim_on_s"] is not None else b["label_s"] + 3
            C = [c for c in clips if c["subject"] == sub and c["eye"] == eye and c["task"] == task and abs(c["labchart_start_s"] - b["label_s"]) < 1e-3]
            if not C: log.append("%s %s %s: no task clip" % (sub, eye, task)); continue
            c = C[0]
            on_clip = c["labchart_start_s"] + (c["stim_on_clip_s"] if c["stim_on_clip_s"] is not None else 3.0)
            assert abs(on_clip - on) < 1e-3, (sub, eye, task, on, on_clip)
            fr, _, raw = cf.map_x_to_clip(c, x)
            # lid prefill from s90border at the same frames
            bord = None
            if task in Bd and len(Bd[task]["x"]) == len(x) and np.allclose(Bd[task]["x"], x, atol=1e-3):
                v = Bd[task]; bord = {k: v["M"][:, i] for i, k in enumerate(v["cols"])}
            blink = Dg[task]["isb_v2"] if task in Dg and len(Dg[task]["isb_v2"]) == len(x) else None
            # shape deviation from the clip's baseline
            S = [shape_coef(Rp[i]) for i in range(len(x))]
            base = [i for i in range(len(x)) if S[i] is not None and on - 15 <= x[i] <= on - 4]
            dev = np.full(len(x), np.nan)
            if len(base) >= 5:
                r0 = np.mean([S[i][1] for i in base]); cb = np.mean([S[i][0] for i in base], axis=0)
                for i in range(len(x)):
                    if S[i] is not None: dev[i] = r0 * np.linalg.norm(S[i][0] - cb)
            else: log.append("%s %s %s: only %d baseline frames, no deviation items" % (sub, eye, task, len(base)))
            pick = {}
            for t in GRID:
                i = int(np.argmin(np.abs(x - on - t)))
                if abs(x[i] - on - t) <= 0.11: pick.setdefault(i, []).append("onset grid")
            dsel = []
            for i in np.argsort(-np.nan_to_num(dev, nan=-1)):
                if not np.isfinite(dev[i]) or len(dsel) == NDEV: break
                if all(abs(x[i] - x[j]) >= 1.0 for j in dsel): dsel.append(i)
            for r_, i in enumerate(dsel): pick.setdefault(int(i), []).append("largest deviation #%d (%.1f px)" % (r_ + 1, dev[i]))
            for i, why in pick.items():
                if fr[i] < 0: log.append("%s %s %s x=%.2f outside clip" % (sub, eye, task, x[i])); continue
                cx, cy = float(Cc[i][0]), float(Cc[i][1]); rr = Rp[i]; meas = np.isfinite(rr).any() and np.isfinite(cx)
                ell = None
                if meas and np.isfinite(rr).sum() >= 20:
                    m = np.isfinite(rr); P = np.column_stack([cx + rr[m] * np.cos(TH[m]), cy + rr[m] * np.sin(TH[m])]).astype(np.float32)
                    (ex, ey), (ew, eh), ea = cv2.fitEllipse(P); ell = [round(ex, 1), round(ey, 1), round(ew, 1), round(eh, 1), round(ea, 1)]
                if bord is not None and np.isfinite(bord["cx"][i]): pc, pcy, pR = float(bord["cx"][i]), float(bord["cy"][i]), float(bord["Rr"][i])
                else: pc, pcy, pR = (cx, cy, float(np.nanmean(rr))) if meas else (960.0, 540.0, 200.0)
                if bord is not None and bord["border_meas"][i] == 1 and np.all(np.isfinite([bord[k][i] for k in ("ba", "bb", "bc")])):
                    border = [float(bord["ba"][i]), float(bord["bb"][i]), float(bord["bc"][i])]; lid = "s90border (measured)"
                else: border = [0.0, 0.0, pcy - 1.6 * pR]; lid = "none: flat line above the pupil"
                status = "measured" if meas else ("blink-excluded" if blink is not None and blink[i] else "not measured (blink or no pupil)")
                items.append(dict(priority=1 if eye == "LEFT" else 2, subject=sub, eye=eye, task=task, clip=c["mp4"].replace("\\", "/"),
                                  frame=int(fr[i]), raw_index=int(raw[i]), x_labchart=round(float(x[i]), 4),
                                  t_from_onset=round(float(x[i] - on), 2), why=" + ".join(why), record_status=status,
                                  shape_dev_px=None if not np.isfinite(dev[i]) else round(float(dev[i]), 2),
                                  record_ellipse=ell, border=border, lid_prefill=lid, pupil=[pc, pcy, pR]))
items.sort(key=lambda d: (d["priority"], d["subject"], d["task"], d["frame"]))
for k, d in enumerate(items): d["id"] = "N%04d" % k
os.makedirs(OUTD, exist_ok=True)
json.dump(dict(built_from="FINALFIX2v2_LEFT + FINALFIX2_RIGHT (gradient), TASK_CLIPS, s90border (lid prefill)",
               what="nipple-condition review before the pre-specified shape re-analysis; build_nipple_queue.py",
               n=len(items), items=items), open(OUTD + "/queue.json", "w"), indent=0)
print("items", len(items), "| by priority", dict(Counter(d["priority"] for d in items)),
      "| clips", len({d["clip"] for d in items}), "| by why", dict(Counter("grid" if "grid" in d["why"] else "dev" for d in items)),
      "| both", sum("grid" in d["why"] and "deviation" in d["why"] for d in items))
print("record status", dict(Counter(d["record_status"] for d in items)), "| lid prefill", dict(Counter(d["lid_prefill"] for d in items)))
for E in ("LEFT", "RIGHT"):
    print(E, "clips per task", dict(Counter(d["task"] for d in items if d["eye"] == E and "grid" in d["why"] and abs(d["t_from_onset"]) < 0.11)))
for l in log: print("  note:", l)
