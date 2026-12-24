"""Puzzle 6b: what the RIGHT recorder's missing frame slots do to the analysis of record (FINALFIX_RIGHT, s90).
s90 decodes with ffmpeg -ss a (PTS-based: first frame with PTS >= a, then every STEP-th DECODED frame) and assumes CFR:
  time of frame k     t_s90 = a + k STEP / fps            true PTS = PTS[i0 + k STEP]   (i0 = first index with PTS >= a)
  blink-cache lookup  fr = round(t_s90 fps)               true cache index = i0 + k STEP (the calibration pass counts decoded frames)
Per block: the cache-index offset (= missing slots before the window), the time error within the window, and how many frames the
offset mislabels (blink flag at fr != flag at the true index; true blinks kept, open frames dropped).
Inputs (read-only): PUZZLES/p6/pts_summary.json is not enough (gaps listed up to 40), so the PTS list is re-read with ffprobe;
FINALFIX_RIGHT/gradient_gated windows; calibration caches. -> PUZZLES/p6/blink_offset.json"""
import os, glob, json, subprocess, numpy as np
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/"; CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/"
FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX/FINALFIX_RIGHT/gradient_gated/"; MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests/"
OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p6/"; san = lambda s: "".join(c if c.isalnum() else "_" for c in s); res = {}
for fw in sorted(glob.glob(FF + "*_windows.npy")):
    sub = os.path.basename(fw)[:-12]; W = np.load(fw, allow_pickle=True).item(); M = json.load(open(MAN + sub + ".json"))
    R = [r for r in M['recordings'] if r['eye'] == 'RIGHT' and r['blocks']]
    for Rr in R:
        fps = Rr['fps']; STEP = int(round(fps / 5))
        for p in Rr['parts']:
            f = os.path.join(RAW, sub, p['file']); cc = glob.glob(CAL + "calib_" + san(p['file']) + "_*.npz")
            if not cc: continue
            bl = np.load(cc[0])['blink']
            pts = np.sort(np.array([float(x) for x in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", f],
                                                                     capture_output=True, text=True).stdout.split() if x and x != "N/A"]))
            for name, v in W.items():
                b = v['block']
                if b['label_frame'] not in [bb['label_frame'] for bb in Rr['blocks']]: continue
                on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3; v0 = b['label_frame'] / fps + (on - 16 - b['label_s'])
                a = max(v0, p['first_frame'] / fps) - p['first_frame'] / fps
                if a < 0 or a > pts[-1]: continue
                i0 = int(np.searchsorted(pts, a - 1e-6)); k = np.arange(len(v['x'])); idx_true = i0 + k * STEP; ok = idx_true < len(pts)
                fr = np.round((a + k * STEP / fps) * fps).astype(int); terr = (pts[np.minimum(idx_true, len(pts) - 1)] - (a + k * STEP / fps))[ok]
                inb = ok & (fr < len(bl)) & (idx_true < len(bl)); bs, bt = bl[fr[inb]] >= 1, bl[idx_true[inb]] >= 1
                res.setdefault(sub, {})[name] = dict(cache_offset_frames=int(fr[0] - idx_true[0]), offset_ms=round(1000 * (fr[0] - idx_true[0]) / fps, 1),
                    time_err_ms_max=round(1000 * float(np.abs(terr).max()), 1), frames=int(inb.sum()), mislabelled=int((bs != bt).sum()),
                    true_blinks_kept=int((bt & ~bs).sum()), open_frames_dropped=int((bs & ~bt).sum()), true_blinks=int(bt.sum()))
        print(sub, {k_: (v_['offset_ms'], v_['true_blinks_kept'], v_['open_frames_dropped'], v_['true_blinks']) for k_, v_ in res.get(sub, {}).items()}, flush=True)
json.dump(res, open(OUT + "blink_offset.json", "w"), indent=1)
tot = {k: sum(d[k] for s in res.values() for d in s.values()) for k in ('frames', 'mislabelled', 'true_blinks_kept', 'open_frames_dropped', 'true_blinks')}
print("TOTAL", tot)
