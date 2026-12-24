"""RIGHT_EYE_FIX step 2: every analysis-of-record window (s90/s91 frame selection), both eyes, all subjects, WITHOUT decoding:
s90's cache index fr = round(t fps) vs the decoded index searchsorted(PTS, ss) + k STEP (verified by fingerprint in rf01),
and what the difference does to the blink flags (calib cache) and to the SAM lower-lid lookup (LEFT, by nearest video_time,
tolerance 0.02 s, with s90's nominal t vs the decoded frame's true PTS).
-> FINALFIX/RIGHT_EYE_FIX/survey.json, survey.txt"""
import sys, os, json, glob, numpy as np
A = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis"; sys.path.insert(0, A)
import frametime as ft
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
OUT = "D:/Komisaruk_Lab/Iris Study/FINALFIX/RIGHT_EYE_FIX"; SAMD = "D:/Komisaruk_Lab/Iris Study/SAM"
LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']
san = lambda s: "".join(c if c.isalnum() else "_" for c in s)
SUBS = ["BN_070622", "BN_071622", "CL_06012022", "DB_070922", "KC_070222", "LU_070622", "ML_070222", "NS_071322", "WT_05182022"]
res = []; L = []
for sub in SUBS:
    M = json.load(open(os.path.join(MAN, sub + ".json")))
    for R in M['recordings']:
        if R['eye'] not in ("LEFT", "RIGHT") or not R['blocks']: continue
        fps = R['fps']; STEP = int(round(fps / 5)); EYE = R['eye']
        vts = []
        for f in glob.glob(SAMD + "/%s/%s_%s/*.sam.npz" % (sub, EYE, R['id'])):
            z = np.load(f, allow_pickle=True); vts.append(z['video_time'])
        for b in R['blocks']:
            if b['name'] not in LABELS or not b['on_video']: continue
            on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
            off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on + 20)
            v0, v1 = b['label_frame'] / fps + (on - 16 - b['label_s']), b['label_frame'] / fps + (off + 1 - b['label_s'])
            for p in R['parts']:
                a, e = max(v0, p['first_frame'] / fps), min(v1, (p['first_frame'] + p['frames']) / fps)
                if e <= a: continue
                f = os.path.join(RAW, sub, p['file']); pts = ft.pts_list(f, p['frames'])
                cc = glob.glob(A + "/_cache/calib_" + san(p['file']) + "_*.npz"); bl = np.load(cc[0])['blink'] if cc else None
                ss = float("%.6f" % (a - p['first_frame'] / fps)); dur = float("%.6f" % (e - a))
                i0 = ft.first_index_at(pts, ss); iend = ft.first_index_at(pts, ss + dur)        # ffmpeg -t: frames with PTS < ss+dur
                n = len(range(i0, iend, STEP)); K = np.arange(n)
                t = a + K * STEP / fps; fr = np.round((t - p['first_frame'] / fps) * fps).astype(int); idx = i0 + K * STEP
                tt = p['first_frame'] / fps + pts[np.minimum(idx, len(pts) - 1)]                    # true PTS (joined time)
                row = dict(sub=sub, eye=EYE, block=b['name'], part=p['part'], file=p['file'], ss=ss, n=n,
                           offset_first=int(idx[0] - fr[0]), offset_last=int(idx[-1] - fr[-1]), t_err_ms_max=round(1000 * float(np.abs(tt - t).max()), 1),
                           half_frame=bool(abs((ss * fps) % 1 - 0.5) < 0.01))
                if bl is not None:
                    ok = (fr < len(bl)) & (idx < len(bl)); bs, bt = bl[fr[ok]] >= 1, bl[idx[ok]] >= 1
                    row.update(blink_s90=int(bs.sum()), blink_true=int(bt.sum()), kept=int((bt & ~bs).sum()), dropped=int((bs & ~bt).sum()))
                if vts and EYE == "LEFT":
                    def look(tq):
                        for vt in vts:
                            if np.isfinite(vt).any() and vt[0] - 0.02 <= tq <= vt[-1] + 0.02:
                                i = int(np.argmin(np.abs(vt - tq))); return (id(vt), i) if abs(vt[i] - tq) <= 0.02 else None
                        return None
                    A1 = [look(x) for x in t]; A2 = [look(x) for x in tt]
                    row.update(sam_diff=int(sum(1 for u, v in zip(A1, A2) if u != v)), sam_none_s90=int(sum(u is None for u in A1)), sam_none_true=int(sum(v is None for v in A2)))
                res.append(row)
                L.append("%-12s %-5s %-11s p%d ss %9.4f n %4d off %3d..%3d terr %5.1f ms half %d | blink s90 %s true %s kept %s dropped %s | sam diff %s" % (
                    sub, EYE, b['name'], p['part'], ss, n, row['offset_first'], row['offset_last'], row['t_err_ms_max'], row['half_frame'],
                    row.get('blink_s90'), row.get('blink_true'), row.get('kept'), row.get('dropped'), row.get('sam_diff')))
                print(L[-1], flush=True)
for EYE in ("LEFT", "RIGHT"):
    rr = [r for r in res if r['eye'] == EYE]
    s = {k: sum(r.get(k, 0) for r in rr) for k in ('n', 'blink_s90', 'blink_true', 'kept', 'dropped', 'sam_diff')}
    s['windows'] = len(rr); s['windows_offset'] = sum(r['offset_first'] != 0 or r['offset_last'] != 0 for r in rr)
    s['subjects_offset'] = sorted(set(r['sub'] for r in rr if r['offset_first'] != 0 or r['offset_last'] != 0))
    L.append("TOTAL %s %s" % (EYE, s)); print(L[-1])
json.dump(res, open(OUT + "/survey.json", "w"), indent=1); open(OUT + "/survey.txt", "w").write("\n".join(L) + "\n")
