"""clipframe.py -- record time x (LabChart s) -> the TASK-CLIP frame the GUI shows for that record frame (2026-12-24).

Why: review queues used clip frame = round((x - labchart_start_s) * fps). For the RIGHT recorder (REC, 60 fps) the
PTS skips a slot every ~240 s, so that is 4-16 frames off the image the record analysed (FINALFIX/RIGHT_EYE_FIX.md).

Exact chain, no timestamp arithmetic on the right eye:
1. record frame -> decoded RAW index: the record windows (s90/s91, lid_s90frames, lid_s90border) decode each part with
   ffmpeg -ss (a - p0) and keep every STEP-th frame; frame k of the window = first_index_at(PTS, a - p0) + k*STEP
   (frametime.py, = s90_final_v2's fr).
2. RAW index -> clip frame: task clips are cut by time and keep every source frame (clip frame j = source frame f0 + j);
   f0 is taken exactly as the GUI's _clipSource takes it (iris_inspect_qt.py, commit 7ca47cb), so the clip frame here
   is the one the GUI decodes AND the one whose calibration slice (blink, fingerprint) the GUI shows with it.
"""
import os, sys, json, numpy as np
A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, A)
import frametime as ft

MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
_man = {}


def manifest(sub):
    if sub not in _man: _man[sub] = json.load(open(os.path.join(MAN, sub + ".json")))
    return _man[sub]


def recording(sub, eye, rec_id=None):
    R = [r for r in manifest(sub)['recordings'] if r['eye'] == eye and (rec_id is None or r['id'] == rec_id)]
    return R[0] if R else None


def record_block(sub, eye, name, label_s, rec_id=None):
    """(R, block) of the manifest whose block has this name and LabChart label time."""
    for R in manifest(sub)['recordings']:
        if R['eye'] != eye or (rec_id is not None and R['id'] != rec_id): continue
        for b in R['blocks']:
            if b['name'] == name and abs(b['label_s'] - label_s) < 1e-3: return R, b
    return None, None


def window_raw_index(sub, R, b, x):
    """Record frame at LabChart time x of block b's s90 window (on-16 .. off+1) -> (part, part-local decoded index).
    Raises if x is not on the window's analysis-frame grid."""
    fps = R['fps']; STEP = int(round(fps / 5))
    on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
    off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on + 20)
    v0, v1 = b['label_frame'] / fps + (on - 16 - b['label_s']), b['label_frame'] / fps + (off + 1 - b['label_s'])
    t = b['label_frame'] / fps + (x - b['label_s'])                      # nominal video time of the record frame
    for p in R['parts']:
        p0 = p['first_frame'] / fps
        a, e = max(v0, p0), min(v1, (p['first_frame'] + p['frames']) / fps)
        if e <= a or not (a - 1e-4 <= t < e - 1e-4): continue
        k = int(round((t - a) * fps / STEP))
        if abs(a + k * STEP / fps - t) > 2e-3: raise ValueError("x=%.4f not on the window grid" % x)
        pts = ft.pts_list(os.path.join(RAW, sub, p['file']), int(p['frames']))
        i0 = ft.first_index_at(pts, float("%.6f" % (a - p0)))
        return p, i0 + k * STEP
    raise ValueError("x=%.4f outside the window" % x)


def clip_source(clip_json, n_clip):
    """Same as iris_inspect_qt.Main._clipSource: [(part file, part frames, first part-local frame, first clip frame, n)]."""
    j = json.load(open(clip_json)); R = recording(j['subject'], j['eye'], j['recording'])
    f0 = int(round(j['video_start_s'] * R['fps'])); out = []
    for part in R['parts']:
        p0 = part['first_frame'] / R['fps']
        if p0 <= j['video_start_s'] < p0 + part['frames'] / R['fps']:
            pts = ft.pts_list(os.path.join(RAW, j['subject'], part['file']), int(part['frames']))
            if ft.has_gaps(pts, R['fps']): f0 = part['first_frame'] + ft.first_index_at(pts, float("%.6f" % (j['video_start_s'] - p0)))
            break
    for part in R['parts']:
        a = max(f0, part['first_frame']); e = min(f0 + n_clip, part['first_frame'] + part['frames'])
        if e > a: out.append((part['file'], int(part['frames']), a - part['first_frame'], a - f0, e - a))
    return out


def clip_frame(src, part_file, raw_idx):
    """Part-local decoded index -> clip frame (None if this clip does not contain it)."""
    for f, _, r0, c0, n in src:
        if f == part_file and r0 <= raw_idx < r0 + n: return c0 + raw_idx - r0
    return None


_nclip = {}


def clip_nframes(mp4):
    if mp4 not in _nclip:
        import cv2
        cap = cv2.VideoCapture(mp4); _nclip[mp4] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    return _nclip[mp4]


def map_x_to_clip(clip, x):
    """clip = dict from the clip sidecar json (+ 'json', 'mp4'); x = record LabChart time (array ok).
    -> (clip frames [int, -1 if not in clip], part file, raw indices)."""
    R, b = record_block(clip['subject'], clip['eye'], clip['task'], clip['labchart_start_s'], clip['recording'])
    if b is None: raise KeyError("no manifest block for %s" % clip['json'])
    src = clip_source(clip['json'], clip_nframes(clip['mp4']))
    out, parts, raws = [], [], []
    for xi in np.atleast_1d(x):
        p, r = window_raw_index(clip['subject'], R, b, float(xi)); c = clip_frame(src, p['file'], r)
        out.append(-1 if c is None else int(c)); parts.append(p['file']); raws.append(int(r))
    return np.array(out), parts, np.array(raws)
