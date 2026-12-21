"""
lash_batch.py -- run lash_matcher on one steady open-eye frame per subject and eye, then build the contact sheet
and lash_params_all.json.

Frames: LEFT eye = a task clip in TASK_CLIPS/<subject>/ (Cloner, nasal = image right); RIGHT eye = the raw REC video
(nasal = image left). Videos are read SEQUENTIALLY with cv2 (never seek: seeking is unreliable on these files).
Frame choice: Pupil Labs Detector2D on 0.25x frames (kept warm on every frame); candidates = confidence >= 0.9 with
a stable pupil over +-2 sampled frames; among them the sharpest upper-lid region (Laplacian variance) wins.
Limbus radius: own radial-edge estimate on the chosen frame, cross-checked against the calibrated limbus
(_cache/calib_*.npz median) and replaced by it when they disagree by > 12 % and the calibrated value is plausible.
Targets with a traced lid_line (BN f531, ML f324 in UNITY_HEAD_SPIKE) are used as they are.

Usage: python lash_batch.py <out_dir>   (also: python lash_matcher.py --batch <out_dir>)
"""
import os, sys, json, glob, numpy as np, cv2
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CLIPS = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS"
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
CACHE = os.path.join(HERE, "..", "_cache")
SPIKE = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE"

# (subject, eye, video, start_frame, n_frames, calib glob)
JOBS = [
    ("BN_070622", "LEFT", CLIPS + "/BN_070622/BN_070622_LEFT_V0215_20780207_165810_02_Slow_Breathing.mp4", 0, 900, "calib_LEFT_BN_070622V0215_20780207_165810_mp4*"),
    ("CL_06012022", "LEFT", CLIPS + "/CL_06012022/CL_06012022_LEFT_V0215_20780203_171829_01_Start_Baseline.mp4", 0, 900, "calib_LEFT_CL_060122_V0215_20780203_171829_1_mp4*"),
    ("DB_070922", "LEFT", CLIPS + "/DB_070922/DB_070922_LEFT_V0215_20780210_132450_03_R_Pupil.mp4", 0, 900, "calib_LEFT_DB_070922*"),
    ("KC_070222", "LEFT", CLIPS + "/KC_070222/KC_070222_LEFT_V0215_20780203_171243_02_R_Pupil.mp4", 0, 900, "calib_LEFT_KC_070222_V0215_20780203_171243_1_mp4*"),
    ("LU_070622", "LEFT", CLIPS + "/LU_070622/LU_070622_LEFT_V0215_20780207_180140_03_R_Pupil.mp4", 0, 900, "calib_LEFT_LU_070622*"),
    ("ML_070222", "LEFT", CLIPS + "/ML_070222/ML_070222_LEFT_V0215_20780203_152953_02_R_Pupil.mp4", 0, 900, "calib_LEFT_ML_070222_V0215_20780203_152953_2_mp4*"),
    ("NS_071322", "LEFT", CLIPS + "/NS_071322/NS_071322_LEFT_V0215_20780214_132635_03_R_Pupil.mp4", 0, 900, "calib_LEFT_NS_071322_V0215_20780214_132635_mp4*"),
    ("WT_05182022", "LEFT", CLIPS + "/WT_05182022/WT_05182022_LEFT_V0215_20780322_222607_02_R_Pupil.mp4", 0, 900, None),
    ("BN_071622", "LEFT", CLIPS + "/BN_071622/BN_071622_LEFT_V0215_20780217_122251_03_R_Pupil.mp4", 0, 900, "calib_BN_071622_V0215_20780217_122251_1_mp4*"),
    ("BN_071622", "RIGHT", RAW + "/BN_071622/BN_071622_REC_0001.mp4", 7100, 1500, "calib_BN_071622_REC_0001*"),
    ("CL_06012022", "RIGHT", RAW + "/CL_06012022/RIGHT_CL_060122_REC_0003.mp4", 6000, 1500, None),
    ("DB_070922", "RIGHT", RAW + "/DB_070922/RIGHT_DB_070922_REC_0001.mp4", 4985, 1500, "calib_RIGHT_DB_070922*"),
    ("KC_070222", "RIGHT", RAW + "/KC_070222/RIGHT_KC070222_REC_0003.mp4", 6000, 1500, None),
    ("LU_070622", "RIGHT", RAW + "/LU_070622/RIGHT_LU_070622_REC_0001.mp4", 6000, 1500, "calib_RIGHT_LU_070622*"),
    ("ML_070222", "RIGHT", RAW + "/ML_070222/RIGHT_ML_070222_REC_0002.mp4", 6000, 1500, None),
    ("NS_071322", "RIGHT", RAW + "/NS_071322/RIGHT_NS_071322REC_0001.mp4", 6000, 1500, None),
    ("WT_05182022", "RIGHT", RAW + "/WT_05182022/RIGHT_WT_051822_REC_0004.mp4", 6000, 1500, None),
]


def calib_R(pattern):
    if not pattern: return None
    c = [f for f in glob.glob(os.path.join(CACHE, pattern)) if 'backup' not in f]
    if not c: return None
    z = np.load(c[0])
    if 'limbus_R' not in z.files: return None
    R = z['limbus_R']; ok = np.isfinite(R) & (z['blink'] == 0)
    if ok.sum() < 300: return None
    return float(np.median(R[ok]))


def limbus_radius(g, cx, cy, rp):
    """median radius of the strongest dark->bright radial step on near-horizontal rays (lids avoided)."""
    f = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 3)
    rs = np.arange(int(max(1.15 * rp, 150)), 620)
    out = []
    for side in (0, 180):
        for a in np.radians(np.arange(side - 30, side + 31, 3)):
            x = cx + rs * np.cos(a); y = cy + rs * np.sin(a)
            ok = (x >= 2) & (x < g.shape[1] - 2) & (y >= 2) & (y < g.shape[0] - 2)
            if ok.sum() < 50: continue
            p = cv2.remap(f, x[ok].astype(np.float32)[None], y[ok].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
            d = np.gradient(p)
            d = np.convolve(d, np.ones(9) / 9, 'same')
            # step must lead to a bright plateau (sclera), not a glint
            k = int(np.argmax(d[5:-5])) + 5
            out.append(rs[ok][k])
    return float(np.median(out)) if out else np.nan


def pick_frame(job):
    sub, eye, video, start, nfr, cpat = job
    from pupil_detectors import Detector2D
    det = Detector2D(properties={"pupil_size_min": 20, "pupil_size_max": 250})
    cap = cv2.VideoCapture(video); i = 0
    rec = []
    while True:
        ok, fr = cap.read()
        if not ok or i >= start + nfr: break
        if i < start - 60: i += 1; continue           # sequential read, detector warmed for the last 60 frames
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); g4 = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        dr = det.detect(g4); e = dr.get('ellipse') or {}
        if i >= start and i % 3 == 0 and min(e.get('axes', (0, 0))) > 0:
            cx, cy = e['center'][0] * 4, e['center'][1] * 4; rp = (e['axes'][0] + e['axes'][1])
            yt = int(max(0, cy - 2.2 * rp)); yb = int(max(yt + 10, cy - rp))
            sharp = cv2.Laplacian(cv2.GaussianBlur(g[yt:yb], (0, 0), 1.2), cv2.CV_32F).var()
            rec.append((i, cx, cy, rp, dr.get('confidence', 0), sharp,
                        min(e['axes']) / max(e['axes'])))
        i += 1
    cap.release()
    if not rec: return dict(subject=sub, eye=eye, error="no pupil detected")
    A = np.array(rec)
    good = (A[:, 4] >= 0.9) & (A[:, 6] > 0.8)
    stab = np.zeros(len(A), bool)
    for k in range(2, len(A) - 2):
        w = A[k - 2:k + 3]
        stab[k] = (np.ptp(w[:, 1]) < 6) & (np.ptp(w[:, 2]) < 6) & (np.ptp(w[:, 3]) < 6)
    cand = np.where(good & stab)[0]
    if not len(cand): cand = np.where(good)[0]
    if not len(cand): cand = np.arange(len(A))
    k = cand[np.argmax(A[cand, 5])]
    fi, cx, cy, rp, conf, sharp, _ = A[k]
    cap = cv2.VideoCapture(video); j = 0; g = None          # re-read sequentially up to the chosen frame
    while j <= int(fi):
        ok, fr = cap.read()
        if not ok: break
        if j == int(fi): g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        j += 1
    cap.release()
    Rown = limbus_radius(g, cx, cy, rp); Rcal = calib_R(cpat)
    R = Rown; src = 'radial edge (own)'
    if Rcal and 300 < Rcal < 450 and np.isfinite(Rown) and abs(Rown - Rcal) / Rcal < 0.15:
        R, src = Rcal, 'calibrated limbus median (own radial estimate %.0f)' % Rown
    elif Rcal: src += ' (calib median %.0f not used: implausible or >15%% off)' % Rcal
    return dict(subject=sub, eye=eye, video=video, frame=int(fi), g=g, pupil_centre_px=[float(cx), float(cy)],
                pupil_radius_px=float(rp), confidence=float(conf), sharpness=float(sharp), limbus_radius_px=float(R),
                limbus_source=src, nasal_is_image_right=(eye == 'LEFT'))


def run_one(args):
    T, out_dir = args
    import lash_matcher as lm
    g = cv2.imread(T['frame_png'], 0)
    tag = os.path.basename(T['frame_png'])[:-4]
    res, vis = lm.measure(g, T, os.path.join(out_dir, 'overlays', tag), title=tag)
    return tag, res


def run_batch(out_dir, refresh_frames=False):
    fd = os.path.join(out_dir, 'frames'); os.makedirs(fd, exist_ok=True); os.makedirs(os.path.join(out_dir, 'overlays'), exist_ok=True)
    targets = []
    todo = [j for j in JOBS if refresh_frames or not glob.glob(os.path.join(fd, '%s_%s_f*.json' % (j[0], j[1])))]
    if todo:
        with Pool(min(8, len(todo))) as pool:
            for r in pool.imap_unordered(pick_frame, todo):
                if 'error' in r: print(r); continue
                tag = '%s_%s_f%d' % (r['subject'], r['eye'], r['frame'])
                p = os.path.join(fd, tag + '.png'); cv2.imwrite(p, r.pop('g'))
                r['frame_png'] = p
                json.dump(r, open(os.path.join(fd, tag + '.json'), 'w'), indent=1)
                print('frame', tag, 'R %.0f' % r['limbus_radius_px'], r['limbus_source'])
    for jf in sorted(glob.glob(os.path.join(fd, '*.json'))):
        targets.append(json.load(open(jf)))
    # the two hand-traced targets
    for name, png, eye in (("BN_070622", "C:/Users/sider/.claude/jobs/84386611/tmp/bn531_full.png", "LEFT"),
                           ("ML_070222", SPIKE + "/target_ML_f324_picture.png", "LEFT")):
        tj = SPIKE + ("/target_BN_f531.json" if name.startswith("BN") else "/target_ML_f324.json")
        if not os.path.exists(png): continue
        T = json.load(open(tj)); T['frame_png'] = png; T['subject'] = name; T['eye'] = eye
        T['traced'] = True; T['nasal_is_image_right'] = True
        g = cv2.imread(png, 0); p2 = os.path.join(fd, '%s_LEFT_traced_%s.png' % (name, 'f531' if name.startswith('BN') else 'f324'))
        cv2.imwrite(p2, g); T['frame_png'] = p2
        targets.append(T)
    with Pool(min(8, len(targets))) as pool:
        results = pool.map(run_one, [(T, out_dir) for T in targets])
    allp = {}
    for (tag, res), T in zip(results, targets):
        res['subject'] = T['subject']; res['eye'] = T['eye']; res['frame_png'] = T['frame_png']
        res['source_video'] = T.get('video', T.get('source')); res['source_frame'] = T.get('frame')
        res['limbus_source'] = T.get('limbus_source', 'target JSON'); res['traced_lid_line'] = bool(T.get('lid_line'))
        allp[tag] = res
    json.dump(allp, open(os.path.join(out_dir, 'lash_params_all.json'), 'w'), indent=1)
    contact_sheet(out_dir, allp)
    return allp


def contact_sheet(out_dir, allp):
    tiles = []
    for tag in sorted(allp):
        res = allp[tag]; vis = cv2.imread(os.path.join(out_dir, 'overlays', tag + '_overlay.png'))
        if vis is None: continue
        cx, cy = res['pupil_centre_px']; R = res['limbus_radius_px']
        x0 = int(max(0, cx - 2.3 * R)); x1 = int(min(vis.shape[1], cx + 2.3 * R))
        y0 = int(max(0, cy - 1.75 * R)); y1 = int(min(vis.shape[0], cy + 0.45 * R))
        c = vis[y0:y1, x0:x1]
        c = cv2.resize(c, (720, int(720 * c.shape[0] / c.shape[1])), interpolation=cv2.INTER_AREA)
        S = res.get('summary', {})
        lab = "%s  takeoff c/n/t %s/%s/%s  curl c %s  L c %s mm%s  %.1f/mm  hang %.2f" % (
            tag, S.get('takeoff_central_deg'), S.get('takeoff_nasal_deg'), S.get('takeoff_temporal_deg'),
            S.get('curl_central_deg'), S.get('length_central_mm'), '(cens)' if S.get('length_any_censored') else '',
            S.get('lashes_per_mm', 0), S.get('hanging_frac', 0))
        bar = np.zeros((26, 720, 3), np.uint8)
        cv2.putText(bar, lab, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        t = np.vstack([bar, c])
        tiles.append(t)
    if not tiles: return
    h = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((h - t.shape[0], 720, 3), np.uint8)]) for t in tiles]
    ncol = 3; rows = []
    for k in range(0, len(tiles), ncol):
        r = tiles[k:k + ncol]
        while len(r) < ncol: r.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(r))
    sheet = np.vstack(rows)
    cv2.imwrite(os.path.join(out_dir, 'lash_match_sheet.png'), sheet)


if __name__ == '__main__':
    run_batch(sys.argv[1], refresh_frames=len(sys.argv) > 2 and sys.argv[2] == '--refresh')
