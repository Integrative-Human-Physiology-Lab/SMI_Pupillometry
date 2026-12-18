"""
crop_blocks.py -- cut a recording down to what is analysed: the protocol BLOCKS, cropped to the eye.

Time:  each LabChart block (condition label -> 'End Task', or label + 60 s if none), starting LEAD s before
       the label (blink baseline, detector warm-up). Video time = LabChart time + offset (audio-sync,
       pulse-pattern matching; BN +521.7 s). Clamped to the video's length (BN's video ends before 'Horn'
       stops - flagged in the manifest as truncated).
Space: per block, a box around where the eye actually is in that block (Detector2D pupil positions from the
       calibration pass, 2-98 percentile, + margins for lids and the iris), so a headset re-seat between
       blocks is handled. Clamped to the picture area (the black side bars are dropped).
Format: LOSSLESS (FFV1, grey, every frame a keyframe -> exact random access); a second lossy encode would
       add artefacts on the very edges we measure. One ffmpeg pass decodes the source once and writes all
       blocks. ffmpeg counts frames from the start of the stream (exact; no cv2 POS_FRAMES seeking).
Sidecar: manifest.json - source, offset, and per block: original first/last frame, crop box, LabChart
       times. frame i of a block clip = original frame first+i, so every tool keeps original frame numbers.
       verify(): each clip's first/middle/last frame is matched against the original (fingerprint-
       verified seek), best match must be at offset 0.

Usage: python crop_blocks.py <video> <adicht> <offset_s> <calib.npz> <out_dir> [--verify]
The RAW recording is never modified.
"""
import sys, os, json, subprocess, glob, cv2, numpy as np

LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn',
          'Meditation', 'Slow Breathing', 'Cold Pressor', 'Rest', 'Baseline']
LEAD = 15.0                  # s before the label
MX, MY_UP, MY_DN = 1.55, 1.35, 1.30   # margins in limbus radii around the pupil-centre range (iris + lids)
R_LIMBUS_PER_PUPIL = 1.53    # fallback if the calibration has no limbus radius


def blocks_from_adicht(path, offset, fps, n_frames):
    import adi
    f = adi.read_file(path); rec = max(range(len(f.records)), key=lambda k: len(f.records[k].comments))
    cms = [(float(c.time), c.text.strip()) for c in f.records[rec].comments]
    out = []
    for i, (t, x) in enumerate(cms):
        if x not in LABELS: continue
        end = next((t2 for t2, x2 in cms[i+1:i+9] if 'End Task' in x2), t+60.0)
        start_stim = next((t2 for t2, x2 in cms[i+1:i+9] if 'Start Stim' in x2), None)
        stop_stim = next((t2 for t2, x2 in cms[i+1:i+9] if 'Stop Stim' in x2), None)
        a = int(round((t-LEAD+offset)*fps)); b = int(round((end+offset)*fps))
        trunc = b > n_frames-1
        a = max(0, a); b = min(n_frames-1, b)
        if b-a < fps*5: continue
        out.append(dict(name=x, first=a, last=b, truncated=bool(trunc), labchart=dict(label=t, start_stim=start_stim,
                                                                                    stop_stim=stop_stim, end_task=end)))
    return out


def eye_box(cal, a, b, W, H):
    p = cal['pupil'][a:b+1]; ok = np.isfinite(p[:, 0]) & (p[:, 3] > 0.8) & (p[:, 2] > 80)
    if ok.sum() < 30: return None
    R = float(np.nanmedian(cal['limbus_R'])) if np.isfinite(cal['limbus_R']).any() else R_LIMBUS_PER_PUPIL*np.median(p[ok, 2])
    xl, xh = np.percentile(p[ok, 0], [2, 98]); yl, yh = np.percentile(p[ok, 1], [2, 98])
    # picture area: drop black side bars (columns that are black in the median frame of the calibration stats)
    x0 = max(xl-MX*R, 0); x1 = min(xh+MX*R, W); y0 = max(yl-MY_UP*R, 0); y1 = min(yh+MY_DN*R, H)
    x0, y0 = int(x0)//2*2, int(y0)//2*2; w = (int(x1)-x0)//2*2; h = (int(y1)-y0)//2*2
    return [x0, y0, w, h]


def picture_columns(video):
    cap = cv2.VideoCapture(video); ok, fr = cap.read(); cap.release()
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); col = g.mean(0) > 8
    xs = np.where(col)[0]; return int(xs[0]), int(xs[-1])+1


def run(video, adicht, offset, calib, out_dir):
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    cal = np.load(calib); n = len(cal['bright'])
    pl, pr = picture_columns(video)
    blocks = blocks_from_adicht(adicht, offset, fps, n)
    os.makedirs(out_dir, exist_ok=True); fc = []; maps = []
    for k, bl in enumerate(blocks):
        box = eye_box(cal, bl['first'], bl['last'], W, H)
        if box is None: bl['skipped'] = 'no confident pupil in block'; continue
        x0 = max(box[0], pl); x1 = min(box[0]+box[2], pr); box = [x0, box[1], (x1-x0)//2*2, box[3]]
        bl['crop'] = box; safe = bl['name'].replace(' ', '_')
        bl['file'] = "%02d_%s_f%06d-%06d.mkv" % (k+1, safe, bl['first'], bl['last'])
        fc.append("[s%d]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS,crop=%d:%d:%d:%d,format=gray[o%d]"
                  % (k, bl['first'], bl['last']+1, box[2], box[3], box[0], box[1], k))
        maps += ["-map", "[o%d]" % k, "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "4", "-an",
                 os.path.join(out_dir, bl['file'])]
    ks = [k for k, bl in enumerate(blocks) if 'crop' in bl]
    graph = "[0:v]split=%d%s;" % (len(ks), "".join("[s%d]" % k for k in ks)) + ";".join(fc)
    cmd = ["ffmpeg", "-hide_banner", "-y", "-threads", "0", "-i", video, "-filter_complex", graph] + maps
    subprocess.run(cmd, check=True)
    man = dict(source=os.path.abspath(video), adicht=os.path.abspath(adicht), offset_s=offset, fps=fps,
               source_size=[W, H], lead_s=LEAD, codec="ffv1 lossless grey, all keyframes", blocks=blocks,
               note="clip frame i = original frame first+i; crop = [x, y, w, h] in original pixels")
    json.dump(man, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    return man


def verify(out_dir, calib):
    """Each clip's first/middle/last frame vs the original at -2..+2 frames: best match must be offset 0."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import calib_pass as cp
    man = json.load(open(os.path.join(out_dir, "manifest.json"))); cal = np.load(calib)
    cap = cv2.VideoCapture(man['source']); res = []
    def orig(i):              # fingerprint-verified read of original frame i (cv2 seek can be 1 early)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, i-40)); ok, fr = cap.read()
        g4 = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); r = cp._roi(g4)
        js = np.arange(max(0, i-48), i-31); j = int(js[np.argmin(np.abs(cal['bright'][js]-r.mean())+np.abs(cal['dark'][js]-(r < cp.DARK_T).mean()))])
        while j < i: ok, fr = cap.read(); j += 1
        out = [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)]
        for _ in range(4): ok, fr = cap.read(); out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        return out                                            # frames i .. i+4
    for bl in man['blocks']:
        if 'crop' not in bl: continue
        x, y, w, h = bl['crop']; c = cv2.VideoCapture(os.path.join(out_dir, bl['file'])); N = bl['last']-bl['first']+1
        nclip = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        for q in (2, N//2, N-3):
            c.set(cv2.CAP_PROP_POS_FRAMES, q); ok, cf = c.read(); cf = cv2.cvtColor(cf, cv2.COLOR_BGR2GRAY) if cf.ndim == 3 else cf
            O = orig(bl['first']+q-2)                         # original frames q-2 .. q+2
            d = [float(np.abs(o[y:y+h, x:x+w].astype(int)-cf.astype(int)).mean()) for o in O]
            res.append((bl['name'], q, int(np.argmin(d))-2, round(min(d), 2), round(sorted(d)[1], 2), nclip == N))
    cap.release(); return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--verify-only" in a:
        for r in verify(a[0], a[1]): print(r)
    else:
        man = run(a[0], a[1], float(a[2]), a[3], a[4])
        for b in man['blocks']: print(b['name'], b['first'], b['last'], b.get('crop'), b.get('truncated'), b.get('skipped', ''))
        if "--verify" in a:
            for r in verify(a[4], a[3]): print(r)
