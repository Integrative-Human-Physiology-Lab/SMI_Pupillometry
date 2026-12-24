"""PUPIL_POSTERIOR data layer: full-rate frame windows decoded exactly as the record decodes its blocks, the record's
geometry on those frames, the lid border, and injected (known-shape) copies of the same frames.

Decoding. s90_final.py decodes a block as ONE sequential ffmpeg stream: -ss (a - first_frame/fps) -t (e - a) on the part,
with a = label_frame/fps + (on - 16 - label_s), and keeps every STEP-th frame (STEP = fps/5). Here the same stream is decoded
WITHOUT the select, so window frame n = i0 + k is the k-th frame after i0, and record analysis frame i is window frame
i*STEP (exactly the record's pixels: same ffmpeg command up to the select filter). Frames are converted to the pipeline's
gray (ffmpeg luma -> gray, (Y-16)*255/219) and cropped to an ROI (16-px aligned) around the pupil.

Injection. Same operator as INJECTION (analysis/eyemodel/injection/inj_warp.warp_Y, geometry from inj_run.load_geometry /
geom_at: record centre, k<=4 boundary, s90border lid). Every full-rate frame of the window is warped in the luma plane and the
window is re-encoded with libx264 at the recorder's GOP / profile / QP (inj_run.X264), then decoded. A 'zero' config is
re-encoded the same way, so every injected run is compared with the re-encoded null of the same frames.
The original segment (full Y + UV) is cached once on D: so RAW is read once, sequentially."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU-only worker (GPU rules 2026-12-23)
import os, sys, json, glob, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "eyemodel", "injection"))
import inj_warp, inj_run   # noqa: E402  (the INJECTION operator and its record-geometry loader)

OUT = "D:/Komisaruk_Lab/Iris Study/PUPIL_POSTERIOR"
CACHE = OUT + "/cache"
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"
FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX"
LIDB = "D:/Komisaruk_Lab/Iris Study/LID_COVARIATE/s90border"

# The three subject-eyes of the brief; each window starts at the block's first decoded frame (rest, on - 16 s).
WINDOWS = {
    "BN_L": dict(sub="BN_070622", eye="LEFT", block="L Scratch", i0=0, n=300),     # good; lid near the top edge
    "WT_L": dict(sub="WT_05182022", eye="LEFT", block="L Scratch", i0=0, n=300),   # bright lash across the edge at 284-301 deg
    "LU_R": dict(sub="LU_070622", eye="RIGHT", block="L Scratch", i0=0, n=360),    # poor recording (60 fps)
}

def to_gray(Y):
    return np.clip(np.rint((Y.astype(np.float32) - 16.0) * (255.0 / 219.0)), 0, 255).astype(np.uint8)

def _block(sub, eye, name):
    M = json.load(open(os.path.join(MAN, sub + ".json")))
    for R in M['recordings']:
        if R['eye'] != eye or not R['blocks']: continue
        for b in R['blocks']:
            if b['name'] == name and b['on_video']: return R, b
    raise KeyError((sub, eye, name))

def window_info(key):
    """frame timing of a window: video part, ss, LabChart time x of every window frame, record rows"""
    w = dict(WINDOWS[key]); R, b = _block(w['sub'], w['eye'], w['block']); fps = R['fps']; STEP = int(round(fps / 5))
    on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
    off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on + 20)
    v0, v1 = b['label_frame'] / fps + (on - 16 - b['label_s']), b['label_frame'] / fps + (off + 1 - b['label_s'])
    parts = [p for p in R['parts'] if min(v1, (p['first_frame'] + p['frames']) / fps) > max(v0, p['first_frame'] / fps)]
    p = parts[0]; a = max(v0, p['first_frame'] / fps); e = min(v1, (p['first_frame'] + p['frames']) / fps)
    assert w['i0'] % STEP == 0 and (w['i0'] + w['n']) / fps <= e - a, "window must lie in the first part"
    k = np.arange(w['i0'], w['i0'] + w['n']); t = a + k / fps; x = b['label_s'] + (t - b['label_frame'] / fps)
    W = np.load("%s/FINALFIX_%s/gradient_gated/%s_windows.npy" % (FF, w['eye'], w['sub']), allow_pickle=True).item()[w['block']]
    # record analysis frame i <-> window frame (i*STEP - i0); verify the times match the record's own x
    ri = np.arange(len(W['x'])); wf = ri * STEP - w['i0']; m = (wf >= 0) & (wf < w['n'])
    assert np.allclose(W['x'][ri[m]], x[wf[m]], atol=1e-6), "record x does not match the window timing"
    w.update(fps=fps, STEP=STEP, file=os.path.join(RAW, w['sub'], p['file']), ss=a - p['first_frame'] / fps, dur=e - a,
             x=x, rec_rows=ri[m], rec_wf=wf[m], block_dict=b, key=key)
    # the record's full-rate blink flags (the calib cache s90_final.py reads: bl[frame in part] >= 1)
    san = lambda s_: "".join(c if c.isalnum() else "_" for c in s_)
    cc = glob.glob(REPO + "/_cache/calib_" + san(p['file']) + "_*.npz")
    # 2026-12-23 (FINALFIX/RIGHT_EYE_FIX.md): decoded index = first frame with PTS >= ss, + k. The old
    # np.rint((ss + k/fps)*fps) was 4-16 frames late on the RIGHT REC files (PTS skips) and 1 early on LEFT
    # windows whose ss falls on a half frame.
    sys.path.insert(0, REPO) if REPO not in sys.path else None
    import frametime as _ft
    pf = _ft.first_index_at(_ft.pts_list(w['file'], p['frames']), float('%.6f' % w['ss'])) + k
    if cc:
        bl = np.load(cc[0])['blink']; w['blink'] = np.where((pf >= 0) & (pf < len(bl)), bl[np.clip(pf, 0, len(bl) - 1)] >= 1, False)
    else: w['blink'] = np.zeros(w['n'], bool)
    return w

def roi(w, pad=110):
    W = np.load("%s/FINALFIX_%s/gradient_gated/%s_windows.npy" % (FF, w['eye'], w['sub']), allow_pickle=True).item()[w['block']]
    C = W['C'][w['rec_rows']]; R = W['R'][w['rec_rows']]
    cx, cy = np.nanmedian(C[:, 0]), np.nanmedian(C[:, 1]); rmax = np.nanpercentile(R, 99)
    sx = np.nanmax(np.abs(C[:, 0] - cx)); sy = np.nanmax(np.abs(C[:, 1] - cy)); h = rmax + pad
    x0 = int(max(0, np.floor((cx - h - sx) / 16) * 16)); x1 = int(min(1920, np.ceil((cx + h + sx) / 16) * 16))
    y0 = int(max(0, np.floor((cy - h - sy) / 16) * 16)); y1 = int(min(1080, np.ceil((cy + h + sy) / 16) * 16))
    return x0, y0, x1, y1

def source_segment(w):
    """full yuv420p frames of the window (cached on D:, decoded once, sequentially)"""
    path = "%s/%s_src.yuv" % (CACHE, w['key']); fs = 1920 * 1080 * 3 // 2
    if os.path.exists(path) and os.path.getsize(path) == fs * w['n']: return np.memmap(path, np.uint8, "r", shape=(w['n'], fs))
    pr = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-ss", "%.6f" % w['ss'], "-t", "%.6f" % w['dur'], "-i", w['file'],
                          "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
    with open(path + ".part", "wb") as fo:
        k = 0
        while k < w['i0'] + w['n']:
            buf = pr.stdout.read(fs)
            if len(buf) < fs: raise RuntimeError("short segment")
            if k >= w['i0']: fo.write(buf)
            k += 1
    pr.kill(); pr.wait(); os.replace(path + ".part", path)
    return np.memmap(path, np.uint8, "r", shape=(w['n'], fs))

def frames(w, cfg="orig"):
    """(n, h, w) uint8 gray crop of the window for config cfg ('orig' = the source pixels; else an injection config name)"""
    path = "%s/%s_%s.npy" % (CACHE, w['key'], cfg)
    if os.path.exists(path): return np.load(path, mmap_mode="r")
    x0, y0, x1, y1 = roi(w); src = source_segment(w)
    if cfg == "orig":
        F = np.stack([to_gray(src[k, :1920 * 1080].reshape(1080, 1920))[y0:y1, x0:x1] for k in range(w['n'])])
    else:
        F = injected(w, INJ[cfg], src)[:, y0:y1, x0:x1]
    np.save(path, F); return np.load(path, mmap_mode="r")

# Injection configs: 1-px pulls at the angles of interest (record convention: image coords, y down; 90 = down, 270 = up),
# cos 2theta, the null, and one time-varying pull (on for the middle third, 0.2-s raised-cosine ramps).
INJ = {
    "re_zero": dict(mode="zero", A=0.0),
    "sec0_1": dict(mode="sec0", A=1.0),        # LEFT-eye glint side (image right)
    "sec90_1": dict(mode="sec90", A=1.0),      # open, bottom
    "sec180_1": dict(mode="sec180", A=1.0),    # RIGHT-eye glint side (image left)
    "sec270_1": dict(mode="sec270", A=1.0),    # under the upper lid
    "sec295_1": dict(mode="sec295", A=1.0),    # WT LEFT lash angle
    "cos2_1": dict(mode="cos2", A=1.0),
    "sec45_2ramp": dict(mode="sec45", A=2.0, ramp=True),
}

def amp_profile(w, c):
    n = w['n']; A = np.full(n, float(c['A']))
    if c.get('ramp'):
        t = np.arange(n) / w['fps']; T = n / w['fps']; xs, xe, rp = T / 3, 2 * T / 3, 0.2
        A = np.where(t < xs - rp, 0, np.where(t < xs, 0.5 * (1 - np.cos(np.pi * (t - xs + rp) / rp)), np.where(t <= xe, 1,
                     np.where(t < xe + rp, 0.5 * (1 + np.cos(np.pi * (t - xe) / rp)), 0)))) * c['A']
    return A

def injected(w, c, src):
    """warp every frame (full-frame luma), re-encode with x264 at the recorder's settings, decode -> (n, 1080, 1920) gray"""
    G = inj_run.load_geometry(w['sub'], w['eye'])[w['block']]; fs = 1920 * 1080 * 3 // 2
    clip = "%s/_tmp_%s_%s.mp4" % (CACHE, w['key'], c['mode']); A = amp_profile(w, c); nw = 0
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-r", "%g" % w['fps'],
                            "-i", "-", "-threads", "2"] + inj_run.X264[w['eye']] + ["-pix_fmt", "yuv420p", clip], stdin=subprocess.PIPE)
    for k in range(w['n']):
        buf = bytes(src[k]); out = buf
        if A[k] != 0 and c['mode'] != "zero":
            gm = inj_run.geom_at(G, w['x'][k])
            if gm is not None:
                cx, cy, Rh, bd = gm; Y = np.frombuffer(buf, np.uint8, 1920 * 1080).reshape(1080, 1920)
                Yw, _ = inj_warp.warp_Y(Y, cx, cy, Rh, c['mode'], A[k], bd); out = Yw.tobytes() + buf[1920 * 1080:]; nw += 1
        enc.stdin.write(out)
    enc.stdin.close(); enc.wait()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", clip, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    data = p.stdout.read(); p.wait(); os.remove(clip)
    F = np.frombuffer(data, np.uint8).reshape(-1, 1080, 1920); assert len(F) == w['n'], len(F)
    print("injected %s %s: warped %d / %d frames" % (w['key'], c, nw, w['n']), flush=True)
    return F

def truth_delta(w, cfg):
    """the injected boundary move delta(theta) (360 record angles, px) per window frame, and the warp centre per frame"""
    c = INJ[cfg]; G = inj_run.load_geometry(w['sub'], w['eye'])[w['block']]; A = amp_profile(w, c)
    D = np.zeros((w['n'], 360)); Cw = np.full((w['n'], 2), np.nan)
    for k in range(w['n']):
        gm = inj_run.geom_at(G, w['x'][k])
        if gm is None: D[k] = np.nan; continue
        cx, cy, Rh, _ = gm; Cw[k] = cx, cy
        D[k] = 0 if c['mode'] == "zero" or A[k] == 0 else inj_warp.delta_profile(c['mode'], A[k], Rh)
    return D, Cw

def record(w):
    """the record of analysis on the window's frames: gradient + intensity profiles R (360, about centre C), and the
    lid border polynomial (s90border, full-frame coords) at the record rows"""
    out = {}
    for m, d in (("gradient", "FINALFIX_%s/gradient_gated" % w['eye']), ("intensity", "FINALFIX_%s/intensity_gated" % w['eye'])):
        W = np.load("%s/%s/%s_windows.npy" % (FF, d, w['sub']), allow_pickle=True).item()[w['block']]
        out[m] = dict(R=W['R'][w['rec_rows']], C=W['C'][w['rec_rows']])
    L = np.load("%s/%s_%s.npy" % (LIDB, w['sub'], w['eye']), allow_pickle=True).item()[w['block']]
    cols = L['cols']; Mx = L['M'][w['rec_rows']]
    out['border'] = Mx[:, [cols.index('ba'), cols.index('bb'), cols.index('bc')]]
    out['blink'] = Mx[:, cols.index('blink')]; out['closed'] = Mx[:, cols.index('closed')]
    return out

def border_per_frame(w, rec):
    """lid border coefficients for every window frame: linear interpolation in time of the 5-Hz s90border polynomials
    (evaluated as curves, so interpolating coefficients = interpolating the curve)"""
    wf = w['rec_wf']; B = rec['border']; n = w['n']; out = np.full((n, 3), np.nan)
    ok = np.all(np.isfinite(B), 1)
    for j in range(3): out[:, j] = np.interp(np.arange(n), wf[ok], B[ok, j]) if ok.sum() >= 2 else np.nan
    return out

if __name__ == "__main__":
    for key in sys.argv[1:]:
        w = window_info(key); print(key, w['fps'], w['STEP'], w['file'], "ss %.3f" % w['ss'], "record rows", len(w['rec_rows']), roi(w), flush=True)
        frames(w, "orig")

def build_injections(key):
    w = window_info(key)
    for cfg in INJ:
        t = __import__("time").time(); frames(w, cfg); print("built", key, cfg, "%.0fs" % (__import__("time").time() - t), flush=True)
