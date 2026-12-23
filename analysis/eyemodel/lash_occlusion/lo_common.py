"""LASH_OCCLUSION common: paths, the analysis-of-record frame iterator (s90_final.py's exact frame selection, ffmpeg -ss/-t
per part, every STEP-th frame, x = LabChart time), the record's per-frame data (FINALFIX gradient/intensity gated
profiles + centre, s90border lid border), and the oriented dark-band ("valley") filter used by the data-driven detector.
Raw data read-only. Profile convention (iris_inspect_qt.analyze, no shape_corr): R[k] = radius in 1-degree bin
[k, k+1) of the image angle atan2(dy, dx) (image y DOWN, so k = 90 is image-down), about C = (cx, cy)."""
import os, json, subprocess, numpy as np, cv2
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
ROOT = "D:/Komisaruk_Lab/Iris Study"; OUT = ROOT + "/LASH_OCCLUSION"
FFX = ROOT + "/FINALFIX"; BORDER = ROOT + "/LID_COVARIATE/s90border"
LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']
SUBS = ["BN_070622", "BN_071622", "CL_06012022", "DB_070922", "KC_070222", "LU_070622", "ML_070222", "NS_071322", "WT_05182022"]
LIDBAND = 45.0   # px below the lid border treated as the lid region (lid-lip band 23-42 px, fullrec README) - not counted here

def load_record(sub, eye):
    """FINALFIX gated windows (gradient, intensity, loggrad) + s90border; dict cond -> arrays (frames aligned, checked)."""
    G = np.load("%s/FINALFIX_%s/gradient_gated/%s_windows.npy" % (FFX, eye, sub), allow_pickle=True).item()
    I = np.load("%s/FINALFIX_%s/intensity_gated/%s_windows.npy" % (FFX, eye, sub), allow_pickle=True).item()
    B = np.load("%s/%s_%s.npy" % (BORDER, sub, eye), allow_pickle=True).item()
    out = {}
    for c, g in G.items():
        b = B.get(c); Mb = None
        if b is not None and len(b['x']) == len(g['x']) and np.allclose(b['x'], g['x']):
            ci = {k: i for i, k in enumerate(b['cols'])}; Mb = b['M'][:, [ci['ba'], ci['bb'], ci['bc']]]
        out[c] = dict(x=g['x'], RG=g['R'], RI=I[c]['R'], C=g['C'], block=g['block'], border=Mb)
    return out

def frames(sub, eye, only=None):
    """yield (cond, i, x_i, gray) for the analysis-of-record frames, exactly as s90_final.py decodes them (+ -threads 1)."""
    M = json.load(open(os.path.join(MAN, sub + ".json")))
    for R in M['recordings']:
        if R['eye'] != eye or not R['blocks']: continue
        fps = R['fps']; STEP = int(round(fps / 5))
        for b in R['blocks']:
            if b['name'] not in LABELS or not b['on_video']: continue
            if only is not None and b['name'] not in only: continue
            on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
            off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on + 20)
            x0, x1 = on - 16, off + 1
            v0, v1 = b['label_frame'] / fps + (x0 - b['label_s']), b['label_frame'] / fps + (x1 - b['label_s'])
            i = 0
            for p in R['parts']:
                a, e = max(v0, p['first_frame'] / fps), min(v1, (p['first_frame'] + p['frames']) / fps)
                if e <= a: continue
                f = os.path.join(RAW, sub, p['file'])
                W = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", f],
                                       capture_output=True, text=True).stdout.split()[0])
                pr = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-ss", "%.6f" % (a - p['first_frame'] / fps), "-t", "%.6f" % (e - a), "-i", f,
                                       "-vf", "select=not(mod(n\\,%d))" % STEP, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
                k = 0
                while True:
                    buf = pr.stdout.read(W * 1080)
                    if len(buf) < W * 1080: break
                    g = np.frombuffer(buf, np.uint8).reshape(1080, W).copy(); t = a + k * STEP / fps; k += 1
                    yield b['name'], i, b['label_s'] + (t - b['label_frame'] / fps), g; i += 1
                pr.wait()

TH = np.radians(np.arange(360) + 0.5)
HF = lambda K: np.column_stack([np.ones(360)] + [f(k * TH) for k in range(1, K + 1) for f in (np.cos, np.sin)])
H4 = HF(4)
def fit_boundary(RG, RI, Rr=None):
    """smooth fitted boundary r_fit(theta) (Fourier k<=4 of the valid gradient points, else intensity); None if too few."""
    for R in (RG, RI):
        m = np.isfinite(R)
        if m.sum() >= 90:
            co, *_ = np.linalg.lstsq(H4[m], R[m], rcond=None); return H4 @ co
    return None

# ---- oriented valley ("thin dark band") filter ----
NOR = 12; ORI = np.arange(NOR) * np.pi / NOR          # line DIRECTION angle (image coords, y down)
SCALES = (4.0, 7.0, 11.0)                             # side offset w (px): band FWHM ~ 5..18 px
SIG_L, SIG_N = 4.0, 1.0
def _kern(phi):
    h = 13; yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32); u = xx * np.cos(phi) + yy * np.sin(phi); n = -xx * np.sin(phi) + yy * np.cos(phi)
    k = np.exp(-0.5 * (u / SIG_L) ** 2 - 0.5 * (n / SIG_N) ** 2); return (k / k.sum()).astype(np.float32)
KERN = [_kern(p) for p in ORI]
DOUT = np.arange(-15, 36).astype(np.float32)          # radial offsets sampled: -15..+35 px from the fitted boundary
def valley_annulus(gray, cx, cy, rfit, min_tan_deg=30.0):
    """For each of 360 angles: the best (orientation, scale) dark-band score along the OUTER annulus d = +3..+15 px.
    V = (min(side+, side-) - centre) / max(min side, 10): relative darkening of a line vs both flanks (0 for a step edge).
    Orientations within min_tan_deg of the local tangent are not allowed (the pupil edge / ruff run tangentially).
    Returns dict of per-angle arrays: vout, vin (d -12..-3), vext (d +16..+35), ori (deg), scale, and V profile (360 x 51)."""
    H, W = gray.shape; rmax = float(np.nanmax(rfit)) + 36 + 13 + 12
    x0, x1 = int(max(cx - rmax, 0)), int(min(cx + rmax + 1, W)); y0, y1 = int(max(cy - rmax, 0)), int(min(cy + rmax + 1, H))
    crop = gray[y0:y1, x0:x1]
    med = cv2.medianBlur(crop, 31); Ic = np.minimum(crop.astype(np.float32), med.astype(np.float32) + 10.0)   # bright (glint/specular) clipped
    gl = cv2.dilate(((crop > 200) | (crop.astype(np.int16) > med.astype(np.int16) + 40)).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0   # glints, incl. dim ones
    Ib = np.where(gl, med, crop).astype(np.float32)                                                         # for BRIGHT lines: glints -> local median
    rr = rfit[:, None] + DOUT[None, :]
    PX = (cx - x0) + rr * np.cos(TH)[:, None]; PY = (cy - y0) + rr * np.sin(TH)[:, None]
    tang = (np.degrees(TH) + 90.0) % 180.0
    best = np.full(360, -np.inf); bo = np.zeros(360, int); bs = np.zeros(360, int); BV = np.zeros((360, len(DOUT)), np.float32)
    outer = (DOUT >= 3) & (DOUT <= 15); inner = (DOUT >= -15) & (DOUT <= -3)
    rbest = np.full(360, -np.inf); ro = np.zeros(360, int)
    for oi, phi in enumerate(ORI):
        dtan = np.abs(((np.degrees(phi) - tang) + 90.0) % 180.0 - 90.0); allowed = dtan >= min_tan_deg
        Cf = cv2.filter2D(Ic, -1, KERN[oi], borderType=cv2.BORDER_REPLICATE)
        nx, ny = -np.sin(phi), np.cos(phi)
        c = cv2.remap(Cf, PX.astype(np.float32), PY.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for si, w in enumerate(SCALES):
            sp = cv2.remap(Cf, (PX + w * nx).astype(np.float32), (PY + w * ny).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            sm = cv2.remap(Cf, (PX - w * nx).astype(np.float32), (PY - w * ny).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            side = np.minimum(sp, sm); V = (side - c) / np.maximum(side, 10.0)
            sc = np.median(V[:, outer], 1); sc[~allowed] = -np.inf
            up = sc > best; best[up] = sc[up]; bo[up] = oi; bs[up] = si; BV[up] = V[up]
        # BRIGHT line on the PUPIL side (an illuminated lash over the dark pupil): centre minus the brighter flank, grey levels
        Cb = cv2.filter2D(Ib, -1, KERN[oi], borderType=cv2.BORDER_REPLICATE)
        cb = cv2.remap(Cb, PX.astype(np.float32), PY.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for w in SCALES[:2]:
            sp = cv2.remap(Cb, (PX + w * nx).astype(np.float32), (PY + w * ny).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            sm = cv2.remap(Cb, (PX - w * nx).astype(np.float32), (PY - w * ny).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            sc = np.median((cb - np.maximum(sp, sm))[:, inner], 1)
            sc[~allowed] = -np.inf; up = sc > rbest; rbest[up] = sc[up]; ro[up] = oi
    vin = np.median(BV[:, (DOUT >= -12) & (DOUT <= -3)], 1); vext = np.median(BV[:, DOUT >= 16], 1)
    lev = cv2.remap(Ib, PX.astype(np.float32), PY.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    glm = cv2.remap(gl.astype(np.float32), PX.astype(np.float32), PY.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    return dict(rin=rbest.astype(np.float32), rori=np.degrees(ORI[ro]).astype(np.float32), glint=(glm[:, (DOUT >= -15) & (DOUT <= 15)].max(1) > 0),
                pup=np.median(lev[:, (DOUT >= -15) & (DOUT <= -6)], 1).astype(np.float32), iris=np.median(lev[:, (DOUT >= 6) & (DOUT <= 15)], 1).astype(np.float32),
                vout=best.astype(np.float32), vin=vin.astype(np.float32), vext=vext.astype(np.float32),
                ori=np.degrees(ORI[bo]).astype(np.float32), scale=np.array(SCALES)[bs].astype(np.float32), V=BV)

def lid_region(cx, cy, rfit, border, band=LIDBAND):
    """angles whose edge point or outer-annulus point (+15 px) lies above border(x) + band: the lid region (excluded)."""
    if border is None or not np.all(np.isfinite(border)): return np.zeros(360, bool)
    m = np.zeros(360, bool)
    for d in (0.0, 15.0):
        X = cx + (rfit + d) * np.cos(TH); Y = cy + (rfit + d) * np.sin(TH); m |= Y < np.polyval(border, X) + band
    return m
