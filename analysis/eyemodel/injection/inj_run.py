"""INJECTION runner: runs the analysis of record (s90_final.py + s91_loggrad.py, VERBATIM, with the FINALFIX bilinear
patch exactly as FINALFIX/code/run_fix.py applies it) on injected copies of the real video.

Only two lines of each script are swapped (asserted to occur exactly once):
  M = json.load(open(...manifest...))       -> the same manifest, restricted to the eye and the target block(s)
                                              (sensitivity runs: the window is cut short by moving stim_off_s)
  pr = subprocess.Popen(["ffmpeg", ...])    -> InjPopen: decodes the SAME segment (-ss/-t) at full frame rate as raw
                                              yuv420p, warps the luma of EVERY frame (inj_warp.warp_Y), and then either
                                              (reenc) encodes the warped segment with libx264 at the source's GOP /
                                              profile / QP and decodes it with the pipeline's own select + gray
                                              command, or (raw) converts the warped frames to gray with the same
                                              ffmpeg conversion, keeping every STEP-th frame.
Everything else (detector warm-up, settings, SAM lower lid, blinks, stuck pixels, output format) is the script's own code.

Per-frame geometry for the warp comes from the RECORD (FINALFIX gradient_gated windows: centre C, profile R -> k<=4
fit) and the lid border from LID_COVARIATE/s90border, linearly interpolated in time between analysis frames.

usage: python inj_run.py <spec.json>
spec: {"sub":..., "eye":..., "blocks":[...], "cut_off_rel_on": -5 or null, "out": dir, "clipdir": dir,
       "configs":[{"name":..., "mode":..., "A":..., "reenc":true, "window":null | [x_start, x_end, ramp_s] per block
                   given as {"block name": [xs, xe, ramp]}}], "scripts": ["s90","s91"], "keep_clips": [names]}"""
import sys, os, json, glob, copy, io, time, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import inj_warp
FFC = "D:/Komisaruk_Lab/Iris Study/FINALFIX/code"; sys.path.insert(0, FFC)
RES = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/analysis/results_2026-12-19_corrected_sync"
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX"; LIDB = "D:/Komisaruk_Lab/Iris Study/LID_COVARIATE/s90border"
_RealPopen = subprocess.Popen
# x264 settings matched to the two recorders (ffprobe + inj_qp.py on the sources):
#   LEFT  Cloner: Constrained Baseline, 30 fps, GOP 60, I/P only, 10 Mb/s CBR, mean QP I 26.5 / P 23.8
#   RIGHT Cloner: High, 60 fps, GOP 35, I/P only, 10 Mb/s, mean QP I 23.7 / P 25.5
X264 = {"LEFT": ["-c:v", "libx264", "-preset", "veryfast", "-profile:v", "baseline", "-g", "60", "-keyint_min", "60", "-sc_threshold", "0",
                 "-bf", "0", "-qp", "24", "-x264-params", "ipratio=0.73"],
        "RIGHT": ["-c:v", "libx264", "-preset", "veryfast", "-profile:v", "high", "-g", "35", "-keyint_min", "35", "-sc_threshold", "0",
                  "-bf", "0", "-qp", "25", "-x264-params", "ipratio=1.23"]}

TH = np.radians(np.arange(360.0))
HB4 = np.column_stack([np.ones(360)] + [f(k * TH) for k in range(1, 5) for f in (np.cos, np.sin)])

class Ctx: pass
CTX = Ctx()

def load_geometry(sub, eye):
    W = np.load("%s/FINALFIX_%s/gradient_gated/%s_windows.npy" % (FF, eye, sub), allow_pickle=True).item()
    L = np.load("%s/%s_%s.npy" % (LIDB, sub, eye), allow_pickle=True).item()
    G = {}
    for c, v in W.items():
        x, R, C = v['x'], v['R'], v['C']; Rh = np.full((len(x), 360), np.nan)
        for i in range(len(x)):
            m = np.isfinite(R[i])
            if m.sum() >= 90 and np.isfinite(C[i, 0]):
                co, *_ = np.linalg.lstsq(HB4[m], R[i, m], rcond=None); Rh[i] = HB4 @ co
        bd = None
        if c in L and len(L[c]['x']) == len(x) and np.allclose(L[c]['x'], x):
            cols = L[c]['cols']; M = L[c]['M']; bd = M[:, [cols.index('ba'), cols.index('bb'), cols.index('bc')]]
        G[c] = dict(x=x, cx=C[:, 0], cy=C[:, 1], Rh=Rh, border=bd, block=v['block'])
    return G

def geom_at(g, xq):
    """centre, Rh, border at LabChart time xq: linear interpolation between valid record samples <= 0.25 s apart"""
    x = g['x']; ok = np.isfinite(g['cx']) & np.isfinite(g['Rh'][:, 0])
    j = np.searchsorted(x, xq); cand = [k for k in (j - 1, j) if 0 <= k < len(x)]
    lo = [k for k in range(max(0, j - 3), j) if ok[k]]; hi = [k for k in range(j, min(len(x), j + 3)) if ok[k]]
    bd = None
    if g['border'] is not None and cand:
        kb = min(cand, key=lambda k: abs(x[k] - xq))
        if abs(x[kb] - xq) <= 0.25 and np.all(np.isfinite(g['border'][kb])): bd = g['border'][kb]
    if lo and hi and x[hi[0]] - x[lo[-1]] <= 0.45:
        a, b = lo[-1], hi[0]; f = 0.0 if x[b] == x[a] else (xq - x[a]) / (x[b] - x[a])
        return (1 - f) * g['cx'][a] + f * g['cx'][b], (1 - f) * g['cy'][a] + f * g['cy'][b], (1 - f) * g['Rh'][a] + f * g['Rh'][b], bd
    near = [k for k in lo[-1:] + hi[:1] if abs(x[k] - xq) <= 0.1]
    if near:
        k = near[0]; return g['cx'][k], g['cy'][k], g['Rh'][k], bd
    return None

def amp_at(cfg, block_name, xq):
    A = float(cfg['A']); win = cfg.get('window')
    if not win: return A
    if block_name not in win: return 0.0
    xs, xe, ramp = win[block_name]
    if xq < xs - ramp or xq > xe + ramp: return 0.0
    if xq < xs: return A * 0.5 * (1 - np.cos(np.pi * (xq - xs + ramp) / ramp))
    if xq > xe: return A * 0.5 * (1 + np.cos(np.pi * (xq - xe) / ramp))
    return A

class _Out:
    def __init__(self, b): self.b = io.BytesIO(b)
    def read(self, n): return self.b.read(n)
class InjPopen:
    """stands in for the pipeline's frame-reading ffmpeg Popen"""
    def __init__(self, cmd, stdout=None, **kw):
        args = list(cmd); ss = float(args[args.index("-ss") + 1]); dur = float(args[args.index("-t") + 1]); f = args[args.index("-i") + 1]
        vf = args[args.index("-vf") + 1]; STEP = int(vf.split("\\,")[1].split(")")[0])
        cfg = CTX.cfg; key = (cfg['name'], f, round(ss, 6), round(dur, 6))
        if key not in CTX.cache: CTX.cache[key] = self._make(f, ss, dur, STEP, cfg)
        self.stdout = _Out(CTX.cache[key]); self.returncode = 0
    def wait(self): return 0
    def _make(self, f, ss, dur, STEP, cfg):
        t_start = time.time()
        fname = os.path.basename(f); R = CTX.rec; fps = R['fps']
        part = [p for p in R['parts'] if p['file'] == fname][0]; a = ss + part['first_frame'] / fps
        blk = [b for b in CTX.blocks if b['_v0'] - 1e-6 <= a <= b['_v1'] + 1e-6][0]; g = CTX.geom[blk['name']]
        Wd = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", f],
                                capture_output=True, text=True).stdout.split()[0]); Hd = 1080; fs = Wd * Hd * 3 // 2
        dec = _RealPopen(["ffmpeg", "-v", "error", "-threads", "1", "-ss", "%.6f" % ss, "-t", "%.6f" % dur, "-i", f, "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
        clip = os.path.join(CTX.clipdir, "%s_%s_%s_%s_%d.mp4" % (CTX.sub, CTX.eye, cfg['name'], blk['name'].replace(" ", ""), part['part']))
        if cfg['reenc']:
            enc = _RealPopen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "%dx%d" % (Wd, Hd), "-r", "%g" % fps,
                              "-i", "-", "-threads", "1"] + X264[CTX.eye] + ["-pix_fmt", "yuv420p", clip], stdin=subprocess.PIPE)
        else:
            raw_sel = []
        n = 0; nw = 0; amps = []
        while True:
            buf = dec.stdout.read(fs)
            if len(buf) < fs: break
            t = a + n / fps; xq = blk['label_s'] + (t - blk['label_frame'] / fps)
            A = amp_at(cfg, blk['name'], xq); out = buf
            if A != 0 and cfg['mode'] != "zero":
                gm = geom_at(g, xq)
                if gm is not None:
                    cx, cy, Rh, bd = gm
                    Y = np.frombuffer(buf, np.uint8, Wd * Hd).reshape(Hd, Wd)
                    Yw, info = inj_warp.warp_Y(Y, cx, cy, Rh, cfg['mode'], A, bd)
                    out = Yw.tobytes() + buf[Wd * Hd:]; nw += 1
            amps.append(A)
            if cfg['reenc']: enc.stdin.write(out)
            elif n % STEP == 0: raw_sel.append(out)
            n += 1
        dec.wait()
        if cfg['reenc']:
            enc.stdin.close(); enc.wait()
            p = _RealPopen(["ffmpeg", "-v", "error", "-threads", "1", "-i", clip, "-vf", "select=not(mod(n\\,%d))" % STEP, "-vsync", "0",
                            "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
            data = p.stdout.read(); p.wait()
            if cfg['name'] not in CTX.keep_clips: os.remove(clip)
        else:
            p = _RealPopen(["ffmpeg", "-v", "error", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "%dx%d" % (Wd, Hd), "-i", "-",
                            "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            data, _ = p.communicate(b"".join(raw_sel))
        CTX.log.append("%s %s part%d ss=%.3f dur=%.3f frames=%d warped=%d maxA=%.3f out_frames=%d %.1fs" % (
            cfg['name'], blk['name'], part['part'], ss, dur, n, nw, max(np.abs(amps)) if amps else 0, len(data) // (Wd * Hd), time.time() - t_start))
        print(CTX.log[-1], flush=True)
        return data

def manifest_fn(spec):
    M = json.load(open(os.path.join(MAN, spec['sub'] + ".json")))
    M2 = copy.deepcopy(M); recs = []
    for R in M2['recordings']:
        if R['eye'] != spec['eye'] or not R['blocks']: continue
        bl = [b for b in R['blocks'] if b['name'] in spec['blocks'] and b['on_video']]
        if not bl: continue
        for b in bl:
            if spec.get('cut_off_rel_on') is not None:
                on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
                b['stim_off_s'] = on + spec['cut_off_rel_on']
        R['blocks'] = bl; recs.append(R)
    M2['recordings'] = recs
    fps = recs[0]['fps']; CTX.rec = recs[0]; CTX.blocks = []
    for b in recs[0]['blocks']:
        on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
        off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on + 20)
        bb = dict(b); bb['_v0'] = b['label_frame'] / fps + (on - 16 - b['label_s']); bb['_v1'] = b['label_frame'] / fps + (off + 1 - b['label_s'])
        CTX.blocks.append(bb)
    return M2

def run_script(which, spec, cfg, outdir):
    # 2026-12-23 (FINALFIX/RIGHT_EYE_FIX.md): the v2 scripts (decoded-frame cache index) are the record; v1 looked the
    # RIGHT-eye blink flag up 4-16 frames late. INJ_V1=1 reproduces the runs made before this date.
    src_path = RES + ({"s90": "/s90_final.py", "s91": "/s91_loggrad.py"} if os.environ.get("INJ_V1") == "1" else {"s90": "/s90_final_v2.py", "s91": "/s91_loggrad_v2.py"})[which]
    src = open(src_path, encoding="utf-8").read()
    reps = [("analyze = ns['analyze']", "import fixgrad as _fg\n_fg.patch(ns, 'bilinear')\nanalyze = ns['analyze']"),
            ('M = json.load(open(os.path.join(MAN, sub+".json")))', "M = _INJ_MANIFEST()"),
            ('pr = subprocess.Popen(["ffmpeg"', 'pr = _INJ_POPEN(["ffmpeg"')]
    for a_, b_ in reps:
        assert src.count(a_) == 1, (which, a_); src = src.replace(a_, b_)
    os.makedirs(outdir, exist_ok=True)
    os.environ['EYE'] = spec['eye']; os.environ['LID'] = 'margin'; os.environ['LOWER'] = 'sam' if spec['eye'] == 'LEFT' else 'off'
    sys.argv = [src_path, spec['sub'], outdir]
    ns = {"__name__": "__main__", "__file__": src_path, "_INJ_MANIFEST": lambda: manifest_fn(spec), "_INJ_POPEN": InjPopen}
    exec(compile(src, src_path, "exec"), ns)

def main(spec_path):
    spec = json.load(open(spec_path)); CTX.sub, CTX.eye = spec['sub'], spec['eye']; CTX.clipdir = spec['clipdir']; os.makedirs(CTX.clipdir, exist_ok=True)
    CTX.geom = load_geometry(spec['sub'], spec['eye']); CTX.keep_clips = set(spec.get('keep_clips', []))
    for cfg in spec['configs']:
        CTX.cfg = cfg; CTX.cache = {}; CTX.log = []
        for which in spec.get('scripts', ["s90", "s91"]):
            od = os.path.join(spec['out'], cfg['name'], which)
            if os.path.exists(os.path.join(od, spec['sub'] + "_log.txt")): print("skip", cfg['name'], which, flush=True); continue
            t0 = time.time(); run_script(which, spec, cfg, od)
            open(os.path.join(od, "_inj_log.txt"), "w").write("\n".join(CTX.log) + "\n%s %.1fs\n" % (which, time.time() - t0))
            print("done", spec['sub'], spec['eye'], cfg['name'], which, "%.1fs" % (time.time() - t0), flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
