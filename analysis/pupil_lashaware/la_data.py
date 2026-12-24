"""PUPIL_LASHAWARE data: extra injection configs for the three validation windows (pupil_posterior caches are reused for the
existing ones), the lash-preserving injection operator, and the f531 reference lid border.

New configs (INJ_LA):
  sec295w15_1   a NARROW 1-px pull (raised-cosine half width 15 deg) centred on WT LEFT's lash crossing, INJECTION operator unchanged
  sec295w15_1k  the same pull with the LASH PRESERVED: pixels of the lash (pupil_posterior's independent Hessian lash mask on the
                orig frame, +-2 px, plus its bright specks near the strand) are restored after warping, so the lash stays in front
                while the edge behind it moves (INJECTION's operator restores bright lash pixels only > 25 px inside the edge)
  scale_1       pure size (every boundary point moves proportionally, mean 1 px)       -- negative control for shape
  trans0_1      pure translation (1 px, image +x)                                       -- negative control for shape
  sec90w15_1    the narrow pull at a lash-free angle (90 deg): separates the outline's angular resolution from the lash
Same encode / decode as pupil_posterior (libx264 at the recorder's GOP / profile / QP, inj_run.X264)."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import os, sys, json, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pupil_posterior"))
import pp_data as D, pp_occluders as OC
import inj_warp, inj_run

CACHE = "D:/Komisaruk_Lab/Iris Study/PUPIL_LASHAWARE/cache"; os.makedirs(CACHE, exist_ok=True)
INJ_LA = {
    "sec295w15_1": dict(mode="sec295w15", A=1.0),
    "sec295w15_1k": dict(mode="sec295w15", A=1.0, keep_lash=True),
    "scale_1": dict(mode="scale", A=1.0),
    "trans0_1": dict(mode="trans0", A=1.0),
    "sec90w15_1": dict(mode="sec90w15", A=1.0),     # control: the same narrow pull at a lash-free angle (resolution vs lash)
}
ALL_INJ = dict(D.INJ, **INJ_LA)

def frames(w, cfg):
    if cfg == "orig" or cfg in D.INJ: return D.frames(w, cfg)
    path = "%s/%s_%s.npy" % (CACHE, w['key'], cfg)
    if os.path.exists(path): return np.load(path, mmap_mode="r")
    x0, y0, x1, y1 = D.roi(w); src = D.source_segment(w)
    Fi = injected(w, INJ_LA[cfg], src)[:, y0:y1, x0:x1]; np.save(path, Fi); return np.load(path, mmap_mode="r")

def lash_keep_mask(w, k, Forig, bpf, x0, y0, cst, rref):
    g = np.asarray(Forig[k]); bd = bpf[k] if np.all(np.isfinite(bpf[k])) else None
    pi, S, parts = OC.occlusion(g, x0, y0, bd, cst, rref, w['eye'])
    m = parts['lash'] > 0.5
    near = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return m | ((parts['speck'] > 0.5) & near)

def injected(w, c, src):
    G = inj_run.load_geometry(w['sub'], w['eye'])[w['block']]; fs = 1920 * 1080 * 3 // 2
    clip = "%s/_tmp_%s_%s.mp4" % (CACHE, w['key'], c['mode']); A = D.amp_profile(w, c); nw = 0; nk = 0
    if c.get('keep_lash'):
        rec = D.record(w); bpf = D.border_per_frame(w, rec); X0, Y0, _, _ = D.roi(w); Fo = D.frames(w, "orig")
        pref = json.load(open("%s/runs/%s/ref.json" % (D.OUT, w['key']))); cst = np.array(pref['cstar'])
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-r", "%g" % w['fps'],
                            "-i", "-", "-threads", "2"] + inj_run.X264[w['eye']] + ["-pix_fmt", "yuv420p", clip], stdin=subprocess.PIPE)
    for k in range(w['n']):
        buf = bytes(src[k]); out = buf
        gm = inj_run.geom_at(G, w['x'][k])
        if gm is not None and A[k] != 0:
            cx, cy, Rh, bd = gm; Y = np.frombuffer(buf, np.uint8, 1920 * 1080).reshape(1080, 1920)
            Yw, _ = inj_warp.warp_Y(Y, cx, cy, Rh, c['mode'], A[k], bd); Yw = Yw.copy()
            if c.get('keep_lash'):
                m = lash_keep_mask(w, k, Fo, bpf, X0, Y0, cst, pref['rref'])
                sub = Yw[Y0:Y0 + m.shape[0], X0:X0 + m.shape[1]]; sub[m] = Y[Y0:Y0 + m.shape[0], X0:X0 + m.shape[1]][m]; nk += int(m.sum())
            out = Yw.tobytes() + buf[1920 * 1080:]; nw += 1
        enc.stdin.write(out)
    enc.stdin.close(); enc.wait()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", clip, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    data = p.stdout.read(); p.wait(); os.remove(clip)
    F = np.frombuffer(data, np.uint8).reshape(-1, 1080, 1920); assert len(F) == w['n']
    print("injected %s %s: warped %d frames, kept %d lash pixels" % (w['key'], c, nw, nk), flush=True)
    return F

def truth_delta(w, cfg):
    """injected boundary move (360 record angles) and warp centre per frame; translation -> its radial projection"""
    c = ALL_INJ[cfg]; G = inj_run.load_geometry(w['sub'], w['eye'])[w['block']]; A = D.amp_profile(w, c)
    Dl = np.zeros((w['n'], 360)); Cw = np.full((w['n'], 2), np.nan); th = np.radians(np.arange(360.0))
    for k in range(w['n']):
        gm = inj_run.geom_at(G, w['x'][k])
        if gm is None: Dl[k] = np.nan; continue
        cx, cy, Rh, _ = gm; Cw[k] = cx, cy
        if c['mode'].startswith("trans"):
            phi = np.radians(float(c['mode'][5:]) if len(c['mode']) > 5 else 0.0); Dl[k] = A[k] * np.cos(th - phi)
        else: Dl[k] = 0 if c['mode'] == "zero" or A[k] == 0 else inj_warp.delta_profile(c['mode'], A[k], Rh)
    return Dl, Cw

def border_f531():
    """s90border of BN_070622 LEFT at clip frame 531 (raw 48686): L Scratch record rows 70/71 interpolated"""
    L = np.load("%s/BN_070622_LEFT.npy" % D.LIDB, allow_pickle=True).item()['L Scratch']; cols = L['cols']
    B = L['M'][:, [cols.index('ba'), cols.index('bb'), cols.index('bc')]]
    f = (48686 - 48265) / 6.0; i = int(f); a = f - i
    return (1 - a) * B[i] + a * B[i + 1]

if __name__ == "__main__":
    key = sys.argv[1]; w = D.window_info(key)
    for cfg in sys.argv[2:]:
        frames(w, cfg); print("built", key, cfg, flush=True)
