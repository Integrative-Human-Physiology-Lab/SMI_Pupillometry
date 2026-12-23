"""INJECTION pictures, for checking by eye: raw vs injected crops with boundary overlays, and the map of which pixels the
warp changed (glints, lid and bright lashes must be untouched).
Frame: an analysis frame of the sensitivity window, decoded exactly as s90 decodes it (same -ss/-t, select every STEP-th).
Per subject-eye, one row per mode (2 px): [raw crop | injected crop (warp only) | changed pixels (white) over raw, lid
border yellow | 4x zoom at the bump: raw with record edge (cyan dots) | injected with the pipeline's edge on the
injected run (red dots) and the truth = record edge + delta about the warp centre (yellow)].
usage: python inj_crops.py <sub> <eye> <out.png>"""
import sys, os, json, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import inj_warp, inj_run
sub, eye, outp = sys.argv[1], sys.argv[2], sys.argv[3]
I = "D:/Komisaruk_Lab/Iris Study/INJECTION"
spec = json.load(open(I + "/specs/sens_%s_%s.json" % (sub, eye))); inj_run.CTX.sub, inj_run.CTX.eye = sub, eye
inj_run.manifest_fn(spec); R = inj_run.CTX.rec; b = inj_run.CTX.blocks[0]; fps = R['fps']; STEP = int(round(fps / 5))
G = inj_run.load_geometry(sub, eye)["L Pupil"]
part = [p for p in R['parts'] if p['first_frame'] / fps <= b['_v0'] < (p['first_frame'] + p['frames']) / fps][0]
a = max(b['_v0'], part['first_frame'] / fps); e = min(b['_v1'], (part['first_frame'] + part['frames']) / fps)
f = os.path.join(inj_run.RAW, sub, part['file'])
def load_run(cfg, scr="s90", m="gradient"):
    p = "%s/sens/%s_%s/%s/%s/%s/%s_windows.npy" % (I, sub, eye, cfg, scr, m, sub)
    return list(np.load(p, allow_pickle=True).item().values())[0] if os.path.exists(p) else None
Z = load_run("raw_zero")
ok = np.where((np.isfinite(Z['R']).sum(1) > 250) & np.isfinite(Z['C'][:, 0]))[0]; k = int(ok[len(ok) // 2])
pr = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.6f" % (a - part['first_frame'] / fps), "-t", "%.6f" % (e - a), "-i", f, "-vf", "select=not(mod(n\\,%d))" % STEP,
                     "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
fs = 1920 * 1080 * 3 // 2; Y = np.frombuffer(pr[k * fs:k * fs + 1920 * 1080], np.uint8).reshape(1080, 1920)
xq = Z['x'][k]; cx, cy, Rh, bd = inj_run.geom_at(G, xq)
toG = lambda Yv: np.clip((Yv.astype(np.float32) - 16) * 255 / 219, 0, 255).astype(np.uint8)   # luma -> the pipeline's gray (display)
TH = np.radians(np.arange(360.0)); MODES = [("sec0", 2), ("sec270", 2), ("cos2", 2), ("scale", 2), ("trans0", 2)]
S = int(max(Rh) + 70); x0, y0 = int(cx - S), int(cy - S); x1, y1 = x0 + 2 * S, y0 + 2 * S
def crop(img):
    P = np.zeros((2 * S, 2 * S) + img.shape[2:], img.dtype); xa, ya = max(x0, 0), max(y0, 0); xb, yb = min(x1, 1920), min(y1, 1080)
    P[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]; return P
rows = []; Hc = 300
for mode, A in MODES:
    Yw, info = inj_warp.warp_Y(Y, cx, cy, Rh, mode, A, bd)
    g0 = cv2.cvtColor(toG(Y), cv2.COLOR_GRAY2BGR); g1 = cv2.cvtColor(toG(Yw), cv2.COLOR_GRAY2BGR)
    ch = g0.copy(); ch[Yw != Y] = (255, 255, 255)
    if bd is not None:
        xs = np.arange(0, 1920); ys = np.polyval(bd, xs).astype(int); m = (ys >= 0) & (ys < 1080)
        for X_, Y_ in zip(xs[m], ys[m]): cv2.circle(ch, (int(X_), int(Y_)), 1, (0, 255, 255), -1)
    tiles = [cv2.resize(crop(t), (Hc, Hc), interpolation=cv2.INTER_AREA) for t in (g0, g1, ch)]
    # zoom at the bump / mode's max displacement
    d = inj_warp.delta_profile(mode, A, Rh) if not mode.startswith("trans") else A * np.cos(TH)
    # zoom where the injected move is largest AMONG angles the record measured on this frame (glint / lid angles have no edge)
    okA = np.isfinite(Z['R'][k]) & np.roll(np.isfinite(Z['R'][k]), 12) & np.roll(np.isfinite(Z['R'][k]), -12)
    score = np.where(okA, np.abs(d), -1); ang = int(np.argmax(score))
    V = load_run("raw_%s_2" % mode)
    ex, ey = cx + Rh[ang] * np.cos(TH[ang]), cy + Rh[ang] * np.sin(TH[ang]); h = 18; Z4 = 8
    zx0, zy0 = int(ex - h), int(ey - h)
    def zoom(gimg, pts):
        z = cv2.resize(gimg[zy0:zy0 + 2 * h, zx0:zx0 + 2 * h], (2 * h * Z4, 2 * h * Z4), interpolation=cv2.INTER_NEAREST)
        for (px, py, col) in pts:
            for X_, Y_ in zip(px, py):
                u, v = (X_ - zx0 + 0.5) * Z4, (Y_ - zy0 + 0.5) * Z4
                if 0 <= u < z.shape[1] and 0 <= v < z.shape[0]: cv2.circle(z, (int(u), int(v)), 3, col, -1)
        return cv2.resize(z, (Hc, Hc), interpolation=cv2.INTER_NEAREST)
    aa = np.arange(ang - 12, ang + 13) % 360
    r0 = Z['R'][k][aa]; c0 = Z['C'][k]
    p0 = (c0[0] + r0 * np.cos(TH[aa]), c0[1] + r0 * np.sin(TH[aa]), (255, 255, 0))
    tr = (c0[0] + (r0 + d[aa]) * np.cos(TH[aa]), c0[1] + (r0 + d[aa]) * np.sin(TH[aa]), (0, 255, 255)) if not mode.startswith("trans") else \
         (c0[0] + r0 * np.cos(TH[aa]) + A, c0[1] + r0 * np.sin(TH[aa]), (0, 255, 255))
    pts1 = [tr]
    if V is not None:
        r1 = V['R'][k][aa]; c1 = V['C'][k]; pts1.append((c1[0] + r1 * np.cos(TH[aa]), c1[1] + r1 * np.sin(TH[aa]), (0, 0, 255)))
    tiles += [zoom(g0, [p0]), zoom(g1, pts1)]
    row = np.hstack(tiles); cv2.putText(row, "%s %.0f px (zoom at %d deg)" % (mode, A, ang), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    rows.append(row)
img = np.vstack(rows); cv2.putText(img, "%s %s frame %d x=%.2f | raw | injected (warp only) | changed px (white), lid border (yellow) | 8x raw + record edge (cyan) | 8x injected + pipeline edge (red) + truth (yellow)" % (sub, eye, k, xq),
                                   (5, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
cv2.imwrite(outp, img); print(outp, img.shape)
