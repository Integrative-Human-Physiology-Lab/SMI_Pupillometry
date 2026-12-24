"""lash_synth/ls_real.py -- LOCAL inference of the synthetic-trained LashNet / LashFree on real frames + raw-pixel check figures.
Nothing here leaves the machine. Valentin's SANITY features are not read.
  BN_070622 LEFT: montecarlo_v2/frames/g<raw>.png (picture px 1451 x 1080 = raw x - 235), f531 = raw 48686, neighbours 48683-48689;
                  input triplet (raw - 1, raw, raw + 1).
  WT_05182022 LEFT ('L Scratch' window, PUPIL_POSTERIOR/cache/WT_L_orig.npy, 300 x 544 x 544 crop px, 30 fps): the 295 deg lash
                  crosses the upper pupil edge in window frames 0..~246; later frames are the clear reference.
Outputs (LASH_SYNTH/real/<rec>/): <tag>_lash.npz with alpha, shadow_grey, refl_grey, theta (rad, [0, pi), x right / y down,
0 = horizontal; the montecarlo_v2 orient convention), conf (alpha-weighted orientation coherence), lashfree (grey), edges;
figures <tag>_check.png; strokes (initial clumps) init_strokes_<tag>.json.
    python ls_real.py [--gpu] [--weights latest]"""
import os, sys, json, math, argparse, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
IS = "D:/Komisaruk_Lab/Iris Study/"; OUT = IS + "LASH_SYNTH/real/"
ap = argparse.ArgumentParser(); ap.add_argument("--gpu", action="store_true"); ap.add_argument("--weights", default="latest"); ap.add_argument("--only", default="")
a = ap.parse_args()
if a.gpu:
    import ls_gpu; ls_gpu.acquire("real inference")
import torch, torch.nn.functional as F, cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import ls_nets as N
dev = "cuda" if a.gpu else "cpu"; torch.set_num_threads(6)
A = N.LashNet(pretrained=False).to(dev).eval(); A.load_state_dict(torch.load(IS + f"LASH_SYNTH/weights/lashnet_{a.weights}.pt", map_location=dev, weights_only=True))
B = N.LashFree().to(dev).eval(); B.load_state_dict(torch.load(IS + f"LASH_SYNTH/weights/lashfree_{a.weights}.pt", map_location=dev, weights_only=True))
TH = np.deg2rad(np.arange(0, 360, 1.0))

def infer(tri):
    x = torch.tensor(np.stack(tri), dtype=torch.float32, device=dev)[None]
    def fn(t):
        with torch.no_grad():
            oa = A(t); ob = B(t)
        return dict(alpha=oa["alpha"], shadow=oa["shadow"] * N.SH_SCALE, refl=oa["refl"] * N.RF_SCALE, ocos=oa["ocos"], osin=oa["osin"], lashfree=ob["lashfree"])
    o = N.tile_apply(fn, x, tile=512, ov=96)
    o = {k: v.cpu().numpy() for k, v in o.items()}
    o["theta"] = (0.5 * np.arctan2(o["osin"], o["ocos"])) % np.pi
    o["conf"] = np.clip(np.hypot(o["ocos"], o["osin"]), 0, 1) * o["alpha"]
    return o

def sample_line(img, c, th, r):
    x = c[0] + np.cos(th)[:, None] * r[None]; y = c[1] + np.sin(th)[:, None] * r[None]
    return cv2.remap(img.astype(np.float32), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def radial_edge(img, c, rprior, hw=30.0):
    """the same plain detector as ls_eval (max positive radial derivative, 1.2 px smoothing, parabolic peak), searched within
    +-30 px of the dark-blob equivalent radius (no truth on real frames)"""
    r = np.arange(rprior - hw, rprior + hw, 0.25); s = sample_line(img, c, TH, r)
    k = np.exp(-0.5 * (np.arange(-6, 7) * 0.25 / 1.2) ** 2); k /= k.sum(); s = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, s)
    d = np.gradient(s, axis=1); d[:, :8] = -1e9; d[:, -8:] = -1e9; j = np.argmax(d, 1); out = r[j].copy()
    ok = (j > 0) & (j < len(r) - 1); jj = j[ok]; ym, y0, yp = d[ok, jj - 1], d[ok, jj], d[ok, jj + 1]; den = ym - 2 * y0 + yp
    out[ok] = r[jj] + 0.25 * np.where(np.abs(den) > 1e-9, 0.5 * (ym - yp) / den, 0)
    return out

def pupil_centre(img, guess=None, rad=None):
    """dark-blob centre: threshold at the 2nd percentile + 12 grey within the ROI, largest component, centroid and equivalent radius"""
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2)
    m = np.zeros_like(g, bool)
    if guess is not None: yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]; roi = np.hypot(xx - guess[0], yy - guess[1]) < rad
    else: roi = np.ones_like(m)
    thr = np.percentile(g[roi], 2) + 12; m = (g < thr) & roi
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8)); k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    return cen[k], math.sqrt(st[k, cv2.CC_STAT_AREA] / math.pi)

def strokes(alpha, theta, thr_seed=0.5, thr=0.25, step=2.0, min_len=25):
    """initial clumps: greedy ridge tracing along the predicted orientation from alpha maxima (NMS 9 px)"""
    h, w = alpha.shape; am = cv2.dilate(alpha, np.ones((9, 9), np.uint8)); seeds = np.argwhere((alpha >= am - 1e-6) & (alpha > thr_seed))
    seeds = seeds[np.argsort(-alpha[seeds[:, 0], seeds[:, 1]])]; used = np.zeros_like(alpha, bool); out = []
    for y, x in seeds:
        if used[y, x]: continue
        line = []
        for sgn in (1, -1):
            px, py = float(x), float(y); t0 = theta[y, x]; d0 = np.array([math.cos(t0), math.sin(t0)]) * sgn; pts = []
            for _ in range(400):
                ix, iy = int(round(px)), int(round(py))
                if not (0 <= ix < w and 0 <= iy < h) or alpha[iy, ix] < thr: break
                t = theta[iy, ix]; d = np.array([math.cos(t), math.sin(t)]); d = d if d @ d0 >= 0 else -d
                if d @ d0 < math.cos(math.radians(30)): break
                pts.append((px, py)); d0 = d; px += step * d[0]; py += step * d[1]
            line = (pts[::-1] if sgn == -1 else pts) if not line else (pts[::-1][:-1] + line if sgn == -1 else line)
        if len(line) * step < min_len: continue
        P = np.array(line)
        for qx, qy in P: cv2.circle(used.view(np.uint8), (int(qx), int(qy)), 4, 1, -1)
        out.append(dict(points=[[round(float(u), 1), round(float(v), 1)] for u, v in P], mean_alpha=float(np.mean([alpha[int(v), int(u)] for u, v in P]))))
    return out

def figure(tag, img, o, c, r_raw, r_lf, zoom, path, title):
    """raw | alpha + orientation | lash-removed | edges before (red) / after (green), all raw pixels, nearest; row 2 = zoom x3"""
    th = o["theta"]; hsv = np.stack([th / np.pi, np.ones_like(th), np.clip(o["alpha"] * 1.4, 0, 1)], -1); rgb = hsv_to_rgb(hsv)
    x0, y0, x1, y1 = zoom
    fig, ax = plt.subplots(2, 4, figsize=(24, 12))
    for row, (sl, ttl) in enumerate(((np.s_[:, :], "full"), (np.s_[y0:y1, x0:x1], f"zoom x={x0}-{x1}, y={y0}-{y1}"))):
        ims = [(img, "gray", f"RAW ({ttl})"), (rgb, None, "LashNet alpha (brightness) x orientation (hue)"), (o["lashfree"], "gray", "LashFree (lash-removed)"), (img, "gray", "edges: red = plain on RAW, green = plain on lash-removed")]
        for k, (im, cm, tt) in enumerate(ims):
            A_ = ax[row, k]; sub = im[sl]; A_.imshow(sub, cmap=cm, vmin=0 if cm else None, vmax=255 if cm else None, interpolation="nearest", extent=None)
            A_.set_title(tt, fontsize=10); A_.set_xticks([]); A_.set_yticks([])
            if k == 3:
                ox, oy = (0, 0) if row == 0 else (x0, y0)
                A_.plot(c[0] + np.cos(TH) * r_raw - ox, c[1] + np.sin(TH) * r_raw - oy, "r.", ms=2 if row == 0 else 5)
                A_.plot(c[0] + np.cos(TH) * r_lf - ox, c[1] + np.sin(TH) * r_lf - oy, "g.", ms=2 if row == 0 else 5)
                A_.set_xlim(-0.5, sub.shape[1] - 0.5); A_.set_ylim(sub.shape[0] - 0.5, -0.5)
    fig.suptitle(title, fontsize=11); fig.tight_layout(); fig.savefig(path, dpi=60); plt.close(fig)

summary = {}
# ------------------------------------------------------------------ BN_070622 LEFT around f531
if a.only in ("", "BN"):
    FR = IS + "LASH_MATCH/montecarlo_v2/frames/g%d.png"; od = OUT + "BN_070622_L/"; os.makedirs(od, exist_ok=True)
    rd = lambda g: cv2.imread(FR % g, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    res = {}
    c0, r0 = pupil_centre(rd(48686))
    for g in range(48683, 48690):
        img = rd(g); o = infer([rd(g - 1), img, rd(g + 1)])
        c, req = pupil_centre(img, c0, 1.6 * r0); rr = radial_edge(img, c, req); rl = radial_edge(o["lashfree"], c, req)
        xs, ys = (c[0] + np.cos(TH) * rr).astype(int).clip(0, img.shape[1] - 1), (c[1] + np.sin(TH) * rr).astype(int).clip(0, img.shape[0] - 1)
        al = o["alpha"][ys, xs]
        st = strokes(o["alpha"], o["theta"])
        np.savez_compressed(od + f"g{g}_lash.npz", alpha=o["alpha"].astype(np.float32), shadow_grey=o["shadow"].astype(np.float16), refl_grey=o["refl"].astype(np.float16),
                            theta=o["theta"].astype(np.float32), conf=o["conf"].astype(np.float32), lashfree=o["lashfree"].astype(np.float32),
                            pupil_c=c, r_raw=rr, r_lashfree=rl, theta_deg=np.rad2deg(TH), alpha_at_edge=al)
        json.dump(dict(coords="picture px (raw x - 235), x right, y down", frame_raw=g, strokes=st), open(od + f"init_strokes_g{g}.json", "w"))
        yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]; inner = np.hypot(xx - c[0], yy - c[1]) < 0.8 * req
        res[g] = dict(c=c, rr=rr, rl=rl, al=al, n_strokes=len(st), pupil_alpha=float(o["alpha"][inner].mean()))
        if g == 48686:      # HELD-OUT test on Valentin's confirmed sanity features (read here only; never used in training)
            sf = json.load(open(IS + "LASH_MATCH/SANITY/sanity_features.json")); san = []
            for ft in sf["features"]:
                if int(ft.get("frame", -1)) != 48686 or not ft.get("polyline_picture_px"): continue
                P = np.array(ft["polyline_picture_px"], float); xi, yi = P[:, 0].round().astype(int).clip(0, 1450), P[:, 1].round().astype(int).clip(0, 1079)
                tang = np.arctan2(np.gradient(P[:, 1]), np.gradient(P[:, 0])) % np.pi; d = np.abs(((o["theta"][yi, xi] - tang) + np.pi / 2) % np.pi - np.pi / 2)
                # control: the same polyline shifted 12 px along its normal (off the hair)
                nrm = np.stack([-np.sin(tang), np.cos(tang)], -1); Q = P + 12 * nrm; xq, yq = Q[:, 0].round().astype(int).clip(0, 1450), Q[:, 1].round().astype(int).clip(0, 1079)
                san.append(dict(id=ft["id"], n=len(P), alpha_median=float(np.median(o["alpha"][yi, xi])), frac_alpha_gt_0_3=float(np.mean(o["alpha"][yi, xi] > 0.3)),
                                orient_err_deg_median=float(np.rad2deg(np.median(d))), control_shift12_alpha_median=float(np.median(o["alpha"][yq, xq]))))
            summary["BN_sanity_heldout"] = san; print("sanity", san, flush=True)
        if g == 48686 or g in (48683, 48689):
            zx, zy = int(c[0] - 1.5 * req), int(c[1] - 1.7 * req)
            figure("BN", img, o, c, rr, rl, (max(0, zx), max(0, zy), min(1451, zx + int(3 * req)), min(1080, zy + int(1.6 * req))), od + f"g{g}_check.png",
                   f"BN_070622 LEFT raw {g} ({'f531' if g == 48686 else 'neighbour'}): synthetic-trained LashNet / LashFree, local CPU/GPU inference")
        print("BN", g, "strokes", len(st), "alpha max %.2f" % o["alpha"].max(), flush=True)
    # consistency: per angle, the lash-removed edge across the 7 frames vs the clear-angle behaviour
    R = np.stack([res[g]["rr"] for g in res]); L = np.stack([res[g]["rl"] for g in res]); AL = np.stack([res[g]["al"] for g in res])
    under = AL.max(0) > 0.3; clear = AL.max(0) < 0.05
    summary["BN"] = dict(frames=list(res), n_angles_under_lash=int(under.sum()), n_angles_clear=int(clear.sum()),
                         raw_minus_lf_under_px=float(np.median((R - L)[:, under])) if under.any() else None, raw_minus_lf_clear_px=float(np.median((R - L)[:, clear])),
                         temporal_sd_raw_under=float(np.median(R[:, under].std(0))) if under.any() else None, temporal_sd_lf_under=float(np.median(L[:, under].std(0))) if under.any() else None,
                         temporal_sd_raw_clear=float(np.median(R[:, clear].std(0))), temporal_sd_lf_clear=float(np.median(L[:, clear].std(0))),
                         strokes={str(g): res[g]["n_strokes"] for g in res}, pupil_interior_alpha_mean={str(g): round(res[g]["pupil_alpha"], 3) for g in res})
# ------------------------------------------------------------------ WT_05182022 LEFT, the 295 deg lash
if a.only in ("", "WT"):
    V = np.load(IS + "PUPIL_POSTERIOR/cache/WT_L_orig.npy", mmap_mode="r"); od = OUT + "WT_051822_L/"; os.makedirs(od, exist_ok=True)
    c0 = np.array([275.96, 275.76]); r0 = 140.3                                                     # PUPIL_POSTERIOR/runs/WT_L/ref.json
    lash_fr, clear_fr = [12, 60, 120, 180, 240], [264, 276, 288]
    res = {}
    for f in lash_fr + clear_fr:
        img = V[f].astype(np.float32); o = infer([V[f - 1].astype(np.float32), img, V[min(f + 1, 299)].astype(np.float32)])
        c, req = pupil_centre(img, c0, 1.5 * r0); rr = radial_edge(img, c, req); rl = radial_edge(o["lashfree"], c, req)
        xs, ys = (c[0] + np.cos(TH) * rr).astype(int).clip(0, 543), (c[1] + np.sin(TH) * rr).astype(int).clip(0, 543)
        yy, xx = np.mgrid[:544, :544]; inner = np.hypot(xx - c[0], yy - c[1]) < 0.8 * req
        res[f] = dict(c=c, req=req, rr=rr, rl=rl, al=o["alpha"][ys, xs], pupil_alpha=float(o["alpha"][inner].mean()))
        st = strokes(o["alpha"], o["theta"])
        np.savez_compressed(od + f"w{f:03d}_lash.npz", alpha=o["alpha"].astype(np.float32), shadow_grey=o["shadow"].astype(np.float16), refl_grey=o["refl"].astype(np.float16),
                            theta=o["theta"].astype(np.float32), conf=o["conf"].astype(np.float32), lashfree=o["lashfree"].astype(np.float32),
                            pupil_c=c, r_raw=rr, r_lashfree=rl, theta_deg=np.rad2deg(TH), alpha_at_edge=res[f]["al"])
        json.dump(dict(coords="WT_L crop px of PUPIL_POSTERIOR/cache/WT_L_orig.npy (544 x 544), x right, y down", window_frame=f, strokes=st), open(od + f"init_strokes_w{f:03d}.json", "w"))
        zx, zy = int(c[0] - 0.2 * req), int(c[1] - 1.5 * req)
        figure("WT", img, o, c, rr, rl, (max(0, zx), max(0, zy), min(544, zx + int(1.6 * req)), min(544, zy + int(1.0 * req))), od + f"w{f:03d}_check.png",
               f"WT_05182022 LEFT, L Scratch window frame {f} ({'lash crossing at 277-301 deg' if f in lash_fr else 'clear reference'}): synthetic-trained nets, local inference")
        print("WT", f, "alpha max %.2f" % o["alpha"].max(), flush=True)
    sec = (np.rad2deg(TH) >= 277) & (np.rad2deg(TH) <= 301); oth = ~sec & ((np.rad2deg(TH) > 200) & (np.rad2deg(TH) < 340) | (np.rad2deg(TH) < 160))
    ref = np.median(np.stack([res[f]["rr"] for f in clear_fr]), 0)
    def rel(r, f):            # remove the overall pupil-size change between the frame and the clear reference (median over clear angles)
        return r - ref - np.median((r - ref)[oth])
    summary["WT"] = dict(lash_frames=lash_fr, clear_frames=clear_fr,
                         sector_277_301_raw_minus_ref_px=[float(np.median(rel(res[f]["rr"], f)[sec])) for f in lash_fr],
                         sector_277_301_lashfree_minus_ref_px=[float(np.median(rel(res[f]["rl"], f)[sec])) for f in lash_fr],
                         other_angles_lashfree_minus_ref_px=[float(np.median(np.abs(rel(res[f]["rl"], f)[oth]))) for f in lash_fr],
                         alpha_at_edge_in_sector=[float(np.median(res[f]["al"][sec])) for f in lash_fr],
                         pupil_interior_alpha_mean={str(f): round(res[f]["pupil_alpha"], 3) for f in res})
json.dump(summary, open(OUT + "real_summary.json", "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
print(json.dumps(summary, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
