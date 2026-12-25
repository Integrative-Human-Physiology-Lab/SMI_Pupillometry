"""lash_synth/ls_eval.py -- validation on HELD-OUT synthetic sequences against the TRUE pupil contour (GPU, lock).
  1. pupil-edge bias / error under lashes, by lash alpha at the true edge point: plain radial edge detector on the raw frame vs the same
     detector on LashFree's output vs on the noise-free lash-free truth; plus 'plain + drop points where LashNet alpha > 0.3' (occluder
     masking, the PUPIL_LASHAWARE use);
  2. injection: a known pupil shape change (cos 2theta ellipticity, or a sector bump placed under the lashes) between two otherwise
     identical renders must be recovered unbiased;
  3. no hallucination: on lash-free sequences LashFree must leave the edge where it is;
  4. LashNet layers vs truth (alpha MAE / IoU, orientation error, shadow / reflection MAE), and the pretrained EyelashNet zero-shot.
Held-out seeds (9e6+) never occur in training (training seeds are 1e6 + step * bs + i < 9e6).
    python ls_eval.py --n 120 --ninj 40 [--size 576] [--weights latest]"""
import os, sys, json, math, time, argparse, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.environ.get("LS_OUT", "D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/")
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=120); ap.add_argument("--ninj", type=int, default=40); ap.add_argument("--nfree", type=int, default=20)
ap.add_argument("--size", type=int, default=576); ap.add_argument("--inj_delta", default="-1.5,6", help="injection eyes: upper margin elevation above the pupil top, deg (lo,hi)"); ap.add_argument("--tag", default=""); ap.add_argument("--weights", default="latest"); ap.add_argument("--figs", type=int, default=6)
a = ap.parse_args()
import ls_gpu; ls_gpu.acquire("eval")
import torch, torch.nn.functional as F, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import ls_scene as LS, ls_nets as N
_tex = "D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/external/popeye_floor_tex.npz"
if os.path.exists(_tex): LS.FLOOR_TEX = torch.tensor(np.load(_tex)["tex"].astype(np.float32))      # same sensor-floor bank as training (v3)
dev = "cuda"; VD = OUT + "validation/"; os.makedirs(VD, exist_ok=True)
A = N.LashNet(pretrained=False).to(dev).eval(); A.load_state_dict(torch.load(OUT + f"weights/lashnet_{a.weights}.pt", map_location=dev, weights_only=True))
B = N.LashFree().to(dev).eval(); B.load_state_dict(torch.load(OUT + f"weights/lashfree_{a.weights}.pt", map_location=dev, weights_only=True))
A0 = N.LashNet(pretrained=True).to(dev).eval()                                                # EyelashNet zero-shot (alpha channel only)
TH = np.deg2rad(np.arange(0, 360, 2.0))

def val_params(seed, lashes=True, delta=(-1.5, 6)):
    rng = np.random.default_rng(seed); p = LS.sample_params(rng)
    # put the upper margin just above the pupil top so that lashes cross the pupil edge (the case under study)
    Rl = p["Rs"] + p["skin_t"]; top = p["pitch"] + math.degrees(math.asin(min(0.99, (p["rp"] + 0.5) / Rl)))
    p["U0"] = top - 0.6 * p["pitch"] + rng.uniform(*delta); p["lid_v"] = float(rng.normal(0, 30))
    p["rp"] = min(p["rp"], 3.2)
    if not lashes: p["lash"] = dict(strands=[], clumps=[], strays=[])
    return p, rng

def window_on_pupil(p, size):
    x0, y0 = LS.lash_window(p, np.random.default_rng(0), size, size, "pupil"); return x0, y0

def sample_line(img, c, th, r):
    """bilinear samples of img (h, w) along rays: c (2,) px, th (T,), r (R,) -> (T, R)"""
    h, w = img.shape; x = c[0] + np.cos(th)[:, None] * r[None]; y = c[1] + np.sin(th)[:, None] * r[None]
    g = torch.tensor(np.stack([x / (w - 1) * 2 - 1, y / (h - 1) * 2 - 1], -1), dtype=torch.float32, device=img.device)[None]
    return F.grid_sample(img[None, None].float(), g, align_corners=True, mode="bilinear", padding_mode="border")[0, 0].cpu().numpy()

def true_contour(sdf, c):
    r = np.arange(0, 300, 0.25); s = sample_line(sdf, c, TH, r); out = np.full(len(TH), np.nan)
    for i in range(len(TH)):
        k = np.where((s[i, :-1] > 0) & (s[i, 1:] <= 0))[0]
        if len(k): k = k[0]; out[i] = r[k] + 0.25 * s[i, k] / (s[i, k] - s[i, k + 1])
    return out

HW = 15.0
def radial_edge(img, c, rprior):
    """plain detector: max positive radial derivative (dark pupil -> brighter iris) of the profile smoothed 1.2 px, searched within
    +-15 px of the per-angle prior radius (here: the TRUE radius, the same prior for every image -> a LOCAL edge-bias measurement,
    not a test of finding the pupil), parabolic sub-pixel peak. rprior: scalar or (len(TH),) with NaN = skip"""
    rp = np.broadcast_to(np.asarray(rprior, float), TH.shape).copy(); okp = np.isfinite(rp); rp[~okp] = np.nanmedian(rp) if okp.any() else 50.0
    off = np.arange(-HW, HW, 0.25); R = rp[:, None] + off[None]
    x = c[0] + np.cos(TH)[:, None] * R; y = c[1] + np.sin(TH)[:, None] * R; h, w = img.shape
    g = torch.tensor(np.stack([x / (w - 1) * 2 - 1, y / (h - 1) * 2 - 1], -1), dtype=torch.float32, device=img.device)[None]
    s = F.grid_sample(img[None, None].float(), g, align_corners=True, mode="bilinear", padding_mode="border")[0, 0].cpu().numpy()
    k = np.exp(-0.5 * (np.arange(-6, 7) * 0.25 / 1.2) ** 2); k /= k.sum(); s = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, s)
    d = np.gradient(s, axis=1); d[:, :8] = -1e9; d[:, -8:] = -1e9; j = np.argmax(d, 1); out = R[np.arange(len(TH)), j].copy()
    ok = (j > 0) & (j < len(off) - 1); jj = j[ok]; ym, y0, yp = d[ok, jj - 1], d[ok, jj], d[ok, jj + 1]; den = ym - 2 * y0 + yp
    out[ok] = R[ok, jj] + 0.25 * np.where(np.abs(den) > 1e-9, 0.5 * (ym - yp) / den, 0)
    out[~okp] = np.nan
    return out

def run_nets(obs):
    x = obs[None].float()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        oa = A(x); ob = B(x); oz = A0(x)
    return {k: v[0].float() for k, v in oa.items()}, ob["lashfree"][0].float(), oz["alpha"][0].float()

BINS = [0, 0.02, 0.1, 0.3, 0.6, 1.01]
rows = []; layer = dict(alpha_mae=[], alpha_mae_zero=[], iou=[], iou_zero=[], orient_deg=[], sh_mae=[], rf_mae=[], lf_mae_under=[], in_mae_under=[])
t0 = time.time()
for i in range(a.n):
    p, rng = val_params(9_000_000 + i); x0, y0 = window_on_pupil(p, a.size)
    o = LS.render_seq(p, x0, y0, a.size, a.size, dev=dev, noise_seed=9_000_000 + i)
    oa, lf, az0 = run_nets(o["obs"]); obs = o["obs"][1]
    pos = (o["sdf"] > 0).float();
    if pos.sum() < 50: continue
    yy, xx = torch.meshgrid(torch.arange(a.size, device=dev), torch.arange(a.size, device=dev), indexing="ij")
    c = np.array([float((xx * pos).sum() / pos.sum()), float((yy * pos).sum() / pos.sum())])
    rt = true_contour(o["sdf"], c); rpr = np.nanmedian(rt)
    if not np.isfinite(rpr) or rpr < 20: continue
    det = {"plain": radial_edge(obs, c, rt), "lashfree_net": radial_edge(lf, c, rt), "truth_lashfree": radial_edge(o["lashfree"], c, rt)}
    xs, ys = c[0] + np.cos(TH) * rt, c[1] + np.sin(TH) * rt
    def at(m, xs=xs, ys=ys):
        g = torch.tensor(np.stack([np.nan_to_num(xs) / (a.size - 1) * 2 - 1, np.nan_to_num(ys) / (a.size - 1) * 2 - 1], -1), dtype=torch.float32, device=dev)[None, None]
        return F.grid_sample(m[None, None].float(), g, align_corners=True)[0, 0, 0].cpu().numpy()
    al_t, al_p, fi, gl = at(o["alpha"]), at(oa["alpha"]), at(o["fiss"]), at(o["lashfree"])
    for j in range(len(TH)):
        if not np.isfinite(rt[j]) or fi[j] < 0.99 or gl[j] > 235: continue                          # lid-covered or glint: not evaluated
        rows.append(dict(i=i, th=float(TH[j]), alpha=float(al_t[j]), alpha_pred=float(al_p[j]), **{k: float(v[j] - rt[j]) for k, v in det.items()}))
    # layers
    al = o["alpha"]; m = (al > 0.02) | (oa["alpha"] > 0.02)
    layer["alpha_mae"].append(float((oa["alpha"] - al).abs().mean())); layer["alpha_mae_zero"].append(float((az0 - al).abs().mean()))
    inter = ((oa["alpha"] > 0.3) & (al > 0.3)).sum(); uni = ((oa["alpha"] > 0.3) | (al > 0.3)).sum(); layer["iou"].append(float(inter / uni.clamp(min=1)))
    inter = ((az0 > 0.3) & (al > 0.3)).sum(); uni = ((az0 > 0.3) | (al > 0.3)).sum(); layer["iou_zero"].append(float(inter / uni.clamp(min=1)))
    w = (al > 0.3).float()
    if w.sum() > 20:
        dth = 0.5 * torch.atan2(oa["osin"], oa["ocos"]) - 0.5 * torch.atan2(o["osin"], o["ocos"]); dth = torch.atan2(torch.sin(2 * dth), torch.cos(2 * dth)) / 2
        layer["orient_deg"].append(float((dth.abs() * w).sum() / w.sum() * 57.3))
    layer["sh_mae"].append(float((oa["shadow"] * N.SH_SCALE - o["shadow"]).abs().mean())); layer["rf_mae"].append(float((oa["refl"] * N.RF_SCALE - o["refl"]).abs().mean()))
    u = (al > 0.1).float()
    if u.sum() > 20: layer["lf_mae_under"].append(float(((lf - o["lashfree"]).abs() * u).sum() / u.sum())); layer["in_mae_under"].append(float(((obs - o["lashfree"]).abs() * u).sum() / u.sum()))
    if i < a.figs:
        fig, ax = plt.subplots(2, 3, figsize=(15, 10))
        th_p = 0.5 * np.arctan2(oa["osin"].cpu().numpy(), oa["ocos"].cpu().numpy())
        from matplotlib.colors import hsv_to_rgb
        hsv = np.stack([(th_p % np.pi) / np.pi, np.ones_like(th_p), np.clip(oa["alpha"].cpu().numpy() * 1.5, 0, 1)], -1)
        for A_, im, ttl, cm in ((ax[0, 0], obs, "synthetic frame t (raw)", "gray"), (ax[0, 1], oa["alpha"], "LashNet alpha", "magma"), (ax[0, 2], al, "TRUE alpha", "magma"),
                                (ax[1, 0], lf, "LashFree output", "gray"), (ax[1, 1], o["lashfree"], "TRUE lash-free", "gray")):
            A_.imshow(im.cpu().numpy() if torch.is_tensor(im) else im, cmap=cm, vmin=0, vmax=255 if cm == "gray" else 1, interpolation="nearest"); A_.set_title(ttl); A_.axis("off")
        ax[1, 2].imshow(hsv_to_rgb(hsv)); ax[1, 2].set_title("LashNet orientation (hue) x alpha"); ax[1, 2].axis("off")
        for A_ in (ax[0, 0], ax[1, 0], ax[1, 1]):
            A_.plot(c[0] + np.cos(TH) * rt, c[1] + np.sin(TH) * rt, "c.", ms=1)
        ax[0, 0].plot(c[0] + np.cos(TH) * det["plain"], c[1] + np.sin(TH) * det["plain"], "r.", ms=2)
        ax[1, 0].plot(c[0] + np.cos(TH) * det["lashfree_net"], c[1] + np.sin(TH) * det["lashfree_net"], "r.", ms=2)
        fig.suptitle(f"held-out synthetic {i}: cyan = TRUE pupil contour, red = plain edge detector (top: raw; bottom: on LashFree)"); fig.tight_layout()
        fig.savefig(VD + f"val_example_{i:03d}.png", dpi=70); plt.close(fig)
    ls_gpu.between()
print(f"edge set: {len(rows)} contour points, {time.time() - t0:.0f}s", flush=True)

def summarise(rows, keys):
    out = {}
    al = np.array([r["alpha"] for r in rows])
    for b0, b1 in zip(BINS[:-1], BINS[1:]):
        sel = (al >= b0) & (al < b1); d = {}
        for k in keys:
            e = np.array([r[k] for r in rows])[sel]; e = e[np.isfinite(e)]
            if len(e) == 0: continue
            d[k] = dict(n=int(len(e)), bias=float(np.mean(np.clip(e, -20, 20))), median_bias=float(np.median(e)), mae=float(np.median(np.abs(e))), p90=float(np.percentile(np.abs(e), 90)), out3=float(np.mean(np.abs(e) > 3)))
        out[f"alpha_true [{b0}, {b1})"] = d
    return out
keys = ["plain", "lashfree_net", "truth_lashfree"]
res = dict(edge_by_alpha=summarise(rows, keys))
# occluder masking: plain detector, points with predicted alpha > 0.3 dropped
al = np.array([r["alpha"] for r in rows]); ap_ = np.array([r["alpha_pred"] for r in rows]); keep = ap_ <= 0.3
res["occluder_mask"] = dict(kept_frac_where_true_alpha_gt_0p3=float(np.mean(keep[al > 0.3])) if (al > 0.3).any() else None,
                            kept_frac_where_true_alpha_lt_0p02=float(np.mean(keep[al < 0.02])),
                            plain_kept_mae=float(np.median(np.abs(np.array([r["plain"] for r in rows])[keep]))), plain_all_mae=float(np.median(np.abs([r["plain"] for r in rows]))))
res["layers"] = {k: (float(np.mean(v)) if v else None) for k, v in layer.items()}

# ---- no hallucination on lash-free sequences
hall = []
for i in range(a.nfree):
    p, rng = val_params(9_500_000 + i, lashes=False); x0, y0 = window_on_pupil(p, a.size)
    o = LS.render_seq(p, x0, y0, a.size, a.size, dev=dev, noise_seed=9_500_000 + i); oa, lf, _ = run_nets(o["obs"])
    pos = (o["sdf"] > 0).float()
    if pos.sum() < 50: continue
    yy, xx = torch.meshgrid(torch.arange(a.size, device=dev), torch.arange(a.size, device=dev), indexing="ij")
    c = np.array([float((xx * pos).sum() / pos.sum()), float((yy * pos).sum() / pos.sum())]); rt = true_contour(o["sdf"], c); rpr = np.nanmedian(rt)
    e0 = radial_edge(o["obs"][1], c, rt) - rt; e1 = radial_edge(lf, c, rt) - rt; ok = np.isfinite(e0) & np.isfinite(e1)
    hall.append(dict(plain_mae=float(np.median(np.abs(e0[ok]))), net_mae=float(np.median(np.abs(e1[ok]))), shift=float(np.median(e1[ok] - e0[ok])),
                     max_alpha_pred=float(oa["alpha"].max()), mean_alpha_pred=float(oa["alpha"].mean()), lf_change_grey=float((lf - o["obs"][1]).abs().mean())))
res["lash_free_sequences"] = {k: float(np.mean([h[k] for h in hall])) for k in hall[0]} if hall else None

# ---- injection (v3: hundreds of pairs): a known LOCAL bump placed where the lashes cross the pupil edge must be recovered unbiased.
# Per eye: render the base, find the image angle where the TRUE lash alpha on the true contour is largest (>= 0.1, eye opening), put a
# +4 % sector bump (width 0.35 rad) there (iris-plane angle = image angle + pi for the mirrored camera, gaze ignored: the bump's
# actual image position is measured, not assumed), render again with identical lashes / noise; 1 pair in 4 is a cos 2theta (+2 %).
inj = []; n_skip = 0
for i in range(a.ninj):
    p, rng = val_params(9_700_000 + i, delta=tuple(float(v) for v in a.inj_delta.split(","))); x0, y0 = window_on_pupil(p, a.size); p["sector"] = [0.0, math.pi / 2, 0.35]; p["harm"][0] = [0.0, 0.0]
    o0 = LS.render_seq(p, x0, y0, a.size, a.size, dev=dev, noise_seed=9_700_000 + i)
    pos = (o0["sdf"] > 0).float()
    if pos.sum() < 50: n_skip += 1; continue
    yy, xx = torch.meshgrid(torch.arange(a.size, device=dev), torch.arange(a.size, device=dev), indexing="ij")
    c = np.array([float((xx * pos).sum() / pos.sum()), float((yy * pos).sum() / pos.sum())]); rt0 = true_contour(o0["sdf"], c)
    xs, ys = c[0] + np.cos(TH) * rt0, c[1] + np.sin(TH) * rt0
    g = torch.tensor(np.stack([np.nan_to_num(xs) / (a.size - 1) * 2 - 1, np.nan_to_num(ys) / (a.size - 1) * 2 - 1], -1), dtype=torch.float32, device=dev)[None, None]
    alT = F.grid_sample(o0["alpha"][None, None], g, align_corners=True)[0, 0, 0].cpu().numpy(); fiT = F.grid_sample(o0["fiss"][None, None], g, align_corners=True)[0, 0, 0].cpu().numpy()
    cand = np.where((alT > 0.1) & (fiT > 0.99) & np.isfinite(rt0))[0]
    if len(cand) < 3: n_skip += 1; continue
    kind = "cos2" if i % 4 == 0 else "sector"; phi = TH[cand[np.argmax(alT[cand])]]
    q = json.loads(json.dumps(p))
    if kind == "cos2": q["harm"][0] = [0.02, float(phi + math.pi)]
    else: q["sector"] = [0.04, float(phi + math.pi), 0.35]
    o1 = LS.render_seq(q, x0, y0, a.size, a.size, dev=dev, noise_seed=9_700_000 + i)
    _, lf0, _ = run_nets(o0["obs"]); _, lf1, _ = run_nets(o1["obs"])
    rt1 = true_contour(o1["sdf"], c); dtrue = rt1 - rt0
    rec = dict(i=i, kind=kind, true_change_px=float(np.nanmax(np.abs(dtrue))), alpha_at_bump=float(alT[cand].max()), prior=p.get("lash_prior"))
    for name, f0, f1 in (("plain", o0["obs"][1], o1["obs"][1]), ("lashfree_net", lf0, lf1), ("truth_lashfree", o0["lashfree"], o1["lashfree"])):
        d = radial_edge(f1, c, rt1) - radial_edge(f0, c, rt0)
        for zone, sel in (("under_lashes", (alT > 0.1) & (fiT > 0.99)), ("clear", (alT < 0.02) & (fiT > 0.99))):
            s_ = sel & np.isfinite(d) & np.isfinite(dtrue) & (np.abs(dtrue) > 0.2)
            if s_.sum() < 3: continue
            ok = np.abs(d[s_] - dtrue[s_]) < 10
            rec[f"{name}_{zone}"] = dict(n=int(s_.sum()), gain=float(np.sum(d[s_][ok] * dtrue[s_][ok]) / max(np.sum(dtrue[s_][ok] ** 2), 1e-9)),
                                         bias_px=float(np.mean(d[s_][ok] - dtrue[s_][ok])) if ok.any() else None, outlier_frac=float(1 - ok.mean()))
    inj.append(rec); ls_gpu.between()
    if (i + 1) % 50 == 0: print(f"injection {i + 1}/{a.ninj}: {len(inj)} pairs, {n_skip} skipped", flush=True)
def boot(v, f=np.median, B=2000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 3: return None
    bs = np.random.default_rng(0).choice(v, (B, len(v))); s = np.sort([f(b) for b in bs]); return [float(s[int(0.025 * B)]), float(s[int(0.975 * B)])]
res["injection"] = {}
for kind in ("cos2", "sector"):
    for nm in ("plain", "lashfree_net", "truth_lashfree"):
        for z in ("under_lashes", "clear"):
            v = [r[f"{nm}_{z}"] for r in inj if r["kind"] == kind and f"{nm}_{z}" in r]
            if not v: res["injection"][f"{kind}|{nm}_{z}"] = None; continue
            gains = [x["gain"] for x in v]; biases = [x["bias_px"] for x in v if x["bias_px"] is not None]
            res["injection"][f"{kind}|{nm}_{z}"] = dict(n_pairs=len(v), gain_median=float(np.median(gains)), gain_ci95=boot(gains),
                                                        bias_px_median=float(np.median(biases)) if biases else None, bias_ci95=boot(biases),
                                                        outlier_frac_mean=float(np.mean([x["outlier_frac"] for x in v])))
res["injection_meta"] = dict(attempted=a.ninj, pairs=len(inj), skipped_no_lash_on_edge=n_skip)
json.dump(inj, open(VD + f"injection_pairs{a.tag}.json", "w"))
res["meta"] = dict(n_val=a.n, n_points=len(rows), size=a.size, weights=a.weights, seconds=time.time() - t0)
json.dump(res, open(VD + f"validation{a.tag}.json", "w"), indent=1); json.dump(rows, open(VD + "edge_points.json", "w"))
print(json.dumps(res, indent=1)[:6000], flush=True)
