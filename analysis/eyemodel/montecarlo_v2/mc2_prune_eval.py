"""PRUNE two kinds of wrong strands and re-score the held-out frames (coordinator 2026-12-25, by eye on LIDCONTOUR_strands_ens2_s2.png).
 (1) EYE strands: the pupil and the iris / sclera below the lid are lash-free unless LashNet v3da alpha supports a lash there (frozen
     lashnet/v3da_20261224_2108/g48686_lash.npz; alpha is zeroed inside ~0.85 of the pupil radius by LashNet). A strand is pruned if its f531
     projection has > EYE_PX px inside the EYE REGION (rows > the lid-lip shadow lower edge + 5 px, mc2_lidband contours) with mean alpha
     there < ALPHA_MIN.
 (2) CONTOUR HUGGERS: mc2_lidband rule widened to 6 px / 25 deg over > 30 % of the length.
For each model: counts, and the held-out rms (48683 / 48689, lashes frozen, each frame's motion background x gain + smooth field refitted as in
mc2_fit3) and the f531 rms for: all strands / pruned / and the no-lash control. -> REVIEW/prune_eval.json, REVIEW/PRUNE_strands_<model>.png"""
import os, sys, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("prune + held-out re-score")
import numpy as np, torch, cv2, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo"))
import mc_geom as MG
import mc2_scene as SC, mc2_render as RD, mc2_data as DA, mc2_background as BG, mc2_lidband as LB
from mc2_figs import u8, bgr, label, REV
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06; dev = RD.dev; SIG_N = 4.0; EYE_PX, ALPHA_MIN = 30.0, 0.3; l_lash = float(RD.dec(8.0))
def huber(r): return torch.sqrt(1 + r * r) - 1
LN = DA.OUT + "lashnet/v3da_20261224_2108/g48686_lash.npz"; alpha = np.load(LN)["alpha"].astype(np.float32)
mg, sh, ed = LB.contours(); W = len(mg)
def eye_strands(px):
    out = []
    for q in px:
        q = np.asarray(q, float); dq = np.concatenate([np.linspace(q[k], q[k + 1], 8, endpoint=False) for k in range(len(q) - 1)] + [q[-1:]]); seg = np.linalg.norm(np.diff(dq, axis=0), axis=1)
        x = np.clip(np.round(dq[:, 0]).astype(int), 0, W - 1); y = np.clip(np.round(dq[:, 1]).astype(int), 0, alpha.shape[0] - 1); inside = (dq[:, 1] > ed[x] + 5) & (dq[:, 0] >= 0) & (dq[:, 0] < W)
        L_in = float((seg * inside[1:]).sum()); a_in = float(alpha[y[inside], x[inside]].mean()) if inside.any() else 1.0
        out.append(dict(len_in_eye_px=round(L_in, 1), alpha_in_eye=round(a_in, 3), prune=bool(L_in > EYE_PX and a_in < ALPHA_MIN)))
    return out
scene = SC.Scene(); Rf = RD.Renderer(scene); tiles = DA.tiles(); band = DA.band_mask(); vf = [RD.View(scene.cam, x0, y0, w, h, ss=3) for (nm, x0, y0, w, h, _) in tiles]
bz = np.load(DA.OUT + "bg/bg_motion.npz"); Bm = bz["B_stack"]; unres = bz["unresolved_motion"] | ~(bz["spread"] > 8.0)
def fframe(g):
    im, bad = DA.frame(g); sp = DA.sparkle(im, bad); obs, mask = [], []
    for (nm, x0, y0, w, h, (c0, c1)) in tiles:
        obs.append(torch.as_tensor(im[y0:y0 + h, x0:x0 + w], device=dev)); cols = np.arange(x0, x0 + w)
        mask.append(torch.as_tensor(band[y0:y0 + h, x0:x0 + w] & ~sp[y0:y0 + h, x0:x0 + w] & ((cols >= c0) & (cols < c1))[None], device=dev, dtype=torch.float32))
    return dict(g=g, obs=obs, mask=mask)
class GainBG(torch.nn.Module):
    def __init__(s, B0, h, w):
        super().__init__(); s.B0 = B0; gh, gw = int(h / 80) + 4, int(w / 80) + 4; s.h, s.w = h, w; s.gain = torch.nn.Parameter(torch.full((1, 1, gh, gw), math.log(math.e - 1), device=dev))
    def forward(s):
        f = Fn.interpolate(s.gain, size=(int((s.gain.shape[2] - 1) * 80), int((s.gain.shape[3] - 1) * 80)), mode="bicubic", align_corners=True); return Fn.softplus(f[0, 0, 120:120 + s.h, 120:120 + s.w]) * s.B0
    def penalty(s): g = s.gain[0, 0]; return 50 * (((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum() + ((g[2:] - 2 * g[1:-1] + g[:-2]) ** 2).sum())
class MBG(torch.nn.Module):
    def __init__(s, k, fr):
        super().__init__(); x0, y0, w, h = tiles[k][1:5]; s.res = torch.as_tensor(~unres[y0:y0 + h, x0:x0 + w], device=dev, dtype=torch.float32)
        s.g = GainBG(RD.dec(torch.as_tensor(Bm[y0:y0 + h, x0:x0 + w], device=dev)).to(dev), h, w); s.sm = BG.Background(h, w, 1, 0.3, dev); s.sm.init_from(RD.dec(fr["obs"][k]).to(dev), torch.ones(1, h, w, device=dev), fr["mask"][k])
    def forward(s): return s.res * s.g() + (1 - s.res) * s.sm.field()[0]
    def penalty(s): return s.g.penalty() + s.sm.penalty()
FR = [fframe(g) for g in (DA.F531,) + tuple(DA.HELD)]
def score(P, Rr, rho):
    with torch.no_grad(): Ts = [Rf.lash_layers(v, P, Rr, rho)[0] if len(P) else torch.ones(v.h, v.w, device=dev) for v in vf]
    out = {}
    for fr in FR:
        bg = [MBG(k, fr) for k in range(3)]; opt = torch.optim.Adam([p for b in bg for p in b.parameters()], lr=0.03)
        for it in range(150):
            opt.zero_grad(); L = sum((huber((RD.enc(bg[k]() * Ts[k] + l_lash * (1 - Ts[k])) - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() for k in range(3)) + 0.5 * sum(b.penalty() for b in bg); L.backward(); opt.step()
        with torch.no_grad(): out[fr["g"]] = [float(torch.sqrt((((RD.enc(bg[k]() * Ts[k] + l_lash * (1 - Ts[k])) - fr["obs"][k]) ** 2) * fr["mask"][k]).sum() / fr["mask"][k].sum())) for k in range(3)]
    return dict(f531=[round(x, 3) for x in out[DA.F531]], held_mean=[round(float(x), 3) for x in np.mean([out[g] for g in DA.HELD], 0)], held=[[round(x, 3) for x in out[g]] for g in DA.HELD])
A = MG.anchors(); RL = MG.RootLine(A)
MODELS = {"ens2_s2 (v2 best)": (DA.OUT + "step4/ens2_s2/joint.npz", "px"), "fit3f": (DA.OUT + "step3/fit3f/closed.npz", "px_f531"), "fit5": (DA.OUT + "step3/fit5/closed.npz", "px_f531")}
if os.path.exists(DA.OUT + "step3/fit6/closed.npz"): MODELS["fit6"] = (DA.OUT + "step3/fit6/closed.npz", "px_f531")
res = dict(rule=dict(eye=f"> {EYE_PX} px of the f531 projection more than 5 px below the lid-lip shadow lower edge with mean LashNet v3da alpha < {ALPHA_MIN}", hugger=f"within {LB.D_PX} px and {LB.ANG_DEG} deg of a lid contour over > {LB.FRAC * 100:.0f} % of the length", lashnet=LN), models={})
obs_img = np.load(DA.OUT + "step2c/main/clump.npz")["obs"]
nol = score(torch.zeros(0, 21, 3, device=dev), torch.zeros(0, 21, device=dev), torch.zeros(0, device=dev)); res["no_lashes"] = nol; print("no lashes", nol, flush=True)
for nm, (p, key) in MODELS.items():
    z = np.load(p, allow_pickle=True); px = z[key]; P = torch.tensor(z["P3"], dtype=torch.float32, device=dev); rho = torch.tensor(z["rho"], dtype=torch.float32, device=dev).clamp(1e-4, 0.999)
    if "marks" in z.files:
        with torch.no_grad(): M = torch.tensor(z["marks"], dtype=torch.float32, device=dev); M = torch.cat([M[:, :2], M[:, 2:3].clamp(min=1.0), M[:, 3:]], 1); _, wv = MG.lash_curves(RL, M); Rr = wv / M[:, 6:7] * 0.045
    else: Rr = torch.full(P.shape[:2], 0.045, device=dev) * torch.linspace(1, 0.35, P.shape[1], device=dev)[None]
    E = eye_strands(px); H = LB.huggers(px); e_ids = [i for i, e in enumerate(E) if e["prune"]]; h_ids = [i for i, h in enumerate(H) if h["hugger"]]; drop = sorted(set(e_ids) | set(h_ids))
    keep = torch.tensor([i for i in range(len(px)) if i not in drop], dtype=torch.long, device=dev)
    s_all = score(P, Rr, rho); s_pr = score(P[keep], Rr[keep], rho[keep])
    res["models"][nm] = dict(n=int(len(px)), eye_strands=len(e_ids), contour_huggers=len(h_ids), pruned_total=len(drop), eye_ids=e_ids, hugger_ids=h_ids, all=s_all, pruned=s_pr)
    print(nm, len(px), "eye", len(e_ids), "huggers", len(h_ids), "all", s_all, "pruned", s_pr, flush=True)
    ov = bgr(u8(obs_img)).copy(); xs = np.arange(W)
    for y, c in ((mg, (255, 255, 0)), (sh, (255, 0, 255)), (ed, (0, 165, 255))): cv2.polylines(ov, [np.stack([xs, y], 1).round().astype(np.int32)], False, c, 1)
    for i in range(len(px)): cv2.polylines(ov, [np.round(px[i]).astype(np.int32)], False, (255, 0, 0) if i in e_ids else ((0, 0, 255) if i in h_ids else (0, 200, 0)), 1)
    cv2.imwrite(REV + f"PRUNE_strands_{nm.split(' ')[0]}.png", label(ov, [f"{nm}: {len(px)} strands; BLUE = EYE strands (> {EYE_PX:.0f} px over the pupil / iris below the lid without LashNet alpha support): {len(e_ids)}; RED = contour huggers ({LB.D_PX:.0f} px / {LB.ANG_DEG:.0f} deg): {len(h_ids)}",
                                                                         f"held-out rms T / C / N: all {s_all['held_mean']} -> pruned {s_pr['held_mean']} (no lashes {nol['held_mean']}); f531 all {s_all['f531']} -> pruned {s_pr['f531']}"]))
json.dump(res, open(REV + "prune_eval.json", "w"), indent=1)
