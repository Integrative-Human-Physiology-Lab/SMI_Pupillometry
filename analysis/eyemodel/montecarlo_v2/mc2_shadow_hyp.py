"""Generate and rank LASH -> SHADOW possibilities in the CLOSED side view (Valentin: "I see every lash and their shadow... I expect a pile of
possibilities that you should be able to generate"). CPU only. Physics, no fitting:
  strands   ridge centre lines of (closed frame - closed background), Hessian of -log I (lashes dark), components >= 15 px, sampled every 3 px
  hypothesis for every strand, every LIGHT (refit temporal LED, nasal LED, the temporal LED's hot-mirror image; Unity export) and every
            HEIGHT h above the lid skin (0.25-6 mm): the strand's 3D points = camera rays meeting the shell r = R_SKIN + h about the globe
            centre (R_SKIN 13.36 mm, the closure agent's lid-skin shell); its shadow = the light -> point ray continued to the skin shell;
            projected into the picture = where the shadow MUST fall
  evidence  mean residual darkness along the predicted shadow pixels, minus the same along 24 random shifts of the predicted shadow
            (+-8..30 px): a z-score; the strand's own pixels excluded (no self-match)
  across frames: the same strand hypotheses re-scored on 6 other closed frames (the lid sways ~5 deg: a real shadow moves consistently)
Outputs: shadow/closed_shadow_hypotheses.json (every possibility with its score), REVIEW/T_closed_shadow_possibilities.png."""
import os, sys, json, math, numpy as np, cv2
os.environ.setdefault("CL_CPU", "1"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cuda_tools"))
from c1data import C1
import mc2_scene as SC, mc2_data as DA
from mc2_figs import u8, bgr, label, vstack_pad, hstack_pad, zoom
NULL = os.environ.get("MC2_NULL") == "1"; R_SKIN = 13.36; HS = np.r_[0.25, np.arange(0.5, 6.01, 0.5)]; rng = np.random.default_rng(0)
def main():
    sc = SC.Scene(); cam = sc.cam; eyec = np.array(sc.js["eye"]["pos"])
    lights = [dict(name=L["name"], pos=np.array(L["pos"])) for L in sc.leds() if L["kind"] in ("led", "image")]
    D = C1(tco_from="V19"); YC0 = D.YC0; tr = D.sets["closed_train"]; zv = np.load(DA.LM + "closure/tomo/V19.npz", allow_pickle=True)
    Bc = (14 + 241 * np.clip(zv["bgc"], 1e-6, None) ** 0.45).astype(np.float32)                  # the closure agent's lash-free closed background (grey)
    def resid(g): return D.frame(g)[YC0:].astype(np.float32) - Bc
    ref = min(tr, key=lambda g: abs(g - 63000)); R0 = cv2.GaussianBlur(resid(ref), (0, 0), 1.0); H, W = R0.shape
    # strands: ridges of -log I
    Lg = -np.log(cv2.GaussianBlur(D.frame(ref)[YC0:].astype(np.float32), (0, 0), 1.2) + 12)
    dxx = cv2.Sobel(Lg, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(Lg, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(Lg, cv2.CV_32F, 1, 1); lmin = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2)
    m = D.mask_closed(D.frame(ref)) > 0; rid = (-lmin > np.percentile(-lmin[m], 90)) & m & (R0 < -2)
    n, lab, st, _ = cv2.connectedComponentsWithStats(rid.astype(np.uint8), 8); strands = []
    for k in range(1, n):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < 15: continue
        P = np.stack([xs, ys], 1).astype(float); P = P[::3] if len(P) > 30 else P; strands.append(P)
    own = np.zeros((H, W), np.uint8)
    for P in strands: own[P[:, 1].astype(int), P[:, 0].astype(int)] = 1
    own = cv2.dilate(own, np.ones((5, 5), np.uint8)) > 0
    def rays(P):
        sx = SC.W - 1 - P[:, 0]; sy = SC.H - (P[:, 1] + YC0)
        d = cam.fwd[None] + ((sx - SC.W / 2) / cam.F)[:, None] * cam.rt[None] + ((sy - SC.H / 2) / cam.F)[:, None] * cam.up[None]; return d / np.linalg.norm(d, axis=1, keepdims=True)
    def hit(o, d, r):                                                                              # first intersection with the sphere r about the globe centre
        oc = o - eyec; b = (oc * d).sum(-1); c = (oc * oc).sum(-1) - r * r; disc = b * b - c; t = -b - np.sqrt(np.clip(disc, 0, None)); return np.where(disc > 0, t, np.nan)
    def predict(P, h, L):
        d = rays(P); t = hit(cam.pos[None], d, R_SKIN + h); X = cam.pos[None] + d * t[:, None]
        dl = X - L["pos"][None]; dl /= np.linalg.norm(dl, axis=1, keepdims=True)
        oc = X - eyec; b = (oc * dl).sum(-1); c = (oc * oc).sum(-1) - R_SKIN ** 2; disc = b * b - c; ts = -b - np.sqrt(np.clip(disc, 0, None))   # beyond X, onto the skin shell
        S = X + dl * ts[:, None]; ok = (disc > 0) & (ts > 0) & np.isfinite(t)
        q, _ = cam.proj(S); q[:, 1] -= YC0; q[~ok] = np.nan
        if NULL:                                                                   # CONTROL: the shadow displacement reflected through the strand (wrong side)
            p0, _ = cam.proj(X); p0[:, 1] -= YC0; q = 2 * p0 - q
        return q
    def darkness(Rimg, q):
        ok = np.isfinite(q).all(1) & (q[:, 0] >= 0) & (q[:, 0] < W - 1) & (q[:, 1] >= 0) & (q[:, 1] < H - 1)
        if ok.sum() < 0.6 * len(q): return np.nan, 0
        qi = np.round(q[ok]).astype(int); keep = ~own[qi[:, 1], qi[:, 0]]
        if keep.sum() < 4: return np.nan, 0
        return float(Rimg[qi[keep, 1], qi[keep, 0]].mean()), int(keep.sum())
    shifts = [np.array([math.cos(a), math.sin(a)]) * r_ for a, r_ in zip(rng.uniform(0, 2 * math.pi, 24), rng.uniform(8, 30, 24))]
    hyps = []
    for si, P in enumerate(strands):
        for L in lights:
            for h in HS:
                q = predict(P, h, L); dk, nk = darkness(R0, q)
                if not np.isfinite(dk): continue
                ctrl = np.array([darkness(R0, q + s)[0] for s in shifts]); ctrl = ctrl[np.isfinite(ctrl)]
                if len(ctrl) < 8: continue
                z = (ctrl.mean() - dk) / (ctrl.std() + 0.3)                                       # > 0: darker than random placements
                hyps.append(dict(strand=si, light=L["name"], h_mm=float(h), dark=round(dk, 2), z=round(float(z), 2), n=nk, shadow_px=np.round(q, 1).tolist()))
    # across frames: re-score the best hypothesis of every strand on 6 other closed frames
    best = {}
    for hp in hyps:
        k = hp["strand"]
        if k not in best or hp["z"] > best[k]["z"]: best[k] = hp
    others = [g for g in tr if g != ref][::8][:6]; Ro = {g: cv2.GaussianBlur(resid(g), (0, 0), 1.0) for g in others}
    for k, hp in best.items():
        L = next(l for l in lights if l["name"] == hp["light"]); zs = []
        for g in others:
            q = predict(strands[k], hp["h_mm"], L); dk, _ = darkness(Ro[g], q)
            ctrl = np.array([darkness(Ro[g], q + s)[0] for s in shifts]); ctrl = ctrl[np.isfinite(ctrl)]
            if np.isfinite(dk) and len(ctrl) >= 8: zs.append((ctrl.mean() - dk) / (ctrl.std() + 0.3))
        hp["z_other_frames_median"] = round(float(np.median(zs)), 2) if zs else None
    strong = [hp for hp in best.values() if hp["z"] > 2.0 and (hp.get("z_other_frames_median") or 0) > 1.0]
    out = dict(ref_frame=int(ref), n_strands=len(strands), n_hypotheses=len(hyps), lights=[l["name"] for l in lights], heights_mm=HS.tolist(),
               n_strands_with_supported_shadow=len(strong), best_per_strand=list(best.values()), all_hypotheses_top=sorted(hyps, key=lambda h: -h["z"])[:400])
    json.dump(out, open(DA.OUT + ("shadow/closed_shadow_hypotheses_NULL.json" if NULL else "shadow/closed_shadow_hypotheses.json"), "w"))
    # figure
    x0 = 560; sl = (slice(0, H), slice(x0, min(W, x0 + 820)))
    o = bgr(u8(np.clip(128 + 3 * R0, 0, 255))).copy(); cols = {lights[i]["name"]: c for i, c in enumerate([(0, 255, 255), (255, 0, 255), (0, 255, 0)])}
    for hp in best.values():
        P = strands[hp["strand"]]; q = np.array(hp["shadow_px"])
        good = hp["z"] > 2.0 and (hp.get("z_other_frames_median") or 0) > 1.0
        cv2.polylines(o, [np.round(P).astype(np.int32)], False, (255, 255, 255) if good else (120, 120, 120), 1)
        if good:
            qq = q[np.isfinite(q).all(1)]; cv2.polylines(o, [np.round(qq).astype(np.int32)], False, cols[hp["light"]], 1)
    hz = np.array([hp["h_mm"] for hp in strong]) if strong else np.array([0])
    txt = [f"T: LASH -> SHADOW POSSIBILITIES in the closed side view (frame {ref}); {len(strands)} strands x {len(lights)} lights x {len(HS)} heights = {len(hyps)} hypotheses, each scored vs 24 random placements",
           f"WHITE = strand whose best shadow hypothesis is darker than random (z > 2) AND holds on 6 other closed frames (median z > 1): {len(strong)} of {len(strands)}; its predicted shadow in the light's colour: " + ", ".join(f"{k}" for k in cols),
           f"heights above the lid skin of the supported ones: median {np.median(hz):.1f} mm (p25-p75 {np.percentile(hz, 25):.1f}-{np.percentile(hz, 75):.1f}); grey = strands with no supported shadow"]
    cv2.imwrite(DA.OUT + ("REVIEW/T_closed_shadow_possibilities_NULL.png" if NULL else "REVIEW/T_closed_shadow_possibilities.png"), label(vstack_pad([label(bgr(zoom(u8(np.clip(128 + 3 * R0[sl], 0, 255)), 2)), ["closed frame - lash-free closed background (128 + 3x), x2 nearest, nothing drawn"]),
                                                                                       label(zoom(o[sl], 2), ["strands + their best-supported shadows"])]), txt))
    print(json.dumps({k: v for k, v in out.items() if k not in ("best_per_strand", "all_hypotheses_top")}), "supported", len(strong), "h median", float(np.median(hz)))
    from collections import Counter; print("lights of supported:", Counter(hp["light"] for hp in strong))
if __name__ == "__main__": main()
