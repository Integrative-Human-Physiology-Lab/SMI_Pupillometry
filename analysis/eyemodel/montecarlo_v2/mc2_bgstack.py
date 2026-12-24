"""A SHARP, LASH-FREE background for f531 built from OTHER frames, lashes removed by motion (Valentin 2026-12-24: "why is the model render
so blurry"; NOT f531 blurred). CPU only.
Frames: 31 steady open frames at f531's gaze (pupil within 4 / 6 px), lid elevation 12-28 deg (f531 23.35 deg), >= 300 frames apart,
none within 30 frames of f531 (so f531 and its held-out neighbours 48683 / 48689 are not used): frames/bgstack_frames.json.
Registration of each frame g to f531, per f531 pixel:
  skin (head proxy + margin strip in the exported G-buffer): its 3D point X = camera ray x depth; the lid rotates about the globe
       centre's horizontal axis by d = phi_g - phi_f531 (closure agent's lid_phi): X_g = Rx(d) X, projected; then a coarse DIS flow
       between the warped frame and f531, computed on Gaussian-blurred (sigma 4) copies and smoothed (sigma 20 px) so that lashes
       cannot drive it, refines the warp. Lashes stand 1-8 mm in front of the skin, so they shift ~5 px per degree relative to it.
  eye (sclera / iris): one translation per frame (phase correlation on the eye region below the lid).
  A sample is VALID only where that frame shows the same surface: eye pixels only above-free (the frame's lid edge, the f531 border
  rotated by d, lies above the pixel), skin pixels only if they stay inside the frame.
Per-frame gain: median ratio to f531 over valid pixels (exposure drifts). Background = per-pixel 70th percentile of the valid, gain-
normalised samples (lashes only darken; the upper quantile rejects them where they move), when >= 8 valid samples AND the pixel is
lash-free in >= 30 % of them (the quantile sits above the darkest 70 %).
UNRESOLVED pixels (too few samples, e.g. the eye just under the lid, or a lash in the same place in most frames): flagged; the fit
fills them with the smooth field (stated in every figure).
Outputs: montecarlo_v2/bg/bg_motion.npz (B grey, n_valid, spread, unresolved, per-frame gain / shift / NCC), REVIEW/H_background.png."""
import os, sys, json, numpy as np, cv2
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_data as DA, mc2_scene as SC
OUT = DA.OUT + "bg/"; os.makedirs(OUT, exist_ok=True); REV = DA.OUT + "REVIEW/"
H1 = 600                                          # rows covered (band + margin)

def rot_x(P, deg, c):
    a = np.radians(deg); Q = P - c; y, z = Q[..., 1], Q[..., 2]; u, v = -z, y
    u2, v2 = u * np.cos(a) - v * np.sin(a), u * np.sin(a) + v * np.cos(a)
    return np.stack([Q[..., 0], v2, -u2], -1) + c

def main():
    sc = SC.Scene(); cam = sc.cam; eyec = np.array(sc.js["eye"]["pos"])
    depth = np.load(DA.OUT + "step1/ours_depth.npy")[:H1].astype(np.float64); role = np.load(DA.OUT + "step1/ours_role.npy")[:H1]
    # roles of the check render: 0 head, 1 margin, 2 sclera, 3 iris, 4 the old Unity lashes (treated as skin; depth in-painted)
    lashu = role == 4; d8 = depth.astype(np.float32); d8[lashu] = 0
    d_in = cv2.inpaint((d8 / 100 * 255).clip(0, 255).astype(np.uint8), lashu.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float64) / 255 * 100
    depth = np.where(lashu, d_in, depth); skin = np.isin(role, [0, 1, 4]); eye = np.isin(role, [2, 3])
    yy, xx = np.mgrid[0:H1, 0:SC.W].astype(np.float64)
    sx = SC.W - 1 - xx; sy = SC.H - yy
    ray = cam.fwd[None, None] + ((sx - SC.W / 2) / cam.F)[..., None] * cam.rt[None, None] + ((sy - SC.H / 2) / cam.F)[..., None] * cam.up[None, None]
    X = cam.pos[None, None] + ray * (depth / (ray @ cam.fwd))[..., None]
    phi = np.load(DA.LM + "closure/lid_phi.npy"); phi0 = float(phi[DA.F531]); J = json.load(open(DA.FR + "bgstack_frames.json"))
    ref, _ = DA.frame(DA.F531); ref = ref[:H1].astype(np.float32)
    b531 = DA.border531()
    # 3D of the f531 border (on the globe: depth there from the G-buffer just below the edge)
    bx = np.arange(SC.W); by = np.clip(np.round(b531 + 2).astype(int), 0, H1 - 1); Xb = X[by, bx]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    stack, valid, info = [], [], []
    for g in J["frames"]:
        try: im, _ = DA.frame(g)
        except FileNotFoundError: continue
        im = im[:H1].astype(np.float32) if im.shape[0] >= H1 else im.astype(np.float32)
        imf, _ = DA.frame(g); imf = imf.astype(np.float32); d = float(phi[g] - phi0)
        best = None
        for sgn in (+1, -1):                                              # lid rotation sign checked by registration NCC
            Xg = rot_x(X, sgn * d, eyec); q, _ = cam.proj(Xg.reshape(-1, 3)); mx = q[:, 0].reshape(H1, SC.W).astype(np.float32); my = q[:, 1].reshape(H1, SC.W).astype(np.float32)
            w = cv2.remap(imf, mx, my, cv2.INTER_LINEAR, borderValue=np.nan)
            m = skin & np.isfinite(w); ncc = np.corrcoef(cv2.GaussianBlur(np.nan_to_num(w), (0, 0), 3)[m], cv2.GaussianBlur(ref, (0, 0), 3)[m])[0, 1]
            if best is None or ncc > best[0]: best = (ncc, sgn, mx, my)
        ncc0, sgn, mx, my = best
        # coarse flow refinement (lash-proof: blurred inputs, heavily smoothed flow)
        w = cv2.remap(imf, mx, my, cv2.INTER_LINEAR, borderValue=0)
        a8 = cv2.GaussianBlur(ref, (0, 0), 4).clip(0, 255).astype(np.uint8); b8 = cv2.GaussianBlur(w, (0, 0), 4).clip(0, 255).astype(np.uint8)
        fl = dis.calc(a8, b8, None); fl = np.stack([cv2.GaussianBlur(fl[..., k], (0, 0), 20) for k in range(2)], -1)
        mx2 = cv2.remap(mx, xx.astype(np.float32) + fl[..., 0], yy.astype(np.float32) + fl[..., 1], cv2.INTER_LINEAR); my2 = cv2.remap(my, xx.astype(np.float32) + fl[..., 0], yy.astype(np.float32) + fl[..., 1], cv2.INTER_LINEAR)
        ws = cv2.remap(imf, mx2, my2, cv2.INTER_LINEAR, borderValue=np.nan)
        # eye region: one translation (phase correlation on the eye pixels 40+ px below the border)
        below = eye & (yy > b531[None] + 40)
        win = np.where(below, ref, ref[below].mean()).astype(np.float32); wim = np.where(below, imf[:H1], imf[:H1][below].mean()).astype(np.float32)
        (tx, ty), _ = cv2.phaseCorrelate(win, wim)
        we = cv2.remap(imf, (xx + tx).astype(np.float32), (yy + ty).astype(np.float32), cv2.INTER_LINEAR, borderValue=np.nan)
        # the frame's lid edge over the eye: the f531 border rotated by the same lid angle
        qb, _ = cam.proj(rot_x(Xb, sgn * d, eyec)); bg_edge = np.interp(bx, qb[:, 0], qb[:, 1])
        ok_eye = eye & (yy > bg_edge[None] + 6) & (yy > b531[None] + 3)
        sample = np.where(skin, ws, np.where(ok_eye, we, np.nan)); v = np.isfinite(sample) & (sample > 2)
        gain = float(np.median(ref[v & (ref > 30)] / np.maximum(sample[v & (ref > 30)], 1)))
        stack.append(np.where(v, sample * gain, np.nan).astype(np.float32)); valid.append(v)
        m = skin & v; ncc1 = float(np.corrcoef(cv2.GaussianBlur(np.nan_to_num(ws), (0, 0), 3)[m], cv2.GaussianBlur(ref, (0, 0), 3)[m])[0, 1])
        info.append(dict(g=int(g), dphi=round(d, 2), sign=sgn, ncc_model=round(float(ncc0), 3), ncc_refined=round(ncc1, 3), eye_shift=[round(tx, 2), round(ty, 2)], gain=round(gain, 3)))
        print(info[-1], flush=True)
    S = np.stack(stack); n = np.isfinite(S).sum(0)
    B = np.nanpercentile(S, 70, axis=0); spread = np.nanpercentile(S, 85, axis=0) - np.nanpercentile(S, 30, axis=0)
    unresolved = (n < 8) | ~np.isfinite(B)
    np.savez_compressed(OUT + "bg_motion.npz", B=np.nan_to_num(B).astype(np.float32), n_valid=n.astype(np.int16), spread=np.nan_to_num(spread).astype(np.float32), unresolved=unresolved,
                        info=json.dumps(info), frames=np.array([i["g"] for i in info]))
    json.dump(dict(info=info, n_frames=len(info), unresolved_frac_band=float(unresolved[DA.band_mask()[:H1]].mean())), open(OUT + "bg_motion.json", "w"), indent=1)
    # figure: RAW | the motion background (unresolved in red) | raw - background (128 + 2x), native px, + x4 zooms of the SHADER crops
    def u8(a): return np.clip(np.nan_to_num(a), 0, 255).astype(np.uint8)
    Bd = cv2.cvtColor(u8(B), cv2.COLOR_GRAY2BGR); Bd[unresolved] = (0, 0, 160)
    D = u8(128 + 2 * (ref - np.nan_to_num(B, nan=128)))
    rows = [np.hstack([cv2.cvtColor(u8(ref), cv2.COLOR_GRAY2BGR), Bd])]
    CR = json.load(open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/crops.json"))["rows"]; z = []
    for nm in ("nasal", "temporal", "central"):
        c = CR[nm]; sl = (slice(c["y0"], c["y0"] + c["h"]), slice(c["x0"], c["x0"] + c["w"]))
        z.append(np.hstack([cv2.resize(cv2.cvtColor(u8(ref[sl]), cv2.COLOR_GRAY2BGR), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST),
                            cv2.resize(Bd[sl], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST),
                            cv2.resize(cv2.cvtColor(D[sl], cv2.COLOR_GRAY2BGR), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)]))
    top = rows[0]; w = max(top.shape[1], z[0].shape[1])
    pad = lambda a: np.hstack([a, np.zeros((a.shape[0], w - a.shape[1], 3), np.uint8)])
    fig = np.vstack([pad(top)] + [pad(a) for a in z]); bar = np.zeros((90, w, 3), np.uint8)
    for i, t in enumerate(["H: LASH-FREE BACKGROUND FROM MOTION (no f531 pixels; 31 other frames at the same gaze, lid 12-28 deg, skin registered by the 3D lid rotation + lash-proof coarse flow, eye by translation; 70th pct)",
                           "top: RAW f531 | background (dark red = unresolved: < 8 lash-free samples, filled by the smooth field in the fit). Rows below, x3 nearest, nasal / temporal / central SHADER crops: RAW | background | raw - background (128 + 2x) = what lashes must explain",
                           f"frames {len(info)}; unresolved fraction of the lash band {float(unresolved[DA.band_mask()[:H1]].mean()) * 100:.0f} %"]):
        cv2.putText(bar, t, (6, 22 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(REV + "H_background.png", np.vstack([bar, fig]))

if __name__ == "__main__": main()
