"""Flag lashes LEFT in the motion background (mc2_bgstack.py): strands near the roots and the dense temporal tangle stand only 1-2 mm off
the skin, so the 31 frames' lid motion (mostly < 7 deg) moves them only ~5-10 px and the 70th percentile keeps them. A background with
lashes in it would absorb them, so: dark, lash-like ridges in B itself (Hessian most-negative curvature at sigma 1.5 and 2.5 px, the
largest response, above THR grey/px^2, coherent) are dilated by 3 px and marked UNRESOLVED -> the fit uses the smooth field there.
Writes bg/bg_motion.npz (unresolved updated, unresolved_lashlike added) and REVIEW/H_background.png (redrawn)."""
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_data as DA
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2
z = dict(np.load(DA.OUT + "bg/bg_motion.npz")); B = z["B"].astype(np.float32); H1 = B.shape[0]
resp = np.zeros_like(B)
for s in (1.5, 2.5):
    g = cv2.GaussianBlur(B, (0, 0), s); dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3); dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3); dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    l1 = 0.5 * (dxx + dyy) + np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2); l2 = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2)
    r = np.where((l1 > 0) & (l1 > 2 * np.abs(l2)), l1 * s * s, 0)       # dark line: strong positive curvature across, weak along
    resp = np.maximum(resp, r)
band = DA.band_mask()[:H1]
lashlike = cv2.dilate((resp > THR).astype(np.uint8) & band.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
if "unresolved_motion" not in z: z["unresolved_motion"] = z["unresolved"]
if "B_stack" not in z: z["B_stack"] = z["B"]
B = z["B_stack"].astype(np.float32)
# flagged pixels: the local UPPER ENVELOPE of the motion background (lashes only darken: an upper envelope cannot hold a lash) =
# grey dilation over 31 px (wider than a clump) of B with its sparkle suppressed (B clipped to its 15 px median + 6 grey), then Gaussian sigma 8
med = cv2.medianBlur(np.clip(B, 0, 255).astype(np.uint8), 9).astype(np.float32); th = cv2.morphologyEx(np.clip(B, 0, 255).astype(np.uint8), cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
med = cv2.medianBlur(np.clip(B, 0, 255).astype(np.uint8), 15).astype(np.float32); Bs = np.minimum(B, med + 6)   # sparkle clipped to the local median + 6 grey
env = cv2.GaussianBlur(cv2.dilate(Bs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))), (0, 0), 8)   # wider than a clump: reaches the skin gaps around it
wf = np.clip(cv2.GaussianBlur(lashlike.astype(np.float32), (0, 0), 3) * 1.5, 0, 1); z["B"] = (wf * env + (1 - wf) * B).astype(np.float32)   # feathered (sigma 3 px)
z["unresolved_lashlike"] = lashlike; z["unresolved"] = z["unresolved_motion"]           # only pixels WITHOUT samples go to the smooth field
np.savez_compressed(DA.OUT + "bg/bg_motion.npz", **z)
ref, _ = DA.frame(DA.F531); ref = ref[:H1]
u8 = lambda a: np.clip(np.nan_to_num(a), 0, 255).astype(np.uint8)
Bf = z["B"]; Bd = cv2.cvtColor(u8(B), cv2.COLOR_GRAY2BGR); Bd[z["unresolved_motion"]] = (0, 0, 160); Bd2 = Bd.copy(); Bd2[lashlike & ~z["unresolved_motion"]] = (160, 0, 160)
D = u8(128 + 2 * (ref - Bf))
CR = json.load(open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/crops.json"))["rows"]; rows = []
for nm in ("nasal", "temporal", "central"):
    c = CR[nm]; sl = (slice(c["y0"], c["y0"] + c["h"]), slice(c["x0"], c["x0"] + c["w"])); Z = lambda a: cv2.resize(a, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    rows.append(np.hstack([Z(cv2.cvtColor(u8(ref[sl]), cv2.COLOR_GRAY2BGR)), Z(Bd2[sl]), Z(cv2.cvtColor(u8(Bf[sl]), cv2.COLOR_GRAY2BGR)), Z(cv2.cvtColor(D[sl], cv2.COLOR_GRAY2BGR))]))
top = np.hstack([cv2.cvtColor(u8(ref), cv2.COLOR_GRAY2BGR), cv2.cvtColor(u8(Bf), cv2.COLOR_GRAY2BGR)]); w = max(top.shape[1], rows[0].shape[1])
pad = lambda a: np.hstack([a, np.zeros((a.shape[0], w - a.shape[1], 3), np.uint8)])
J = json.load(open(DA.OUT + "bg/bg_motion.json")); fr = float(z["unresolved"][band].mean())
lines = ["H: LASH-FREE BACKGROUND FROM MOTION (no f531 pixels): 31 other frames at f531's gaze, lid -10.9..+2.9 deg from f531, skin registered by the 3D lid rotation + a lash-proof coarse flow, eye by translation; per-pixel 70th percentile",
         "Lashes near the roots / in the dense tangle move only ~5-10 px between these frames and SURVIVE the percentile: lash-like dark ridges left in it are flagged (magenta) and filled with the local UPPER ENVELOPE of the motion background (31 px dilation of B clipped to its 15 px median + 6, sigma 8; flags dilated 5 px): cannot hold a lash; dark red = no samples -> smooth field in the fit",
         f"top: RAW f531 | FINAL background.  Rows x3 nearest (nasal / temporal / central SHADER crops): RAW | stack + flags | FINAL background (used by the fit) | raw - final background (128 + 2x).  Flagged + unresolved: {fr * 100:.0f} % of the lash band (ridge threshold {THR})"]
bar = np.zeros((26 * len(lines) + 10, w, 3), np.uint8)
for i, t in enumerate(lines): cv2.putText(bar, t, (6, 22 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(DA.OUT + "REVIEW/H_background.png", np.vstack([bar, pad(top)] + [pad(r) for r in rows]))
J["unresolved_frac_band_after_lash_flags"] = fr; J["lash_flag_threshold"] = THR; json.dump(J, open(DA.OUT + "bg/bg_motion.json", "w"), indent=1); print("flagged+unresolved band fraction %.3f" % fr)
