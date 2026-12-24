"""G_start.png: the INITIAL state of the Monte Carlo on raw f531 and on the closed C1 stack, every starting lash drawn and coloured by its
source (CPU). Sources:
  detector v6.1 (88 strands, curated edits excluded): the detector's own polylines (cyan) and the smooth 13-mark lash fitted to each (yellow)
  sweep (spatial SMC, group B temporal -> nasal, best particle): the lashes it added (magenta)
  closure stack (closure agent, closed_lashes_C1.json: 16 persistent hanging lashes found in the lid-registered closed stack): green,
    drawn in the closed view only (their 2D polylines); they were used as BIRTH proposals (roots), not as anchors
usage: mc_gstart.py"""
import os, json, numpy as np, torch, cv2
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import mc_geom as MG, mc_render as MR, mc_views as MV
A_ = MG.anchors(); RL = MG.RootLine(A_); P, wv, rho, ids = MG.anchor_polylines(A_)
z = np.load(MG.OUT + "anchor_marks.npz"); MA = z["marks"]
sw = json.load(open(MG.OUT + "sweeps/sweep_B_tn_s13.json")); SWP = np.array(sw["particles"][int(np.argmax(sw["weights"]))]).reshape(-1, 13)
CL = [np.array(l["points_picture_px"], float) for l in json.load(open(MG.LM + "closure/closed_lashes_C1.json"))["lashes"] if l.get("cls") == "lash"]
def u8(a): return np.clip(np.round(a), 0, 255).astype(np.uint8)
def proj(VS, Pt):
    with torch.no_grad(): q, _, _ = VS.transform(Pt); return q[:, 0, 0].numpy()
def panel(name, y0, y1, closed=False):
    v = MV.load_view(name); VS = MR.ViewSet([dict(v, mask=v.get("mask", np.ones((MR.H2, MR.W2))))]); obs = v["obs"]
    raw = cv2.cvtColor(u8(obs), cv2.COLOR_GRAY2BGR); ann = raw.copy()
    qd = proj(VS, P); qs = proj(VS, MG.lash_curves(RL, torch.as_tensor(MA, dtype=torch.float32))[0]); qw = proj(VS, MG.lash_curves(RL, torch.as_tensor(SWP, dtype=torch.float32))[0])
    for p in qd: cv2.polylines(ann, [np.round(p).astype(np.int32)], False, (255, 255, 0), 1, cv2.LINE_AA)
    for p in qs: cv2.polylines(ann, [np.round(p).astype(np.int32)], False, (0, 255, 255), 1, cv2.LINE_AA)
    for p in qw: cv2.polylines(ann, [np.round(p).astype(np.int32)], False, (255, 0, 255), 1, cv2.LINE_AA)
    if closed:
        for p in CL: cv2.polylines(ann, [np.round((p - 0.5) / 2).astype(np.int32)], False, (0, 255, 0), 2, cv2.LINE_AA)
    sc = 2
    raw = cv2.resize(raw[y0:y1], None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST); ann = cv2.resize(ann[y0:y1], None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
    def strip(t):
        s = np.zeros((30, raw.shape[1], 3), np.uint8); cv2.putText(s, t, (6, 21), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA); return s
    return np.vstack([strip(f"RAW {name} (nothing drawn), half-res x2, rows {y0}-{y1}"), raw, strip(f"{name}: the STARTING lashes, coloured by source (legend below)"), ann])
top = panel("f531", 0, 300); bot = panel("C1_stack", 330, 540, closed=True)
W = max(top.shape[1], bot.shape[1]); pad = lambda a: np.pad(a, ((0, 0), (0, W - a.shape[1]), (0, 0)))
leg = np.zeros((150, W, 3), np.uint8)
items = [((255, 255, 0), "detector v6.1 strands as found (88; the detector's polylines, bundle 3D depths; curated edits excluded)"),
         ((0, 255, 255), "the smooth lash model fitted to each detector strand (robust fit, 1.5 px median) = the anchors the sampler started from"),
         ((255, 0, 255), f"lashes ADDED by the spatial sweep (group B, temporal -> nasal, best particle): {len(SWP)}"),
         ((0, 255, 0), f"closure stack detections (closure agent; {len(CL)} persistent hanging lashes): used only as birth proposals for roots")]
for k, (c, t) in enumerate(items):
    cv2.line(leg, (10, 22 + 32 * k), (60, 22 + 32 * k), c, 3); cv2.putText(leg, t, (72, 28 + 32 * k), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(MG.OUT + "REVIEW/G_start.png", np.vstack([pad(top), pad(bot), pad(leg)])); print("G written")
