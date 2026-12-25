"""Non-rigid lid carry (coordinator 2026-12-24: 'the lid wraps the globe and the tarsal plate rotates'). CPU only.
Measured (mc2_track_reopen, sign-fixed): with the closure agent's RIGID closed->open change T_CO, the root curve lands on the OPEN margin at
the same offset as on f531 (-21 .. -39 px vs -37), but in the CLOSED frames 47-62 px BELOW the closed margin, varying along the lid
(-24 .. +92 px per anchor), where the closure agent measured roots +7 px from the margin. A single rigid transform cannot make an offset
that changes along the lid.
Model (closed state only): X_closed = pose_closed(g) o Bend(X_O), Bend = a rotation about the GLOBE's horizontal axis (eye x, through the
eye centre) by phi(s), s = the arc position of the point's ROOT along the root line, phi a cubic B-spline (6 knots) + a common term;
open frames and f531 unchanged (phi only acts in the closed state). Fitted so that the projected root curve lies on the measured closed
margin + 7 px in every sharp closed frame (cp margin_y), smoothness prior on phi.
Output: montecarlo_v2/views/lidbend.json (knots, phi) + REVIEW/W_lid_bend.png (root curve vs closed margin, before / after, on raw)."""
import os, sys, json, math
os.environ["CL_CPU"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, torch, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("closure", "cuda_tools", "shader_render", "montecarlo"): sys.path.insert(0, os.path.join(HERE, "..", p))
sys.path.insert(0, HERE)
from c1data import C1
import sr_lash as SL, mc_geom as MG
LM = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; REV = LM + "montecarlo_v2/REVIEW/"
D = C1(tco_from="V19"); M = np.load(LM + "closure/O_ref.npz")["M_f531_to_O"]; rx0 = math.radians(+float(M[1, 2]) / 15.5)
Rm = torch.tensor([[1, 0, 0], [0, math.cos(rx0), -math.sin(rx0)], [0, math.sin(rx0), math.cos(rx0)]], dtype=torch.float32)
v = np.load(LM + "montecarlo_v2/views/f531_tall_static.npz"); cam = SL.Cam(v["cam_pos"], v["cam_fwd"], v["cam_up"], float(v["cam_F"]), "cpu")
RL = MG.RootLine(MG.anchors()); S = torch.linspace(0, RL.length, 120); X = RL.torch_xyz(S)[0].float()
NK = 6; KN = torch.linspace(0, RL.length, NK)
def bspline(sv, c):
    """cubic B-spline-ish smooth interpolation of knot values c at positions sv (Catmull-Rom on the knots)"""
    t = (sv / RL.length * (NK - 1)).clamp(0, NK - 1 - 1e-6); i = t.floor().long(); u = t - i
    cp = torch.cat([c[:1], c, c[-1:]]); p0, p1, p2, p3 = cp[i], cp[i + 1], cp[i + 2], cp[i + 3]
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)
def rotx(P, a):
    c, s = torch.cos(a), torch.sin(a); y, z = P[..., 1], P[..., 2]; return torch.stack([P[..., 0], c * y - s * z, s * y + c * z], -1)
def bend(XO, s_root, c): return rotx(XO, bspline(s_root, c))
def closed_px(XO, g):
    R, t = D.pose_closed(g); return cam.proj(XO @ R.float().T + t.float())[0]
FRS = [g for g in D.sets["closed_train"][::3]]
def margin_y(g, x): return np.interp(x, D.cp["margin_x"], D.cp["margin_y"][D.cidx[g]])
XO = X @ Rm
def loss(c):
    L = 0.0
    for g in FRS:
        q = closed_px(bend(XO, S, c), g); my = torch.as_tensor(margin_y(g, q[:, 0].detach().numpy()), dtype=torch.float32)
        ok = torch.isfinite(my) & (q[:, 0] > 5) & (q[:, 0] < 1445); r = (q[:, 1] - (my + 7.0))[ok]
        L = L + torch.log1p((r / 4) ** 2).mean()
    return L / len(FRS) + 5.0 * ((c[2:] - 2 * c[1:-1] + c[:-2]) ** 2).sum()
c = torch.zeros(NK, requires_grad=True); opt = torch.optim.Adam([c], lr=0.004)
with torch.no_grad(): L0 = float(loss(torch.zeros(NK)))
for it in range(400):
    opt.zero_grad(); L = loss(c); L.backward(); opt.step()
c = c.detach(); phi = bspline(S, c)
def offsets(cc):
    out = []
    for g in FRS:
        q = closed_px(bend(XO, S, cc), g).numpy(); my = margin_y(g, q[:, 0]); out.append(q[:, 1] - my)
    return np.array(out)
o0, o1 = offsets(torch.zeros(NK)), offsets(c)
thirds = [(0, 40), (40, 80), (80, 120)]
res = dict(knots_mm=KN.tolist(), phi_deg_knots=[round(math.degrees(float(x)), 3) for x in c], loss_before=L0, loss_after=float(loss(c)),
           root_minus_margin_before_px={nm: round(float(np.nanmedian(o0[:, a:b])), 1) for nm, (a, b) in zip(("temporal-end", "middle", "nasal-end"), thirds)},
           root_minus_margin_after_px={nm: round(float(np.nanmedian(o1[:, a:b])), 1) for nm, (a, b) in zip(("temporal-end", "middle", "nasal-end"), thirds)},
           target_px=7.0, frames=FRS, note="phi acts in the CLOSED state only; X_closed = pose_closed(g) o Rx(phi(s_root)) o X_O")
json.dump(res, open(LM + "montecarlo_v2/views/lidbend.json", "w"), indent=1); print(json.dumps(res, indent=1)[:900])
# figure on a raw closed frame: margin (yellow), root curve rigid (red) and bent (green)
g = FRS[len(FRS) // 2]; im = np.clip(D.frame(g).astype(np.float32), 0, 255).astype(np.uint8); y0 = D.YC0 - 40; im = cv2.cvtColor(im[y0:], cv2.COLOR_GRAY2BGR)
xs = np.arange(0, 1451); my = margin_y(g, xs); pts = np.stack([xs, my - y0], 1); cv2.polylines(im, [np.round(pts[np.isfinite(my)]).astype(np.int32)], False, (0, 220, 255), 1)
for cc, col in ((torch.zeros(NK), (0, 0, 255)), (c, (0, 220, 0))):
    q = closed_px(bend(XO, S, cc), g).numpy(); cv2.polylines(im, [np.round(q - [0, y0]).astype(np.int32)], False, col, 2, cv2.LINE_AA)
im = cv2.resize(im, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
head = np.zeros((70, im.shape[1], 3), np.uint8)
for k, t in enumerate([f"CLOSED frame {g} (raw). yellow = the measured closed lid margin; red = the lash ROOT curve carried RIGIDLY (T_CO); green = with the fitted lid BEND",
                       f"(rotation about the globe axis varying along the lid, knots {res['phi_deg_knots']} deg). Target: roots 7 px below the margin (closure agent's measurement).",
                       f"root - margin median, temporal / middle / nasal: rigid {list(res['root_minus_margin_before_px'].values())} px -> bent {list(res['root_minus_margin_after_px'].values())} px"]):
    cv2.putText(head, t, (8, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(REV + "W_lid_bend.png", np.vstack([head, im])); print("figure", REV + "W_lid_bend.png")
