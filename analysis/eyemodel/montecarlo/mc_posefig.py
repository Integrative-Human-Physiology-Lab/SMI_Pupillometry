"""Check sheet of the fitted view poses: the detector strands (bundle 3D) projected with each view's pose, drawn cyan on the raw half-res
frame. usage: mc_posefig.py OUT.png view1,view2,..."""
import sys, numpy as np, cv2, torch, mc_geom as MG, mc_render as MR, mc_views as MV
A = MG.anchors(); RL = MG.RootLine(A); P, wv, rho, ids = MG.anchor_polylines(A); tiles = []
for nm in sys.argv[2].split(","):
    v = MV.load_view(nm); VS = MR.ViewSet([dict(v, mask=v.get("mask", np.ones((MR.H2, MR.W2))))])
    with torch.no_grad(): q, _, _ = VS.transform(P); q = q[:, 0, 0].cpu().numpy()
    im = cv2.cvtColor(np.clip(v["obs"], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for p in q: cv2.polylines(im, [np.round(p).astype(np.int32)], False, (255, 255, 0), 1)
    sv = torch.linspace(0, RL.length, 200, device=MG.dev); P0 = RL.torch_xyz(sv)[0][:, None]
    with torch.no_grad(): r, _, _ = VS.transform(P0)
    cv2.polylines(im, [np.round(r[:, 0, 0, 0].cpu().numpy()).astype(np.int32)], False, (0, 0, 255), 1)
    cv2.putText(im, f"{nm} a_r {v['rig'][0]:.1f}", (5, 20), 0, 0.6, (0, 255, 255), 2); tiles.append(cv2.resize(im, (484, 360)))
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))
