"""Glint-implied sources (2026-12-22), SEPARATE from the shadow / reflection fit: the real corneal glints (connected components of
grey > 240 within 1.2 x the pupil radius of the pupil centre; centroid, area, peak) and, per candidate source, the position of
its own glint in its basis image (path-traced, cornea present: the brightest compact spot inside the cornea). A candidate
'explains' a real glint when its glint centroid is within tol px (picture px). Also the nearest-candidate distance per glint
(how far the candidate grid is from an exact source). usage: glint_localize.py basis_dir input.json sources.json frames tol out.json"""
import sys, json, numpy as np, cv2
bd, ij, sj, frs, tol, outp = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(",")], float(sys.argv[5]), sys.argv[6]
J = json.load(open(ij)); S = json.load(open(sj)); lab = S["labels"]; pos = S["pos_rig_mm"]; W, H = J["width"], J["height"]; FR = {f["frame"]: f for f in J["frames"]}
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"
def real(f):
    if f == 531: return cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0).astype(np.float32)
    z = np.load(f"{B}/frames/f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.float32); x0, y0 = z["crop"][:2]
    full = np.full((1080, 1451), 128, np.float32); full[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]; return full
out = {}
for f in frs:
    R = real(f); m = (cv2.GaussianBlur(np.clip(R, 0, 255).astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, labm, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); (cx, cy), rp = cen[k], np.sqrt(st[k, 4] / np.pi)
    n2, l2, st2, c2 = cv2.connectedComponentsWithStats((R > 240).astype(np.uint8)); G = []
    for j in range(1, n2):
        if np.hypot(c2[j][0] - cx, c2[j][1] - cy) < 1.2 * rp and st2[j, 4] >= 3: G.append(dict(xy=[float(c2[j][0]), float(c2[j][1])], area=int(st2[j, 4])))
    G.sort(key=lambda g: -g["area"]); cand = []
    for i in range(len(lab)):
        a = np.fromfile(f"{bd}/seed00/f{f:05d}_B{i:03d}.f32", np.float32).reshape(H, W)[::-1, ::-1]; a = cv2.resize(a.copy(), (1451, 1080), interpolation=cv2.INTER_CUBIC)
        disk = np.zeros_like(a, np.uint8); cv2.circle(disk, (int(cx), int(cy)), int(1.2 * rp), 1, -1); am = np.where(disk > 0, cv2.GaussianBlur(a, (0, 0), 1.5), 0)
        yx = np.unravel_index(np.argmax(am), am.shape); bg = np.median(a[disk > 0])
        cand.append(dict(label=lab[i], pos_rig_mm=pos[i], glint_xy=[float(yx[1]), float(yx[0])], peak_over_median=float(am[yx] / max(bg, 1e-9))))
    for g in G:
        d = [np.hypot(c["glint_xy"][0] - g["xy"][0], c["glint_xy"][1] - g["xy"][1]) for c in cand]; o = np.argsort(d)
        g["nearest"] = [dict(label=cand[i]["label"], dist_px=float(d[i]), pos_rig_mm=cand[i]["pos_rig_mm"]) for i in o[:3]]; g["explained_by"] = [cand[i]["label"] for i in o if d[i] <= tol]
    out[f] = dict(pupil=[float(cx), float(cy), float(rp)], real_glints=G, candidate_glints=cand)
    print(f"f{f}: {len(G)} real glints")
    for g in G[:5]: print(f"   glint at {np.round(g['xy'], 1).tolist()} area {g['area']}: nearest {[(n['label'], round(n['dist_px'], 1)) for n in g['nearest']]}")
json.dump(out, open(outp, "w"), indent=1)
