"""Closed-loop lash WIDTH check (2026-12-22): the depth agent's blur-invariant dip area (blur.lash_profile: a s sqrt(2 pi) / B =
projected width for an opaque hair) measured at the SAME lash points on the real frame and on the model render of those
measured lashes (path-traced LINEAR luminance .f32, picture orientation, 1451x1080). If the model's dip area equals the real one,
the rendered lashes have the real optical width (diameter x contrast); ratio model/real < 1 -> model lashes too thin/too light.
usage: lash_width_check.py job_dir input.json"""
import sys, json, numpy as np, cv2
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import blur
jd, ji = sys.argv[1:3]; J = json.load(open(ji)); W, H = J["width"], J["height"]; B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"
A = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/BN_lashes_3d.json"))
def real(f):
    if f == 531: return cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0).astype(np.float32)
    z = np.load(f"{B}/frames/f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.float32); x0, y0 = z["crop"][:2]
    full = np.full((1080, 1451), 128, np.float32); full[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]; return full
def model(f):
    a = np.fromfile(f"{jd}/seed00/f{f:05d}_full.f32", np.float32).reshape(H, W)[::-1].copy()
    return cv2.flip(cv2.resize(a, (1451, 1080), interpolation=cv2.INTER_CUBIC), 1)
allr, allm = [], []
for fr in J["frames"]:
    f = fr["frame"]; L = A["frames"].get(str(f))
    if L is None: continue
    R, M = real(f), model(f); M = M * (np.median(R) / max(np.median(M), 1e-9)); rr, mm = [], []
    for l in L["lashes"]:
        q = np.array([p["px"] for p in l["points"]])
        for k in range(1, len(q) - 1):
            t = q[k + 1] - q[k - 1]; n = np.linalg.norm(t)
            if n < 1e-6: continue
            t = t / n; a = blur.lash_profile(R, q[k], t); b = blur.lash_profile(M, q[k], t)
            if a and b and a["snr"] > 3 and b["snr"] > 3 and 0.5 < a["area_px"] < 15 and 0.2 < b["area_px"] < 15: rr.append(a["area_px"]); mm.append(b["area_px"])
    rr, mm = np.array(rr), np.array(mm); allr += list(rr); allm += list(mm)
    print(f"f{f}: n {len(rr)}  dip width real {np.median(rr):.2f} px  model {np.median(mm):.2f} px  ratio model/real {np.median(mm / rr):.2f}")
allr, allm = np.array(allr), np.array(allm); print(f"ALL: n {len(allr)} real {np.median(allr):.2f} px model {np.median(allm):.2f} px ratio {np.median(allm / allr):.2f}")
