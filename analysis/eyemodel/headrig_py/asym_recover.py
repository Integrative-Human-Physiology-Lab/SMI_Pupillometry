"""Step 4 (2026-12-22): known-asymmetry ground truth. Two renders of the SAME frame (lid + lashes): symmetric pupil and an
injected Fourier margin r(phi) = r0 + sum A_k cos(k (phi - p_k)) (TRUE margin, mm, Eye-frame angle). The real edge measure
(feyn.py per-angle code: max outward gradient of the 5-px-smoothed radial profile, rays from the dark-blob centre, every 3
deg) is run on both; recovered(theta) = edge_asym - edge_sym (px), which cancels the lid / refraction / blur bias common to
both. Expected(theta) = injected (mm) x the camera's px per mm of TRUE margin at the pupil (m_px = apparent margin radius in
the symmetric render / r0), Eye angle phi -> picture angle theta = 180 - phi (picture mirrored: Eye +x = picture left).
The k = 1 term shifts the blob centre too, so the comparison uses the radii about the SYMMETRIC render's centre for both.
Angles whose edge lies under the lid border (+5 px) are flagged occluded. usage: asym_recover.py sym_job/seed00/fNNNNN_full.png asym.png job.json frame out.png (sym job's frames.json is read)"""
import sys, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ps, pa, jj, fr, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
J = json.load(open(jj)); F = [f for f in J["frames"] if f["frame"] == fr][0]; A = J["marginFourierA"]; P = J["marginFourierPhaseDeg"]; r0mm = F["pupilRmm"]
def load(p): im = cv2.imread(p, 0); return cv2.resize(cv2.flip(im, 1), (1451, 1080), interpolation=cv2.INTER_CUBIC).astype(float) if im.shape[1] != 1451 else cv2.flip(im, 1).astype(float)
def blob(g):
    m = (cv2.GaussianBlur(g.astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); return cen[k], np.sqrt(st[k, 4] / np.pi)
def edges(g, c, r):
    cx, cy = c; R = []
    for t in np.deg2rad(np.arange(0, 360, 3)):
        dx, dy = np.cos(t), -np.sin(t); rr = np.arange(r - 35, r + 35, 0.25); X = cx + rr * dx; Y = cy + rr * dy
        pp = cv2.remap(g.astype(np.float32), X.astype(np.float32).reshape(1, -1), Y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
        pp = np.convolve(pp, np.ones(20) / 20, "same"); dd = np.gradient(pp); k = np.argmax(dd[20:-20]) + 20; R.append(rr[k])
    return np.array(R)
gs, ga = load(ps), load(pa)
# centre / radius: NOT the dark blob (it merges with the dark lid-margin band when the lid is near the pupil); the model's own
# projected pupil centre (frames.json eyeProj of the symmetric job) and the frame's real pupil radius (sizes matched in step 1)
import os, re; fj = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ps))), "frames.json")))
ep = [x for x in fj if x["frame"] == fr][0]["eyeProj"]; c = tuple(float(v) for v in re.match(r"pupil ([\d.]+),([\d.]+)", ep).groups())
r = [d for d in json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/feynman/edge_vs_gap_fixedborder.json")) if d["frame"] == fr][0]["r"]; Rs = edges(gs, c, r); Ra = edges(ga, c, r)
th = np.arange(0, 360, 3); ys = lambda x: np.interp(x, F["lidX"], F["lidY"])
occ = np.array([c[1] - Rs[i] * np.sin(np.radians(t)) < ys(c[0] + Rs[i] * np.cos(np.radians(t))) + 5 for i, t in enumerate(th)])
mpx = np.median(Rs[~occ]) / r0mm   # px per mm of TRUE margin radius (refraction + camera)
phi = np.radians(180 - th); inj = sum(A[k] * np.cos(k * (phi - np.radians(P[k]))) for k in range(1, min(len(A), 7)))
exp = inj * mpx; rec = Ra - Rs; ok = ~occ
err = rec[ok] - exp[ok]; corr = float(np.corrcoef(rec[ok], exp[ok])[0, 1])
# harmonic fit of the recovered curve (visible angles), per k: amplitude (px) and Eye-frame phase
fit = {}
M = np.column_stack([np.ones(ok.sum())] + [f(k * phi[ok]) for k in range(1, 4) for f in (np.cos, np.sin)]); cf = np.linalg.lstsq(M, rec[ok], rcond=None)[0]
for k in range(1, 4):
    a, b = cf[2 * k - 1], cf[2 * k]; fit[k] = dict(recovered_px=float(np.hypot(a, b)), recovered_phase_deg=float(np.degrees(np.arctan2(b, a)) / k % (360 / k)), injected_px=float(A[k] * mpx) if k < len(A) else 0.0, injected_phase_deg=float(P[k]) if k < len(P) else 0.0)
res = dict(frame=fr, px_per_true_mm=float(mpx), n_visible=int(ok.sum()), n_occluded=int(occ.sum()), rms_error_px=float(np.sqrt((err ** 2).mean())), max_abs_error_px=float(np.abs(err).max()), corr=corr,
           injected_peak_to_peak_px=float(np.ptp(exp)), harmonics=fit, per_angle=[dict(theta=int(t), injected_px=round(float(e), 2), recovered_px=round(float(v), 2), occluded=bool(o)) for t, e, v, o in zip(th, exp, rec, occ)])
json.dump(res, open(out.replace(".png", ".json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_angle"}, indent=1))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(th, exp, "k-", label="injected (TRUE margin x px/mm)"); ax[0].plot(th[ok], rec[ok], "o", ms=3, color="tab:red", label="recovered (edge asym - sym)"); ax[0].plot(th[occ], rec[occ], "x", ms=4, color="0.6", label="occluded by lid")
ax[0].set_xlabel("picture angle (deg, 0 = right, 90 = up)"); ax[0].set_ylabel("edge radius change (px)"); ax[0].legend(fontsize=8); ax[0].set_title(f"BN f{fr}: injected vs recovered, rms err {res['rms_error_px']:.2f} px")
d = cv2.cvtColor(np.clip(ga, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
for i, t in enumerate(th):
    for R_, col in ((Rs[i], (0, 200, 255)), (Ra[i], (255, 0, 0))): cv2.circle(d, (int(c[0] + R_ * np.cos(np.radians(t))), int(c[1] - R_ * np.sin(np.radians(t)))), 2, col, -1)
x0, y0 = int(c[0] - r - 80), int(max(0, c[1] - r - 120)); ax[1].imshow(d[y0:int(c[1] + r + 80), max(0, x0):int(c[0] + r + 80)]); ax[1].set_title("asym render: edge points sym (cyan) / asym (red)"); ax[1].axis("off")
plt.tight_layout(); plt.savefig(out, dpi=110)
