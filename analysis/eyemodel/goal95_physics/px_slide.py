"""STEP 4c: the shadow's PATH, measured without any lash model, then compared with the motion laws and used to MEASURE THE LIGHT.
 1 lid pose without the unobservable yaw (sliding along the contact line): a, b refitted to each sample's contact curve with c = 0.
 2 every S map (frame / eye albedo) is pulled back to the f531 lid pose as if the pattern were painted on the lid's contact with the eye
   (caster height s = 0): only the EXTRA slide of a raised caster is left. Averaged in 1.5-deg bins of a, TRAIN and HELD-OUT blocks apart.
 3 the extra slide (dx, dy) of windows on the patch against the a = 0 template: sub-pixel NCC peak.
 4 laws, one number s per window (fitted on TRAIN bins, scored on HELD-OUT bins, px): shadow from light L, lash seen directly, painted on the
   eye, rigid at the surface. Free light: (az, el, r) shared by all windows -> the direction the data want."""
from px_common import *
import px_smap as SM, px_motion as MO, px_lidtrack as LT, px_mctest as MT
from scipy.optimize import least_squares
def poses_c0(use, Q, pose):
    out = np.zeros((len(use), 3))
    for j, i in enumerate(use):
        ps = Pose(*Q[i]); y = LT.curve(pose[i], ps); f = lambda p: np.nan_to_num(LT.curve((p[0], p[1], 0), ps) - y); o = least_squares(f, pose[i][:2], diff_step=1e-2, max_nfev=12); out[j, :2] = o.x
    return out
def main(reg="nasal"):
    z = MT.load(reg); u = z["use"]; Q = np.load(DAT + "hour_pose.npz")["P"]; pose = np.load(DAT + "lidtrack.npz")["pose"]; fn = DAT + f"pose_c0.npz"
    if os.path.exists(fn): P0 = np.load(fn)["P"]
    else: P0 = poses_c0(u, Q, pose); np.savez(fn, P=P0)
    a = P0[:, 0]; print("yaw removed: a change sd %.2f, b sd %.2f" % ((a - pose[u, 0]).std(), P0[:, 1].std())); shp = z["x"].shape; x0, y0 = z["x"][0, 0], z["y"][0, 0]; g4 = np.stack([z["x"][::4, ::4].ravel(), z["y"][::4, ::4].ravel()], 1).astype(float); sh4 = z["x"][::4, ::4].shape
    ix, iy = np.meshgrid(np.arange(shp[1], dtype=np.float32) / 4, np.arange(shp[0], dtype=np.float32) / 4)
    bins = np.arange(-7.5, 13, 1.5); M = np.full((2, len(bins)) + shp, np.nan, np.float32); PB = np.full((2, len(bins), 3), np.nan); EB = np.full((2, len(bins), 4), np.nan); N = np.zeros((2, len(bins)), int); rng = np.random.default_rng(0)
    for s, tr in enumerate((True, False)):
        for b, c in enumerate(bins):
            k = np.where((z["train"] == tr) & np.isfinite(z["gain"]) & (np.abs(a - c) < 0.75) & (np.abs(P0[:, 1]) < 6))[0]; N[s, b] = len(k)
            if len(k) < 6: continue
            k = rng.permutation(k)[:70]; st = []
            for j in k:
                q = MT.track(g4, 0.01, "direct", P0[j], Q[u[j]]).reshape(sh4 + (2,)).astype(np.float32); q = cv2.remap(q, ix, iy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); W_ = z["W"][j] / z["gain"][j] / z["A"]
                st.append(cv2.remap(np.asarray(W_, np.float32), ((q[..., 0] - x0) / SM.ST).astype(np.float32), ((q[..., 1] - y0) / SM.ST).astype(np.float32), cv2.INTER_LINEAR, borderValue=np.nan))
            st = np.array(st); M[s, b] = np.where(np.isfinite(st).mean(0) > 0.4, np.nanmedian(st, 0), np.nan); PB[s, b] = np.median(P0[k], 0); EB[s, b] = np.median(Q[u[k]], 0)
    np.savez_compressed(DAT + f"slide_{reg}.npz", M=M, bins=bins, PB=PB, EB=EB, N=N, x=z["x"], y=z["y"]); print("bins", list(zip(bins, N[0], N[1])))
    row = [vst([text(cv2.cvtColor(cv2.resize(u8(M[s, b] * 150), None, fx=1.4, fy=1.4), cv2.COLOR_GRAY2BGR), f"{'TRAIN' if s == 0 else 'HELD'} a {bins[b]:.1f} n {N[s, b]}") for s in (0, 1)]) for b in range(len(bins)) if N[:, b].min() >= 6]; cv2.imwrite(REV + f"4c_lidregistered_{reg}.png", vst([hst(row[i:i + 5]) for i in range(0, len(row), 5)]))
if __name__ == "__main__": main(*(sys.argv[1:] or ["nasal"]))
