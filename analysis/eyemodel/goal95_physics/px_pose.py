"""Eye pose of every hour sample: gaze (2) + globe T x/y (2), from the limbus v6 centre (where calibrated) + both LED glints (exact
specular point), LEDs = RIG_REFIT / light_model refit. Frames without a limbus: glints + T held at the time-interpolated block value
(flag src 1). -> data/hour_pose.npz: P (n, 4), src (0 limbus + glints, 1 glints only, -1 none), glint px, residual px, pupil fit."""
from px_common import *
sys.path.insert(0, DA.LM + "light_model/code"); import rig
CD = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/"
def model(P):
    g, T = P[:, :2], np.c_[P[:, 2:4], np.zeros(len(P))]; return rig.limbus_px(g, T), rig.glint_px(g, T, LED["T"]), rig.glint_px(g, T, LED["Nfar"])
def solve(L, gt, gn, wL, T0, wT, it=25):
    n = len(gt); P = np.c_[np.zeros((n, 2)), T0]; lam = np.full(n, 1e-3); h = np.array([1e-3, 1e-3, 1e-4, 1e-4])
    def res(P):
        l, a, b = model(P); return np.concatenate([(l - L) * wL[:, None], a - gt, b - gn, (P[:, 2:4] - T0) * wT[:, None]], 1)
    r0 = res(P)
    for _ in range(it):
        J = np.stack([(res(P + h[k] * np.eye(4)[k]) - r0) / h[k] for k in range(4)], -1); A = np.einsum("nri,nrj->nij", J, J) + lam[:, None, None] * np.eye(4); st = np.linalg.solve(A, -np.einsum("nri,nr->ni", J, r0)[..., None])[..., 0]
        Pn = P + st; rn = res(Pn); b = (rn ** 2).sum(1) < (r0 ** 2).sum(1); P[b] = Pn[b]; r0[b] = rn[b]; lam = np.where(b, lam * .3, lam * 10)
    return P, r0
def glints(im):
    m = (im[380:760, 120:1000] > 232).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); c = [(st[i, 4], cen[i, 0] + 120, cen[i, 1] + 380) for i in range(1, n) if 60 <= st[i, 4] < 2500]
    best = None
    for a in c:
        for b in c:
            dx = b[1] - a[1]
            if 440 < dx < 520 and abs(b[2] - a[2] + 29) < 25 and (best is None or a[0] + b[0] > best[0]): best = (a[0] + b[0], a[1], a[2], b[1], b[2])
    return best[1:] if best else (np.nan,) * 4
def main():
    mm, m = hour(); g = m["g"]; Z = [np.load(CD + f) for f in ("calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz", "calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz")]
    LX = np.r_[Z[0]["limbus_x"], Z[1]["limbus_x"]][g] - DA.OFF; LY = np.r_[Z[0]["limbus_y"], Z[1]["limbus_y"]][g]; pu = np.r_[Z[0]["pupil"], Z[1]["pupil"]][g]
    G = np.array([glints(grey(mm, i)) if m["n_mean"][i] else (np.nan,) * 4 for i in range(len(g))]); ok = np.isfinite(G).all(1); lim = np.isfinite(LX)
    P = np.full((len(g), 4), np.nan); src = np.full(len(g), -1); r = np.full(len(g), np.nan)
    a = np.where(ok & lim)[0]; P[a], ra = solve(np.c_[LX, LY][a], G[a, :2], G[a, 2:], np.ones(len(a)), np.tile([0.44, -0.4], (len(a), 1)), np.zeros(len(a))); r[a] = np.sqrt((ra[:, :6] ** 2).sum(1) / 3); src[a] = 0
    good = a[r[a] < 6]; T0 = np.c_[[np.interp(g, g[good], cv2.blur(P[good, k][:, None], (1, 31)).ravel()) for k in (2, 3)]].T; b = np.where(ok & ~lim)[0]
    if len(b): P[b], rb = solve(np.zeros((len(b), 2)), G[b, :2], G[b, 2:], np.zeros(len(b)), T0[b], np.full(len(b), 200.0)); r[b] = np.sqrt((rb[:, 2:6] ** 2).sum(1) / 2); src[b] = 1
    np.savez(DAT + "hour_pose.npz", P=P, src=src, G=G, res=r, pupil=pu, lim=np.c_[LX, LY]); print("samples", len(g), "both glints", ok.sum(), "with limbus", len(a), "residual px med/p90", np.nanpercentile(r[a], [50, 90]).round(2), "glints only", len(b), np.nanpercentile(r[b], [50, 90]).round(2) if len(b) else "")
    f = np.argmin(np.abs(g - 48686)); print("f531 sample", g[f], P[f].round(3), r[f])
if __name__ == "__main__": main()
