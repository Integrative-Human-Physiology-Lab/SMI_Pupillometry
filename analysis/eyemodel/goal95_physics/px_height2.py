"""TALL OR FLAT x TILT OR SLIDE, decided by the nice shadow. Casters: centreline v2_freeheight (91 strands, height scale 0 = on the lid shell .. 1.5; the f531
picture is the same at every scale). Set fixed in advance: rooted & confidence 2 (PRIMARY); then all strands; each with and without angle_to_margin < 35 deg.
FIT (source softness, scale, motion, light) on even blocks, lid opening -2..5 deg. SCORE on odd blocks: inside that range and at other lid heights. Samples used
by px_casters are excluded. Score = correlation of high-passed -log T with high-passed -log S in the patch window. Optical depth adds over strands, so it is
computed per strand at 7 positions along the lid (0, +-1, +-2.2, +-3.5 mm); a shuffle gives every strand its own non-zero one (200 shuffles).
Usage: px_height2.py <motion k> ; px_height2.py report"""
import sys, json, time
from px_casters import *
torch.set_num_threads(1)
d = np.load(DA.LM + "goal95/centreline/casters_nasal_20261225_v2_freeheight.npz", allow_pickle=True); SI = list(range(0, 13, 2)); SC = d["height_scale"][SI]; PTS = d["pts_mm"][SI].astype(float); RADS = d["radius_mm"][SI]; ABSV = np.clip(d["absorption"], .05, .9); OBSV = d["observed"]; root = d["rooted"]; cf = d["confidence"]; an = d["angle_to_margin_deg"]; N = len(root)
SETS = dict(primary=root & (cf == 2), primary_steep=root & (cf == 2) & (an >= 35), all=np.ones(N, bool), all_steep=an >= 35); SM = np.stack(list(SETS.values())).astype(np.float32)
LIGHTS = {n: S[n] for n in ("LED_N_near", "LED_N_far", "T_mirror", "other_unit_N", "other_unit_T")}
LIGHTS.update({"wrong az 20 el 40": 40 * np.array([-.26, .64, -.72]), "wrong az 70 el 50": 60 * np.array([-.6, .77, -.22]), "wrong az -10 el 10": 1e3 * np.array([.171, .174, -.97])})
used = set(ITR + IHO); r3 = np.random.default_rng(2025)
def pk(t, lo, hi, n): k = [i for i in np.where((tr == t) & (R[:, 1] >= lo) & (R[:, 1] < hi))[0] if i not in used]; return [int(v) for v in r3.choice(k, min(n, len(k)), replace=False)]
FITS = pk(True, -2, 1.5, 5) + pk(True, 1.5, 5, 5); INS = pk(False, -2, 1.5, 6) + pk(False, 1.5, 5, 6); EXT = pk(False, -9, -2, 7) + pk(False, 5, 14, 9); ALLI = FITS + INS + EXT; NF, NI = len(FITS), len(INS)
DS = np.array([0, -1, 1, -2.2, 2.2, -3.5, 3.5]); NSH = 200; rs = np.random.default_rng(11); SH = np.concatenate([np.zeros((1, N), int), rs.integers(1, 7, (NSH, N))]); RL = (1.0, 4.0)
def turn(P, mm): a = mm / 13; Q = P - P531.T; return np.stack([Q[..., 0] * np.cos(a) - Q[..., 2] * np.sin(a), Q[..., 1], Q[..., 0] * np.sin(a) + Q[..., 2] * np.cos(a)], -1) + P531.T
def taus(P, rad, L, i, k, rl):
    """per-strand -log T on the grid (N, ny * nx)"""
    Y = ML.move(P.reshape(-1, 3), i, k).reshape(P.shape); e = unit(Y - L); s = sph(np.broadcast_to(L, Y.shape), e, TJ[i], SCL_R)[0]; S3 = L + s[..., None] * e; lp = np.linalg.norm(Y - L, axis=-1); q = proj(((S3 - TJ[i]) @ RJ[i]) @ P531.R.T + P531.T); ok = np.isfinite(q).all(-1) & (s > lp) & OBSV & (((unit(S3 - TJ[i])) * -e).sum(-1) > .05); sc = CAM.F / 72.0; sig = np.sqrt((rl / 2 * np.nan_to_num(s - lp) / lp * sc) ** 2 + 4.0); q = np.nan_to_num(q); hf = rad * np.nan_to_num(s / lp) * sc; out = np.zeros((N, gx.size), np.float32); m = 4 * sig.max(1) + hf.max(1); w = np.where(ok[..., None], q, np.nan)
    for j in np.where(ok.any(1))[0]:
        lo, hi = np.nanmin(w[j], 0) - m[j], np.nanmax(w[j], 0) + m[j]
        if hi[0] < 930 or lo[0] > 1122 or hi[1] < 300 or lo[1] > 577: continue
        out[j] = -np.log(np.maximum(PS.curve_T(TT(q[j:j + 1]), torch.as_tensor(ok[j:j + 1]), TT(hf[j:j + 1]), TT(sig[j:j + 1]), TT(ABSV[j:j + 1]), TT(grid)).numpy(), 1e-3))
    return out
def cell(L, si, k):
    """-> corr (sets, 1 + NSH, softness, samples)"""
    C = np.zeros((len(SM), NSH + 1, 2, len(ALLI)), np.float32); idx = np.arange(N)
    for b, i in enumerate(ALLI):
        o, m = OB[i]; f = lambda q: cv2.GaussianBlur(q, (0, 0), 6); wm = np.maximum(f(m.astype(np.float32)), 1e-3); on = np.sqrt((o[m] ** 2).sum())
        for a, rl in enumerate(RL):
            t = np.stack([taus(turn(PTS[si], x), RADS[si], L, i, k, rl) for x in DS])
            for h in range(NSH + 1):
                M = (SM @ t[SH[h], idx]).reshape(len(SM), *gx.shape)
                for u in range(len(SM)): v = np.where(m, np.minimum(M[u], 3), 0).astype(np.float32); v = np.where(m, v - f(v) / wm, 0); n = np.sqrt((v ** 2).sum()); C[u, h, a, b] = (v * o).sum() / (n * on) if n > 1e-3 else 0
    return C
def report():
    Z = [np.load(DAT + f"height2_{k}.npz") for k in (0, 1)]; C = np.stack([z["C"] for z in Z]); LN = list(LIGHTS); print("samples: fit", NF, "inside", NI, "other lid heights", len(EXT), "| strands per set", {k: int(v.sum()) for k, v in SETS.items()}); J = {}
    # C (motion, light, scale, set, shuffle, soft, sample)
    trn = C[..., :NF].mean(-1); a = trn.argmax(-1); hs = np.take_along_axis(C, a[..., None, None], -2)[..., 0, NF:]; tb = trn.max(-1); held = hs.mean(-1); rg = np.random.default_rng(0)
    for u, un in enumerate(SETS):
        print("\n=== ", un); print("held-out score by scale", SC)
        for li, ln in enumerate(LN):
            for k in (0, 1): h0 = held[k, li, :, u, 0]; q = np.percentile(held[k, li, :, u, 1:], 95, axis=-1); print("  %-19s %s" % (ln, "slide" if k == 0 else "tilt "), " ".join("%6.3f%s" % (v, "*" if v > p else " ") for v, p in zip(h0, q)), "| fit", " ".join("%.3f" % v for v in tb[k, li, :, u, 0]))
        T_ = tb[:, :, :, u].reshape(-1, NSH + 1); H = held[:, :, :, u].reshape(-1, NSH + 1); X = hs[:, :, :, u][..., NI:].mean(-1).reshape(-1, NSH + 1); b = T_.argmax(0); g = np.arange(NSH + 1); hv, xv = H[b, g], X[b, g]; k, li, si = np.unravel_index(b[0], C.shape[:3]); pv = (1 + (hv[1:] >= hv[0]).sum()) / (NSH + 1); px_ = (1 + (xv[1:] >= xv[0]).sum()) / (NSH + 1)
        print("  chosen on fit blocks:", "tilt" if k else "slide", LN[li], "scale", SC[si], "| held %.3f (shuffles, same selection: median %.3f p95 %.3f) p %.3f | other lid heights %.3f (p95 %.3f) p %.3f" % (hv[0], np.median(hv[1:]), np.percentile(hv[1:], 95), pv, xv[0], np.percentile(xv[1:], 95), px_)); J[un] = dict(motion=int(k), light=LN[li], scale=float(SC[si]), held=float(hv[0]), p=float(pv), ext=float(xv[0]), p_ext=float(px_))
        S0 = hs[:, :, :, u, 0]; B = rg.integers(0, S0.shape[-1], (4000, S0.shape[-1]))
        def diff(A, Bv): e = A - Bv; w = e[B].mean(1); return "%.3f [%.3f, %.3f]" % (e.mean(), *np.percentile(w, [2.5, 97.5]))
        for li, ln in enumerate(LN[:5]): bs = [int(tb[q, li, :, u, 0].argmax()) for q in (0, 1)]; print("   %-14s best scale by fit: slide %.2f, tilt %.2f | held slide - tilt %s | slide: best - flat(0) %s, best - tall(1) %s" % (ln, SC[bs[0]], SC[bs[1]], diff(S0[0, li, bs[0]], S0[1, li, bs[1]]), diff(S0[0, li, bs[0]], S0[0, li, 0]), diff(S0[0, li, bs[0]], S0[0, li, 4])))
    json.dump(J, open(OUT + "height_tilt.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; fig, ax = plt.subplots(2, 5, figsize=(17, 6.4), sharex=True, sharey=True)
    for r_, u in ((0, 0), (1, 2)):
        for li in range(5):
            for k, c, l in ((0, "#0072B2", "slides with the lid"), (1, "#D55E00", "tilts with the lid")): q = ax[r_, li]; q.plot(SC, held[k, li, :, u, 0], c=c, marker="o", label=l); q.fill_between(SC, *np.percentile(held[k, li, :, u, 1:], [5, 95], axis=-1), color=c, alpha=.15, lw=0)
            ax[r_, li].axhline(0, c="k", lw=.5); ax[r_, li].set_title(LN[li].replace("_", " ") + (" (21 good strands)" if r_ == 0 else " (all 91)"), fontsize=10)
        ax[r_, 0].set_ylabel("match with the real shadow, held-out (r)")
    [q.set_xlabel("lash height, 0 = flat on lid, 1 = 7.3 mm lash") for q in ax[1]]; ax[0, 0].legend(fontsize=8); fig.suptitle("Does the nice shadow tell how far the lashes stand out? (band: shuffled lashes, 5-95 %)"); plt.tight_layout(); plt.savefig(REV + "7e_height_tilt.png", dpi=75)
if __name__ == "__main__":
    if sys.argv[1] == "report": report(); sys.exit()
    [OB.__setitem__(i, obs(i)) for i in ALLI]; k = int(sys.argv[1]); C = np.zeros((len(LIGHTS), len(SC), len(SM), NSH + 1, 2, len(ALLI)), np.float32); t0 = time.time()
    for li, (nm, L) in enumerate(LIGHTS.items()):
        for si in range(len(SC)): C[li, si] = cell(L, si, k); print(nm, SC[si], "%.0fs" % (time.time() - t0), flush=True)        # no scores printed: looked at only in the full report
        np.savez(DAT + f"height2_{k}.npz", C=C, fits=FITS, ins=INS, ext=EXT, g=R[ALLI, 0])
