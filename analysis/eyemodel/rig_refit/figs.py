"""Pictures for RIG_REFIT/RESULTS.md (repo .venv, CPU). Raw pixels (RIGHT eyes flipped to the left convention: nasal = image right).
GLINTS_<side>.png: one held-out raw frame per recording, crop about the limbus. Green +: observed glints; red x: OLD shared rig
(its own per-recording m, roll, dz(t) refit: the fair version); cyan o: PROPOSED shared rig (per-recording m, roll, dz(t)). Every predicted glint comes from a pose
solved with the limbus + the OTHER glint. Yellow circle: limbus (v6 calibration).
PROFILE.png: LED distance profiles (train cost vs fixed distance of one LED, the other LED + every dz refit)."""
import sys, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import fit as F, rrmodel as M
from grab_frames import grab
from sessions import OUT
def glints(side):
    S = F.load_part(side + "_shared"); rids = S["rids"]; NEW = (np.array(S["LED_temporal"]), np.array(S["LED_nasal"])); OLD = M.LEDS_OLD
    n = len(rids); nc = 3; nr = int(np.ceil(n / nc)); fig, ax = plt.subplots(nr, nc, figsize=(7.2 * nc, 4.6 * nr)); ax = np.atleast_2d(ax)
    for a, r in zip(ax.ravel(), rids):
        H = F.data(r)["held"]; cr = np.load(OUT + "crops/%s.npz" % r); have = sorted(int(k) for k in cr.files); hs = set(H["g"].tolist())
        cand = [g for g in have if g in hs]
        if cand: gg = cand[len(cand) // 2]; img = cr[str(gg)]
        else: gg = int(H["g"][len(H["g"]) // 2]); img = grab(r, [gg])[gg]
        i = int(np.where(H["g"] == gg)[0][0]); D1 = {k: v[i:i + 1] for k, v in H.items()}; cx, cy = D1["LIM"][0]; LR = D1["LR"][0]
        x0, y0 = int(np.clip(cx - 1.45 * LR, 0, 1451 - 2.9 * LR)), int(np.clip(cy - 0.9 * LR, 0, 1080 - 1.8 * LR)); w, h = int(2.9 * LR), int(1.8 * LR)
        a.imshow(img[y0:y0 + h, x0:x0 + w], cmap="gray", vmin=0, vmax=255)
        a.add_patch(plt.Circle((cx - x0, cy - y0), LR, fill=False, color="yellow", lw=0.8))
        errs = {}
        for name, L, po, col, mk in (("old rig", OLD, S["poses_old_rig"][r], "red", "x"), ("proposed", NEW, S["poses"][r], "cyan", "o")):
            en, et, Pa, Pb = F.evalrec(r, po, *L, D1); pn = D1["GN"][0] + en[0]; pt = D1["GT"][0] + et[0]; errs[name] = (np.linalg.norm(et[0]), np.linalg.norm(en[0]))
            for p, lab in ((pt, name), (pn, None)): a.plot(p[0] - x0, p[1] - y0, mk, ms=13, mew=2, mfc="none", color=col, label=lab)
        for p, lab in ((D1["GT"][0], "observed"), (D1["GN"][0], None)): a.plot(p[0] - x0, p[1] - y0, "+", ms=16, mew=1.4, color="lime", label=lab)
        a.set_xlim(0, w); a.set_ylim(h, 0)
        a.set_title("%s  raw g %d (%.1f min, held-out)\nold T/N %.0f/%.0f px   proposed T/N %.1f/%.1f px" % (r, gg, D1["t"][0] / 60, *errs["old rig"], *errs["proposed"]), fontsize=10); a.axis("off")
    for a in ax.ravel()[n:]: a.axis("off")
    ax.ravel()[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("%s unit: glints predicted from limbus + the OTHER glint (held-out 5-min blocks). red x old shared rig, cyan o proposed shared rig, green + observed%s" % (
        "LEFT" if side == "L" else "RIGHT", "" if side == "L" else " (right eye shown mirrored: nasal = image right)"), fontsize=12)
    fig.tight_layout(); fig.savefig(OUT + "GLINTS_%s.png" % side, dpi=70); plt.close(fig)
def profile():
    import glob
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for a, side in zip(ax, "LR"):
        for which, col in (("t", "C0"), ("n", "C1")):
            pts = []
            for fn in glob.glob(OUT + "parts/%s_profile_%s_*.json" % (side, which)): pts += json.load(open(fn))["profile"]
            if not pts: continue
            pts = sorted(pts, key=lambda p: p["r_mm"]); c0 = min(p["cost"] for p in pts)
            a.plot([p["r_mm"] for p in pts], [2 * (p["cost"] - c0) for p in pts], "o-", color=col, label="%s LED distance fixed" % ("temporal" if which == "t" else "nasal"))
        a.set_xscale("log"); a.set_xlabel("LED distance from the globe centre (mm)"); a.set_ylabel("2 x (train cost - best point)  (soft-L1, sigma 1.5 px)")
        a.set_title("%s unit: LED distance profile" % ("LEFT" if side == "L" else "RIGHT")); a.legend(); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT + "PROFILE.png", dpi=80); plt.close(fig)
if __name__ == "__main__":
    w = sys.argv[1:] or ["L", "R", "profile"]
    for s in "LR":
        if s in w: glints(s)
    if "profile" in w: profile()
