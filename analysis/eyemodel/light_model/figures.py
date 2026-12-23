"""Pictures for RESULTS.md (repo .venv). Raw pixels with real vs predicted overlays. FULL-FRAME px in the data; pictures are
drawn in picture px (full - 235).
  GLINTS_HELDOUT.png    : held-out frames, observed glints vs predicted (old shared-rig LEDs / proposed LEDs), each glint predicted
                          from a pose solved with the limbus + the OTHER glint.
  FAIR_TEST_<rid>.png   : one held-out reopening, 3 frames: observed shadow-track points vs BA light / direct-view lash / nasal LED
                          predictions (all anchored at the steady frame only).
  PENUMBRA.png          : streak width vs spread coefficient with the disc-source predictions; crops of measured streaks."""
import sys, json, pickle, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/code")
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/"
def glints_fig():
    src = open(OUT + "code/led_refit.py", encoding="utf-8").read().split("t0 = time.time()")[0]; ns = {}; exec(src, ns)
    crops = np.load(OUT + "_scratch/crops.npz"); gs = sorted(int(k) for k in crops.files); g = ns["g"]; RIGP = json.load(open(OUT + "PROPOSED_RIG_LEDS.json"))
    NEW = (np.array(RIGP["LED_temporal"]["pos_mm"]), np.array(RIGP["LED_nasal"]["pos_mm"])); OLD = (np.array(RIGP["old_shared_rig"]["LED_temporal"]), np.array(RIGP["old_shared_rig"]["LED_nasal"]))
    ho = [x for x in gs if (x // 9000) % 2 == 1 and x in set(g.tolist())]; pick = [ho[int(i)] for i in np.linspace(0, len(ho) - 1, 4)]
    fig, ax = plt.subplots(1, 4, figsize=(22, 6.5))
    for a, gg in zip(ax, pick):
        i = int(np.where(g == gg)[0][0]); idx = np.array([i]); img = crops[str(gg)]; cx, cy = ns["LIM"][i]
        x0, y0 = int(max(cx - 420, 0)), int(max(cy - 260, 0)); a.imshow(img[y0:y0 + 520, x0:x0 + 840], cmap="gray", vmin=0, vmax=255)
        for name, L, col, mk in (("old shared rig", OLD, "red", "x"), ("proposed", NEW, "cyan", "o")):
            Pa = ns["solve_pose"](*L, idx, (1, 1, 0)); Pb = ns["solve_pose"](*L, idx, (1, 0, 1)); pn = ns["model"](Pa, *L)[2][0]; pt = ns["model"](Pb, *L)[1][0]
            for p in (pn, pt): a.plot(p[0] - x0, p[1] - y0, mk, ms=14, mew=2, mfc="none", color=col, label=name if p is pn else None)
        for p in (ns["GT"][i], ns["GN"][i]): a.plot(p[0] - x0, p[1] - y0, "+", ms=18, mew=1.5, color="lime", label="observed" if p is ns["GT"][i] else None)
        a.plot(cx - x0, cy - y0, "s", ms=6, color="yellow", label="limbus centre"); a.set_title("held-out raw frame %d (min %.1f)" % (gg, gg / 1800)); a.axis("off")
    ax[0].legend(loc="lower left", fontsize=9); fig.suptitle("Glints: each predicted from a pose solved with the limbus + the OTHER glint (held-out 5-min blocks). Red x: shared rig LEDs; cyan o: proposed LEDs; green +: observed", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT + "GLINTS_HELDOUT.png", dpi=80); plt.close(fig)
def fair_fig(rid="R08"):
    import fair_lights as FL
    FM = FL.FM; P = pickle.load(open(OUT + "fair_lights_pred.pkl", "rb")); PRED, INFO = P["pred"], P["info"]
    R = FM.Reo(rid); R.set(); keys = [k for k in FL.KEYS if k[0] == rid]; tr = sorted({k[1] for k in keys}); s0 = R.s[R.il]
    orc = {k[2]: v for k, v in INFO.items() if k[0] == "direct_oracle" and k[1] == rid}; DV = {}
    for j in tr:
        oth = [i for i in tr if i != j and i in orc]; near = [i for i in oth if np.linalg.norm(s0[i] - s0[j]) < 80]
        if oth: DV[j] = FL.direct_track(R, j, np.array([float(np.median([orc[i] for i in (near or oth)]))]))[0]
    W = np.load(f"{FL.D}/windows/{rid}.npy", mmap_mode="r"); fr_used = sorted({k[2] for k in keys}); pickf = [fr_used[0], fr_used[len(fr_used) // 2], R.il]
    xs = s0[tr, 0] - 235; ys = s0[tr, 1]; x0, x1 = int(max(xs.min() - 120, 0)), int(min(xs.max() + 120, 1451)); y0, y1 = int(max(ys.min() - 260, 0)), int(min(ys.max() + 120, 1080))
    fig, ax = plt.subplots(1, 3, figsize=(24, 9))
    for a, t in zip(ax, pickf):
        a.imshow(W[t][y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255); n = 0
        for j in tr:
            if not R.sval[t, j] and t != R.il: continue
            o = R.s[t, j] - [235, 0]; a.plot(o[0] - x0, o[1] - y0, "o", ms=7, mfc="none", mew=1.6, color="lime", label="observed shadow track" if n == 0 else None)
            for name, col, mk in (("BA fit-set light (LOO)", "yellow", "x"), ("H1 refit LED nasal", "cyan", "^")):
                p = PRED.get((("BA fit-set light (LOO for L Scratch), -9.0/+13.9" if name.startswith("BA") else name), rid, j))
                if p is not None and np.isfinite(p[t]).all(): a.plot(p[t, 0] - 235 - x0, p[t, 1] - y0, mk, ms=8, mew=1.6, color=col, mfc="none", label=name if n == 0 else None)
            if j in DV and np.isfinite(DV[j][t]).all(): a.plot(DV[j][t, 0] - 235 - x0, DV[j][t, 1] - y0, "s", ms=7, mew=1.4, mfc="none", color="magenta", label="H3 direct-view lash (neighbour depth)" if n == 0 else None)
            n += 1
        a.set_title("%s raw frame %d (%d frames before steady)" % (rid, R.frames[t], R.il - t)); a.axis("off")
    ax[0].legend(loc="lower left", fontsize=10); fig.suptitle("Fair held-out test, %s: every predictor is anchored ONLY at the steady frame (right); left / middle are predictions" % rid, fontsize=13)
    fig.tight_layout(); fig.savefig(OUT + f"FAIR_TEST_{rid}.png", dpi=75); plt.close(fig)
def penumbra_fig():
    z = np.load(OUT + "penumbra.npz"); pj = json.load(open(OUT + "penumbra.json")); good = z["good"]; g = z["g_px_per_rad"]; s = z["sigma"]; s0 = pj["sigma0_px"]
    fig = plt.figure(figsize=(22, 10)); a = fig.add_axes([0.04, 0.08, 0.36, 0.84])
    a.scatter(g[good], s[good], s=18, c="k", label="measured shadow streaks (n %d)" % good.sum()); gg = np.linspace(0, 1500, 100)
    for al, c in ((0.5, "g"), (1.2, "b"), (5, "orange"), (25, "r")): a.plot(gg, np.sqrt(s0 ** 2 + (np.radians(al) * gg / 2) ** 2), color=c, label="disc source alpha %.1f deg" % al)
    a.axhline(np.median(z["lash_sigma"][z["lash_good"]]), ls="--", color="gray", label="direct-view lashes, median sigma"); a.set_ylim(0, 25); a.set_xlabel("spread coefficient |J^T n| (px per rad of source angle)"); a.set_ylabel("streak cross-profile sigma (px)"); a.legend(fontsize=9)
    a.set_title("Shadow width does not grow with caster-receiver distance: alpha = %.2f deg (95%%: %.2f-%.2f)" % (pj["alpha_deg"], pj["alpha_boot_95"][0], pj["alpha_boot_95"][2]), fontsize=10)
    rows = np.load(OUT + "_scratch/penumbra_rows.npy", allow_pickle=True); idx = np.where(good)[0]; pick = idx[np.argsort(g[idx])][np.linspace(0, len(idx) - 1, 8).astype(int)]
    for n, i in enumerate(pick):
        r = rows[i]; W = np.load(f"D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/windows/{r['rid']}.npy", mmap_mode="r"); img = np.array(W[-1]); x, y = r["x"] - 235, r["y"]
        ax = fig.add_axes([0.42 + (n % 4) * 0.145, 0.52 - (n // 4) * 0.45, 0.14, 0.4]); h = 60; xi, yi = int(x), int(y)
        ax.imshow(img[max(yi - h, 0):yi + h, max(xi - h, 0):xi + h], cmap="gray", vmin=0, vmax=255); ax.plot(min(h, xi), min(h, yi), "+", color="lime", ms=12)
        ax.set_title("%s  d %.1f mm  g %.0f\nsigma %.1f px  contrast %.2f" % (r["rid"], r["dist_mm"], r["g_px_per_rad"], r["sigma"], r["contrast"]), fontsize=9); ax.axis("off")
    fig.savefig(OUT + "PENUMBRA.png", dpi=75); plt.close(fig)
if __name__ == "__main__":
    which = sys.argv[1:] or ["glints", "fair", "penumbra"]
    if "glints" in which: glints_fig()
    if "fair" in which: fair_fig("R08"); fair_fig("LS784")
    if "penumbra" in which: penumbra_fig()
    print("done")
