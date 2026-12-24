"""Pictures for checking strand models by eye (repo .venv, CPU only; numpy re-implementation of the closure poses):
  <name>_overlay.png : raw frames (open reference O 63520, a closed TRAIN frame, a closed HELD-OUT frame, f531 block median) with the
                       model's strands projected through each frame's pose (red = opacity > 0.3, yellow = fainter)
  <name>_3d.png      : side (z-y) and top (x-z) views of the model in the O lid frame, with fullrec lash3d_r3 for comparison
usage: strand_view.py MODEL.npz [label]"""
import sys, json, numpy as np, cv2
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import geom_bn as G
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/"; DET = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/detector/"
def R_(ax, d):
    a = np.radians(d); c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[ax]
def proj(P):
    v = P - G.C_REF; z = v @ G.Fw; sx = G.W / 2 + G.F * (v @ G.Rt) / z; sy = G.H / 2 + G.F * (v @ G.Up) / z; return np.stack([G.W - 1 - sx, G.H - sy], -1)
def main():
    path = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else path.split("/")[-1][:-4]; z = np.load(path, allow_pickle=True)
    if "pts" in z.files: S = list(z["pts"]); op = z["opac"]
    else: S = [np.asarray(s, float) for s in z["strands"]]; op = np.ones(len(S))
    tco = [float(x) for x in z["tco"]] if "tco" in z.files else list(json.load(open(OUT + "pose/C1_TCO.json"))["rot_deg"].values()) + [0, 0, 0]
    sets = json.loads(str(z["sets"])) if "sets" in z.files else None
    W = np.load(OUT + "windows/C1.npy", mmap_mode="r"); w0 = int(np.load(OUT + "windows/C1_frames.npy")[0]); cp = np.load(OUT + "pose/C1_closedM.npz"); cidx = {int(g): i for i, g in enumerate(cp["frames"])}
    ORF = np.load(OUT + "O_ref.npz"); M = ORF["M_f531_to_O"]
    Rco = R_("z", tco[2]) @ R_("y", tco[1]) @ R_("x", tco[0])
    def pc(g):
        p = cp["pose"][cidx[g]]; Rt = R_("z", p[1]) @ R_("x", p[0]); return Rt @ Rco, Rt @ np.array(tco[3:6]) + np.array([p[2], p[3], 0.0])
    ct = sets["closed_train"][10] if sets else 62714; ch = sets["closed_held"][10] if sets else 62718
    blk = np.load(DET + "_cache/blk_481_581.npz")["median"].astype(np.float32); blk = np.where(np.isfinite(blk), blk, np.nanmedian(blk))
    rx0 = -float(M[1, 2]) / 15.5
    panels = [("open reference O 63520 (pose = identity)", ORF["O"], np.eye(3), np.zeros(3)), (f"closed TRAIN {ct}", np.array(W[ct - w0]), *pc(ct)),
              (f"closed HELD-OUT {ch}", np.array(W[ch - w0]), *pc(ch)), ("f531 (block median 481-581), pose Rx(rx0)", blk, R_("x", rx0), np.zeros(3))]
    fig, ax = plt.subplots(4, 2, figsize=(22, 26))
    for k, (t, im, Rm, tv) in enumerate(panels):
        ys = slice(0, 700) if k in (0, 3) else slice(380, 1080)
        for j in range(2):
            ax[k, j].imshow(im[ys], cmap="gray", vmin=0, vmax=255, extent=[0, G.W, ys.stop, ys.start]); ax[k, j].set_title(f"{label}: {t}" + ("" if j == 0 else "  + strands"), fontsize=11)
        for P, o in zip(S, op):
            q = proj(np.asarray(P) @ Rm.T + tv); ax[k, 1].plot(q[:, 0], q[:, 1], "-", color="r" if o > 0.3 else "y", lw=0.8 if o > 0.3 else 0.4, alpha=0.9 if o > 0.3 else 0.5)
        for j in range(2): ax[k, j].set_xlim(0, G.W); ax[k, j].set_ylim(ys.stop, ys.start)
    plt.tight_layout(); plt.savefig(path[:-4] + "_overlay.png", dpi=55); plt.close()
    L3 = [np.asarray(s, float) for s in np.load("D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/gh/lash3d_r3_in_O.npz", allow_pickle=True)["strands"]]
    fig, ax = plt.subplots(1, 2, figsize=(18, 7)); th = np.linspace(0, np.pi, 200)
    for a_, (i, j, xl, yl) in zip(ax, ((2, 1, "z (mm, - toward camera)", "y (mm, up)"), (0, 2, "x (mm, + temporal)", "z (mm)"))):
        for P in L3: a_.plot(P[:, i], P[:, j], "-", color="0.6", lw=0.8)
        for P, o in zip(S, op):
            if o > 0.3: P = np.asarray(P); a_.plot(P[:, i], P[:, j], "r-", lw=0.9); a_.plot(P[0, i], P[0, j], "k.", ms=3)
        if (i, j) == (2, 1): t_ = np.linspace(0, 2 * np.pi, 400); a_.plot(13.36 * np.cos(t_), 13.36 * np.sin(t_), "b--", lw=0.6)
        a_.set_xlabel(xl); a_.set_ylabel(yl); a_.set_aspect("equal"); a_.grid(alpha=0.3)
    ax[0].set_title(f"{label} (red, opacity > 0.3; black dot = root) vs fullrec lash3d_r3 (grey); O lid frame; blue dashed = skin shell r 13.36")
    plt.tight_layout(); plt.savefig(path[:-4] + "_3d.png", dpi=70); plt.close(); print("wrote", path[:-4] + "_overlay.png / _3d.png")
if __name__ == "__main__":
    main()
