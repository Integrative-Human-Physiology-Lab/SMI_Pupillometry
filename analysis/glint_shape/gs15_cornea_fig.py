"""GLINT_SHAPE corneal-map figure: per gaze bin (5-min block x 0.5 deg), the measured deconvolved source-image ellipse of T and N
(axis ratio minor/major, major-axis angle, size) against the glint's position on the cornea (sphere apex coordinates, mm), with the
held-out predictions of the sphere (M0) and the aspheric (M1, Q fitted) models. Usage: python gs15_cornea_fig.py <rid> <R0>"""
import sys, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import gs08_cornea as gc, gs_optics as o
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit"); import rrmodel as rr, rig
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/"
def run(rid, R0):
    J = json.load(open(D + "CORNEA_%s_R%.2f%s.json" % (rid, R0, "" if gc.SOLID else "_nosolid"))); p = np.load(D + "crops/" + rid + "_pose.npz"); rr.MAG = float(p["m"]); rr.ROLL = float(p["roll"])
    R, fps = gc.load(rid); B = gc.binned(R, t_from=477.1 if rid == "BN_070622_L" else 0.0); Lt, Ln = p["Lt"], p["Ln"]
    gz = np.array([b["gaze"] for b in B]); T = np.array([b["T"] for b in B]); A, ex, ey, ez = o.frames(gz, T)
    sph = (rig.COR_R, rig.COR_R, 0.0); _, xyT = o.specular(Lt, sph, A, ex, ey, ez); _, xyN = o.specular(Ln, sph, A, ex, ey, ez)
    ho = np.array([b["block"] % 2 == 1 for b in B])
    preds = {}
    for k in ("0", "1"):
        f = J["fits"][k]; preds[k] = gc.predict(B, tuple(f["cor"]), f["alpha"], np.array(f["src"]), Lt, Ln)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    for row, (g, xy, key, ki) in enumerate((("T (temporal)", xyT, "CT", 0), ("N (nasal)", xyN, "CN", 1))):
        a, b, ang = gc.axes(np.array([bb[key] for bb in B])); r = b / a
        for k, col, lab in (("0", "C0", "M0 sphere r %.2f" % R0), ("1", "C3", "M1 aspheric, Q %.2f" % J["fits"]["1"]["cor"][2])):
            ap, bp, angp = gc.axes(preds[k][ki]); o_ = np.argsort(xy[:, 0])
            ax[row, 0].plot(xy[ho, 0], (bp / ap)[ho], "o", ms=3, color=col, mfc="none", label=lab + " (held-out bins)")
            ax[row, 1].plot(xy[ho, 0], angp[ho], "o", ms=3, color=col, mfc="none")
            ax[row, 2].plot(xy[ho, 0], np.sqrt(ap * bp)[ho], "o", ms=3, color=col, mfc="none")
        sc = ax[row, 0].scatter(xy[:, 0], r, c=xy[:, 1], s=[min(60, bb["n"]) for bb in B], cmap="viridis", edgecolor="k", lw=0.3, label="measured (colour = vertical position, mm)")
        ax[row, 1].scatter(xy[:, 0], ang, c=xy[:, 1], s=20, cmap="viridis", edgecolor="k", lw=0.3)
        ax[row, 2].scatter(xy[:, 0], np.sqrt(a * b), c=xy[:, 1], s=20, cmap="viridis", edgecolor="k", lw=0.3)
        ax[row, 0].set_ylabel("%s axis ratio minor / major" % g); ax[row, 1].set_ylabel("major-axis angle (deg, image)"); ax[row, 2].set_ylabel("sqrt(a b), px")
        for c_ in range(3): ax[row, c_].set_xlabel("glint position on the cornea, horizontal (mm from the apex, + = image left / temporal)")
        ax[row, 0].legend(fontsize=7); plt.colorbar(sc, ax=ax[row, 2], label="vertical position on the cornea (mm)")
    fits = J["fits"]
    fig.suptitle("%s keratometry from glint SHAPE: %d frames in %d gaze bins (5-min blocks, even = fit, odd = held out).  Held-out ratio correlation: sphere T %.2f / N %.2f, aspheric T %.2f / N %.2f" % (
        rid, J["n_frames"], J["n_bins_train"] + J["n_bins_held"], fits["0"]["held_ratio_corr"]["T"], fits["0"]["held_ratio_corr"]["N"], fits["1"]["held_ratio_corr"]["T"], fits["1"]["held_ratio_corr"]["N"]), fontsize=10)
    plt.tight_layout(); plt.savefig(D + "FIG_CORNEA_%s.png" % rid, dpi=100)
if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]))
