"""GLINT_SHAPE tear-film figure for one recording: the PRESPEC curves (median dQ vs time since the blink end, 95 % bootstrap CI over
inter-blink intervals) for the primary metric (T hf) and the secondaries, the pupil radius and the T-glint-to-pupil-margin
distance on the same time axis (the confound), and the POST-HOC primary with a cubic in that distance added to the covariates.
Usage: python gs14_tear_fig.py <rid> <blinks_json> <lens_off_s> <out.png>"""
import sys, pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import gs09_tearfilm as tf
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit"); from sessions import REC
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"
def run(rid, bj, lens_off, outp):
    o = tf.run(rid, bj, lens_off); z = np.load(D + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"]); fps = float(z["fps"]); g = M[:, 0].astype(int); NG = g.max() + 1
    pp = np.concatenate([np.load(c)["pupil"] if c else np.full((n, 4), np.nan) for v, c, n in REC[rid][2]])[np.clip(g, 0, None)]
    dist = np.hypot(M[:, cols.index("t_x")] - pp[:, 0], M[:, cols.index("t_y")] - pp[:, 1]) - pp[:, 2]
    full = lambda y: (lambda a: (a.__setitem__(g, y), a)[1])(np.full(NG, np.nan))
    P = np.load(D + rid + "_profile.npz"); nm = list(P["names"]); hf = P["T"][:, nm.index("hf")].astype(float)
    pose = np.load(D + rid + "_pose.npz"); gz = np.full((len(M), 2), np.nan); gz[pose["idx"]] = pose["gaze"]
    X = np.c_[gz[:, 0], gz[:, 1], gz[:, 0] ** 2, gz[:, 1] ** 2, gz[:, 0] * gz[:, 1], M[:, cols.index("limbus_R")], pp[:, 2], dist, dist ** 2, dist ** 3]
    valid = np.isfinite(M[:, cols.index("t_x")]) & (M[:, cols.index("blink")] == 0)
    q = tf.residualise(hf, X, valid); q[~valid] = np.nan
    dQ, BUT, cens, slope, k = tf.curves(full(q), o["ibis"], fps); post = tf.group_curve(dQ, fps); post_km = tf.km_median(BUT, cens)
    conf = {}
    for nmx, y in (("pupil radius (px)", pp[:, 2]), ("T glint to pupil margin (px)", dist)):
        d_, *_ = tf.curves(full(np.where(valid, y, np.nan)), o["ibis"], fps); conf[nmx] = tf.group_curve(d_, fps, nboot=500)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8)); ax = ax.ravel()
    lab = {"T_hf": "PRIMARY: T hf (grey)", "N_hf": "N hf (grey)", "T_rough": "T edge roughness rms (px)", "M_strehl": "M peak / flux"}
    for a, key in zip(ax[:4], ("T_hf", "N_hf", "T_rough", "M_strehl")):
        r = o["res"][key]; a.fill_between(r["t"], r["lo"], r["hi"], alpha=0.3); a.plot(r["t"], r["med"], "k-"); a.axhline(0, color="grey", lw=0.5)
        a.axhline(r["k"], color="r", ls=":", lw=0.8, label="BUT threshold k = %.3g" % r["k"])
        a.set_title("%s\nKM median BUT %s s, break-ups %.0f %% of %d IBIs" % (lab[key], "%.1f" % r["km"] if np.isfinite(r["km"]) else "not reached", 100 * (1 - r["cens"].mean()), len(r["cens"])), fontsize=9)
        a.set_xlabel("s since blink end"); a.set_ylabel("dQ (residualised)"); a.legend(fontsize=7)
    a = ax[4]
    for (nmx, (t, med, lo, hi, cnt)), col in zip(conf.items(), ("C1", "C2")):
        a.fill_between(t, lo, hi, color=col, alpha=0.3); a.plot(t, med, color=col, label=nmx)
    a.axhline(0, color="grey", lw=0.5); a.legend(fontsize=8); a.set_xlabel("s since blink end"); a.set_ylabel("change from 0.3-1.3 s (px)"); a.set_title("the confound: the pupil re-dilates after each blink,\nso its margin creeps into the T glint's halo", fontsize=9)
    a = ax[5]; t, med, lo, hi, cnt = post; a.fill_between(t, lo, hi, alpha=0.3); a.plot(t, med, "k-"); a.axhline(0, color="grey", lw=0.5)
    a.set_title("POST-HOC: T hf with a cubic in the glint-margin distance added\nKM median BUT %s s, break-ups %.0f %%" % ("%.1f" % post_km if np.isfinite(post_km) else "not reached", 100 * (1 - cens.mean())), fontsize=9)
    a.set_xlabel("s since blink end"); a.set_ylabel("dQ")
    for a in ax: a.set_xlim(0, 10)
    fig.suptitle("%s tear film from glint quality: %d inter-blink intervals >= 3 s after lens removal (median %.1f s); n per bin falls from %d at 1 s to %d at 6 s and %d at 10 s" % (
        rid, len(o["ibis"]), np.median(np.diff(o["ibis"], axis=1)) / fps, o["res"]["T_hf"]["cnt"][3], o["res"]["T_hf"]["cnt"][23], o["res"]["T_hf"]["cnt"][39]), fontsize=10)
    plt.tight_layout(); plt.savefig(outp, dpi=100)
    pickle.dump(dict(o=o, post=post, post_km=post_km, post_cens=cens, post_slope=slope, conf=conf), open(outp.replace(".png", ".pkl"), "wb"))
if __name__ == "__main__":
    a = sys.argv; run(a[1], a[2], float(a[3]), a[4])
