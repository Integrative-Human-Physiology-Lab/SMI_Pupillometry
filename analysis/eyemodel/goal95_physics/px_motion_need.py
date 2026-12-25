"""How many frames / how much lid motion does the classifier need? Features recomputed on the 4 saved synthetic scenes with fewer frames or less sway."""
from px_classify_closed import *
sc, X, kd, _ = load_clf(); y = np.array([CL.index(lab(k)) for k in kd]); SC = [s for s in (0, 4, 8, 12) if os.path.exists(DAT + f"synth_scene_{s}.pkl")]; clf = Soft(X[~np.isin(sc, SC)], y[~np.isin(sc, SC)]); res = {}
for nm in ("all 60 frames", "30 frames", "12 frames", "half the sway", "quarter of the sway"):
    P, K, sw = [], [], []
    for s in SC:
        S = pickle.load(open(DAT + f"synth_scene_{s}.pkl", "rb")); rx = S["poses"][:, 0]; n = len(rx); sel = np.arange(n)
        if nm[0].isdigit(): sel = np.linspace(0, n - 1, int(nm.split()[0])).astype(int)
        elif "sway" in nm: w = np.ptp(rx) * (.5 if "half" in nm else .25) / 2; sel = np.nonzero(np.abs(rx - np.median(rx)) < w)[0]
        f = features(S, sel=sel, seed=s); P.append(clf.p(np.stack([vec(e) for e in f]))); K += [e["kind"] for e in f]; sw.append(np.ptp(rx[sel]))
    P = np.concatenate(P); K = np.array(K); y_ = np.array([CL.index(lab(k)) for k in K]); d = P.max(1) >= .9; r = P.argmax(1) == y_; b = [np.mean(r[y_ == a]) for a in range(3)]; print("%-20s sway %.1f deg | decided %.0f%%, right among decided %.0f%% | forced: lash %.2f shadow %.2f still %.2f" % (nm, np.mean(sw), 100 * d.mean(), 100 * r[d].mean(), *b), flush=True)
