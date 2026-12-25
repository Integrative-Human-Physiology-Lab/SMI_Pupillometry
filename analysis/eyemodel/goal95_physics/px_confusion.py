"""Confusion matrix of the line classifier on synthetic scenes held out from its fit (leave-3-scenes-out), what each test contributes, and how much
lid motion / how many frames it needs."""
from px_classify_closed import *
sc, X, kd, E = load_clf(); y = np.array([CL.index(lab(k)) for k in kd]); u = np.unique(sc); folds = np.array_split(u, 4); print("scenes", len(u), "lines", len(y), {k: int((kd == k).sum()) for k in np.unique(kd)})
def cv(cols):
    P = np.zeros((len(y), 3)); mk = np.ones(len(FE), bool); mk[:] = False; mk[cols] = True
    for f in folds: te = np.isin(sc, f); Z = np.where(mk, X, 0.0); c = Soft(Z[~te], y[~te], it=1200); P[te] = c.p(Z[te])
    return P
P = cv(np.arange(len(FE))); print("\nALL TESTS, label only if posterior >= 0.9:"); table(P, kd); print("\nforced choice (no undetermined):"); table(P, kd, 0.0)
bal = lambda P: np.mean([(P.argmax(1) == a)[y == a].mean() for a in range(3)])
print("\nbalanced accuracy, forced: all %.2f (chance 0.33)" % bal(P)); G = dict(motion=[0, 1, 2], wrong_light=[3], focus=[4], depth=[5], root=[6], texture=[7], sparkle=[8], pairing=[9])
for k, c in G.items(): print("   %-12s alone %.2f   all but it %.2f" % (k, bal(cv(c)), bal(cv([i for i in range(len(FE)) if i not in c]))))
sh = (kd == "shadow_up") | (kd == "lash_up"); dep = X[:, 5]; print("\nshadow vs lash, by line darkness:"); 
for lo, hi in ((0, .08), (.08, .16), (.16, .3), (.3, 1)): m = (dep >= lo) & (dep < hi); print("   darkness %.2f-%.2f: shadows %d right %.0f%%, upper lashes %d right %.0f%%" % (lo, hi, (m & (kd == "shadow_up")).sum(), 100 * np.mean(P.argmax(1)[m & (kd == "shadow_up")] == 1) if (m & (kd == "shadow_up")).any() else 0, (m & (kd == "lash_up")).sum(), 100 * np.mean(P.argmax(1)[m & (kd == "lash_up")] == 0) if (m & (kd == "lash_up")).any() else 0))
