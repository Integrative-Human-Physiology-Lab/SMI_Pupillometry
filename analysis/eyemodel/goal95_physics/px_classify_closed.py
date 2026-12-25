"""Apply the validated line classifier (px_lines features, px_validate Soft) to the closed-lid model's strands (snapshot crop_s2: 191 upper + 148 lower).
Frames: 60 of the 508 usable closed frames spread over the lid sway (alternate runs train / held inside px_validate.features).
Real controls: strands that MUST be lashes = upper strands with a visible root (contrast >= 0.12 within 25 px of the margin) and peak contrast >= 0.35."""
from px_validate import *
def real_scene(box, n=60):
    z = np.load(DA.LM + "goal95/closed/frames_all.npz"); g = z["g"]; ix = {int(f): i for i, f in enumerate(PO["frames"])}; k = np.array([i for i in range(len(g)) if int(g[i]) in ix]); rx = np.array([PO["pose"][ix[int(g[i])]][0] for i in k]); k = k[np.argsort(rx)][np.linspace(0, len(k) - 1, n).astype(int)]; k = np.sort(k); x0, x1, y0, y1 = box; Y0 = 705
    im = np.stack([z["I"][i][y0 - Y0:y1 - Y0, x0:x1].astype(np.float32) for i in k]); mr = PO["ref_margin"]; mr = mr[np.isfinite(mr[:, 1])]; return dict(im=im, poses=np.array([PO["pose"][ix[int(g[i])]] for i in k]), margin=mr, x0=x0, y0=y0, w=x1 - x0, h=y1 - y0)
def strands(tag="crop_s2"):
    from scipy.interpolate import BSpline
    z = np.load(DAT + f"snap_str_{tag}.npz"); kn = np.r_[[0] * 4, np.linspace(0, 1, 5)[1:-1], [1] * 4]; u = np.linspace(0, 1, 21); u[-1] -= 1e-9; B = np.stack([BSpline(kn, np.eye(7)[i], 3)(u) for i in range(7)], 1); out = []
    for nm in ("up", "lo"):
        for j, c in enumerate(z[nm + "_c"]): w, a, r = np.exp(z[nm + "_lw"][j]), np.exp(z[nm + "_la"][j]), np.exp(z[nm + "_lr"][j]); con = float((1 - np.exp(-a * np.interp(np.linspace(0, 2, 4), [0, 1, 2], w) / np.sqrt(np.interp(np.linspace(0, 2, 4), [0, 1, 2], w) ** 2 + 1.6))).max()); out.append(dict(kind=nm, id=j, q=B @ c, con=con, dark=bool(r.mean() < .02), rootc=float(1 - np.exp(-a[0]))))
    return out
def load_clf():
    import glob; fs = sorted(glob.glob(DAT + "synth_feat_*.pkl")); E = [(i, e) for i, f in enumerate(fs) for e in pickle.load(open(f, "rb"))["f"]]; return np.array([i for i, _ in E]), np.stack([vec(e) for _, e in E]), np.array([e["kind"] for _, e in E]), [e for _, e in E]
if __name__ == "__main__":
    sc, X, kd, _ = load_clf(); y = np.array([CL.index(lab(k)) for k in kd]); clf = Soft(X, y); S = real_scene((1200, 1440, 785, 1035)); L = [l for l in strands() if l["dark"] and l["con"] >= .1]; S["lines"] = L; f = features(S, jitter=0.0); 
    ids = []
    for l in L:                                               # same acceptance as features(), to keep the ids
        k = clipq(l["q"], S); q = l["q"][k]
        if len(q) >= 5 and resample(q if q[0, 1] <= q[-1, 1] else q[::-1])[1] >= 40: ids.append(l)
    assert len(ids) == len(f); P = clf.p(np.stack([vec(e) for e in f])); j = P.argmax(1); c = P.max(1) >= .9; kind = np.array([l["kind"] for l in ids]); print("dark strands", len(L), "scored", len(f))
    for nm in ("up", "lo"): m = kind == nm; print("  fitted as", nm, m.sum(), {CL[a]: int(((j == a) & c & m).sum()) for a in range(3)}, "undetermined", int((~c & m).sum()))
    ctl = np.array([l["kind"] == "up" and l["con"] > .35 and l["rootc"] > .12 for l in ids]); print("  real control (strong rooted upper lashes)", ctl.sum(), {CL[a]: int(((j == a) & c & ctl).sum()) for a in range(3)}, "undetermined", int((~c & ctl).sum())); print("  unexplained share of the best law, median %.2f (synthetic %.2f)" % (np.nanmedian([e["e_best"] for e in f]), np.nanmedian([e["e_best"] for e in load_clf()[3]])))
    json.dump([dict(kind=l["kind"], id=l["id"], label=CL[a] if b else "undetermined", p=[round(float(v), 3) for v in p], e_best=e["e_best"], light=e["light"]) for l, a, b, p, e in zip(ids, j, c, P, f)], open(OUT + "closed_strand_labels.json", "w"), indent=1)
