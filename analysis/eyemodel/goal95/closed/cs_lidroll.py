"""Does ONE lid rolling on the globe carry both the skin above the lashes (lidskin.pkl) and Valentin's drawn lid line? Pose per frame from the skin points ONLY (roll + slip); the line drawn at one lid position is lifted to a
shell of radius R (margin) and carried to the other lid position; across-line miss, signed (+ = carried line lower in the picture than the drawn one). usage: cs_lidroll.py"""
from cs_joint import *
TL = D_ + "../"; VL = {int(k): np.array(v, float) - [235, 0] for k, v in json.load(open(TL + "lid_line/valentin_lid.json")).items() if k.isdigit() and int(k) != 42958}; SK = {f: v + [900 - 235, 0] for f, v in pickle.load(open(D_ + "lidskin.pkl", "rb")).items()}
LOWF, HIGHF = [f for f in VL if f in range(42952, 42958)], [f for f in VL if f >= 42960]; T0 = 42957
def liftR(p, R): p = T32(p); r = ray(p[:, 0], p[:, 1]); b = (r * C0).sum(-1); q = b * b - (C0 * C0).sum() + R ** 2; return (C0 + r * (-b - torch.sqrt(q.clamp(min=1e-3)))[:, None])[q > 0], (q > 0).numpy()
def pose_skin(f0, f, R, slip, its=600):
    X, ok = liftR(SK[f0], R); q = T32(SK[f][ok]); p = torch.zeros(6); p[0] = float((SK[f0][:, 1] - SK[f][:, 1]).mean() / 11.5); p.requires_grad_(True); op = torch.optim.Adam([p], lr=.05); sd = T32([25, 25, 25, slip, slip, slip])
    for i in range(its): op.zero_grad(); d = (move(X, p) - q).norm(dim=1); l = (d ** 2 / (1 + d ** 2 / 64)).mean() / 4 + .1 * ((p / sd) ** 2).sum(); l.backward(); op.step()
    return p.detach(), float(d.median())
def miss(a, b): # signed across-line offset of points a from the straight-ish line b (line extended)
    c = b.mean(0); d = np.linalg.svd(b - c, full_matrices=False)[2][0]; d = d if d[0] > 0 else -d; n = np.array([-d[1], d[0]]); return float(np.median((a - c) @ n))
if __name__ == "__main__":
    out = {}
    for A_, B_, nm in ((LOWF, HIGHF, "low -> high"), (HIGHF, LOWF, "high -> low")):
        flat = []
        for f0 in A_:
            for f in B_: M = np.linalg.lstsq(np.c_[SK[f0], np.ones(len(SK[f0]))], SK[f], rcond=None)[0]; flat.append(miss(np.c_[VL[f0], np.ones(40)] @ M, VL[f]))
        out[nm + " flat affine of skin"] = float(np.median(flat)); print(nm, "FLAT (affine of the skin motion): miss median %.1f px, sd over frame pairs %.1f" % (np.median(flat), np.std(flat)), flush=True)
        for R in (12.6, 13.36, 14.1):
            for slip in (.1, .5, 3.):
                m = {q: [] for q in (12.0, 12.6, 13.36, 14.4, 15.4)}; res = []; ps = []
                for f0 in A_[-3:]:
                    for f in B_[::3]:
                        p, r = pose_skin(f0, f, R, slip); res.append(r); ps.append(p.numpy())
                        for q in m: X, ok = liftR(VL[f0], q); m[q].append(miss(move(X, p).numpy(), VL[f]))
                k = f"{nm} skinR{R} slip{slip}"; out[k] = {str(q): float(np.median(v)) for q, v in m.items()}; print(k, "skin fit %.1f px" % np.median(res), "roll %.1f/%.1f/%.1f deg slip %.1f mm" % (*np.median(ps, 0)[:3], np.linalg.norm(np.median(ps, 0)[3:])), "| line miss px by margin radius", {q: round(float(np.median(v)), 1) for q, v in m.items()}, flush=True)
    json.dump(out, open(O + "lidroll.json", "w"), indent=1)
