"""LASH_OCCLUSION step 1: project the detector's BN_070622 LEFT strands (BN_f531_lashes.json: lashes, lashes_defocused,
lash_shadows) into every analysis-of-record frame by LID-BORDER REGISTRATION: the f531 border (fullrec/f531_border.npy,
checked by eye) is registered to the frame's s90border border over the pupil columns (cx +- 1.3 Rr) by a rotation about
the border point above the pupil + a vertical slide (dy(x) = a + s (x - x0)); the strands move rigidly with it (lid-borne;
for cast shadows this is an approximation). Horizontal shift 0 (lid moves vertically; goggle fixed to the head).
Per frame and angle: crossed if the pupil EDGE point (record gradient radius, else the fitted boundary) lies within half
the strand's local FWHM (+ 1 px) of a strand point. Outputs LASH_OCCLUSION/model/BN_070622_LEFT.npy (cond -> per-class
crossing masks (frames x 360), lid-region mask, registration params)."""
import sys, os, json, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lo_common as L
J = json.load(open(L.ROOT + "/LASH_MATCH/detector/BN_f531_lashes.json"))
b531 = np.load(L.ROOT + "/LASH_MATCH/fullrec/f531_border.npy").astype(float); X531 = np.arange(len(b531)) + 235.0
JR = json.load(open(L.ROOT + "/LASH_MATCH/detector/BN_f531_rejected.json"))
def strands(key):
    P, W = [], []
    src = JR['rejected'] if key == "rejected_any" else (JR['rejected'] if key.startswith("rejected_") else J[key])
    if key.startswith("rejected_") and key != "rejected_any": src = [s for s in src if str(s.get('reason', '')).startswith(key[9:])]
    for s in src:
        p = np.array(json.loads(s['points_full_px']) if isinstance(s['points_full_px'], str) else s['points_full_px'], float)
        w = np.array(json.loads(s['width_px']) if isinstance(s['width_px'], str) else s['width_px'], float)
        P.append(p); W.append(w[:len(p)] if len(w) >= len(p) else np.r_[w, np.full(len(p) - len(w), np.nanmedian(w))])
    return np.vstack(P), np.hstack(W)
CL = {k: strands(k) for k in ("lashes", "lashes_defocused", "lash_shadows", "lash_unrooted", "rejected_mask", "rejected_any")}
MAIN3 = ("lashes", "lashes_defocused", "lash_shadows")   # the classes asked for; the rest = sensitivity (strands the rules removed)
TH = L.TH; D = L.load_record("BN_070622", "LEFT"); out = {}
for c, d in D.items():
    n = len(d['x']); r = dict(x=d['x'], reg=np.full((n, 4), np.nan), lid=np.zeros((n, 360), bool), valid=np.zeros(n, bool),
                              dist={k: np.full((n, 360), np.nan, np.float32) for k in CL}, cross={k: np.zeros((n, 360), bool) for k in CL})
    for i in range(n):
        cx, cy = d['C'][i, :2]; bd = d['border'][i] if d['border'] is not None else None
        if not np.isfinite(cx) or bd is None or not np.all(np.isfinite(bd)): continue
        rf = L.fit_boundary(d['RG'][i], d['RI'][i])
        if rf is None: continue
        Rr = np.nanmedian(rf); xs = np.arange(int(cx - 1.3 * Rr), int(cx + 1.3 * Rr)); xs = xs[(xs >= X531[0]) & (xs <= X531[-1])]
        dy = np.polyval(bd, xs) - np.interp(xs, X531, b531); x0 = cx; s, a = np.polyfit(xs - x0, dy, 1)
        y0 = np.interp(x0, X531, b531); ang = np.arctan(s); ca, sa = np.cos(ang), np.sin(ang)
        r['reg'][i] = [a, np.degrees(ang), np.std(dy - (a + s * (xs - x0))), Rr]
        rk = np.where(np.isfinite(d['RG'][i]), d['RG'][i], rf); E = np.c_[cx + rk * np.cos(TH), cy + rk * np.sin(TH)]
        r['lid'][i] = L.lid_region(cx, cy, rf, bd, band=6.0); r['valid'][i] = True   # lid region = border + 6 px (as masked by the lid analysis)
        for k, (P, W) in CL.items():
            Q = np.c_[x0 + ca * (P[:, 0] - x0) - sa * (P[:, 1] - y0), y0 + a + sa * (P[:, 0] - x0) + ca * (P[:, 1] - y0)]
            dd, j = cKDTree(Q).query(E); r['dist'][k][i] = dd; r['cross'][k][i] = dd <= W[j] / 2 + 1.0
    out[c] = r
    v = r['valid']
    msg = [c, "frames %d registered %d | slide a median %.0f px [%.0f..%.0f], rot %.1f deg, resid %.1f px" % (n, v.sum(), *np.nanpercentile(r['reg'][v, 0], [50, 5, 95]), np.nanmedian(r['reg'][v, 1]), np.nanmedian(r['reg'][v, 2]))]
    for k in CL:
        f_all = r['cross'][k][v].mean(1); f_nl = (r['cross'][k][v] & ~r['lid'][v]).mean(1)
        msg.append("%s: frames crossed %.1f%% (outside lid %.1f%%), mean frac angles %.2f%% (outside lid %.2f%%)" % (k, 100 * (f_all > 0).mean(), 100 * (f_nl > 0).mean(), 100 * f_all.mean(), 100 * f_nl.mean()))
    print(" | ".join(msg), flush=True)
os.makedirs(L.OUT + "/model", exist_ok=True); np.save(L.OUT + "/model/BN_070622_LEFT.npy", out, allow_pickle=True)
