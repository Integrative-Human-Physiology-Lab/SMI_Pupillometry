"""THREE observable classes on real frames (BN L Scratch, step-A frames) - v8: shadow / reflection corridors predicted by the
model from the 3D-triangulated detected lashes (lash job seedLashes; full/no-lash ratio and corneal reflection map; outlines
drawn: orange = predicted shadow (anywhere), yellow = predicted reflection in the cornea). Falls back to v7 corridors without renders.
v7:\nv7: lash fragments merged into lashes (collinear, end gap <= 15 px, angle <= 25 deg) and counted as lashes; SHADOW only inside\na lash's predicted LED shadow corridor (each lash shifted 0.3-2.5 mm away from each LED, LED direction from its corneal glint,\ndilated 8 px, below the border) - the texture ratio did not separate the classes; REFLECTION only in the upper cornea band\n(limbus, y < cy - 0.25 R); lashes only across the fissure width; highlight mask dilated 15 px; dark below-border strands that\nno lash predicts are dropped (iris crypts / texture). The v5 roles of the views below still hold.
  LASH (red)        opaque strands rooted at the LASH LINE (chained), or moving rigidly with the lid and opaque
  SHADOW (blue)     on the eye below the BORDER; multiplicative darkening: the iris/sclera texture persists inside it
  REFLECTION (yel.) inside the limbus circle below the border; moves with the eye (corneal rotation), not with the lid;
                    sharp dark or bright streak
Roles of the views:
  log image + Sato ridges (sigma 1-8)     -> strand DETECTION (log = lighting-independent); skeleton pieces >= 0.5 mm,
                                             straightness >= 0.6; softness = best sigma
  motion-compensated events (lash_events)  -> 'moving' flag (event fraction on the strand)
  template tracking f-1 / f+1             -> motion SIGNATURE: v_strand by matching the strand's log patch (search +-160 px
                                             vertical); v_lid per column from the measured border in f-1/f+1; v_eye from the
                                             pupil centres; m_lid = |v_strand - v_lid|, m_eye = |v_strand - v_eye| [px/frame]
                                             (Farneback flow returned ~0 at lid speeds ~100 px / 2 frames)
  brightness / high-pass log texture       -> SHADOW test: tex = std(HP log) on the strand / std in a ring around it
                                             (~1: texture persists = multiplicative shadow; << 1: opaque lash)
  neighbouring frames f-1, f+1 (kymograph) -> temporal PERSISTENCE: the worse template correlation of the strand in f-1/f+1
Geometry: margin band (lash line .. border, +-tolB) -> no class; shadow/reflection only > 80 % below the border; reflection
only inside the limbus circle (R 391 px); region below the lower-lid line (cy + 0.8 R) excluded; masks: glints/saturated
highlights (> 230 / top-hat > 35, dilated 9), pupil band (r-8 .. r+14), pupillary frill (tangential strands near the pupil), the limbus edge (tangential strands within 30 px of the limbus circle).
Per strand the deciding rule is recorded; per class a feature table (median m_lid, m_eye, tex, softness, persistence,
moving %) and decided-by counts go on the sheet and into <out>.json.
usage: strands3.py frames_dir out.png [frames]"""
import sys, os, json, numpy as np, cv2
from skimage.filters import sato
from skimage.morphology import skeletonize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lid_two_lines as LT
d, out = sys.argv[1:3]; FR = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "305,313,322").split(",")]
J2 = json.load(open(d + "/blink_lids2.json")); RL = 391.0; PXMM = 66.8
COL = {"lash": (0, 0, 255), "shadow": (255, 120, 0), "refl": (0, 230, 255)}
def logimg(g): return np.log(g.astype(np.float32) + 12.0)
def pieces(skel):
    sk = skel.astype(np.uint8); nb = (cv2.filter2D(sk, -1, np.ones((3, 3), np.float32)) - 1) * sk; core = sk.copy(); core[nb >= 3] = 0
    n, lab = cv2.connectedComponents(core, connectivity=8); return [np.c_[np.where(lab == k)[1], np.where(lab == k)[0]] for k in range(1, n) if (lab == k).sum() >= 10]
def geom(p):
    c_ = p - p.mean(0); w, v = np.linalg.eigh(np.cov(c_.T)); ax = v[:, -1]; t = c_ @ ax; return len(p) * 1.12, t.max() - t.min(), p[t.argmin()], p[t.argmax()], ax
def ridges(g, region, mask):
    L = logimg(g); L = (L - L.min()) / (L.max() - L.min()); SIG = (1, 2, 3, 4, 6, 8); S = np.stack([sato(L, sigmas=[s], black_ridges=True) for s in SIG])   # up to 8 px: 1-4 saturated
    Sm = S.max(0); thr = np.percentile(Sm[region & ~mask], 92); return Sm > thr, np.array(SIG)[S.argmax(0)], L
def load(i):
    z = np.load(f"{d}/f{i:05d}.npz", allow_pickle=False); return z
rows = []; tiles = []; SEEDS = []; table = {c: [] for c in COL}; decided = {c: {} for c in COL}
for i in FR:
    z = load(i); g = z["gray"]; H, W = g.shape; zp, zn = load(i - 1)["gray"], load(i + 1)["gray"]
    h_, w_ = min(H, zp.shape[0], zn.shape[0]), min(W, zp.shape[1], zn.shape[1])
    # MOTION (Farneback returned ~0: the lid moves ~100 px over f-1..f+1 on low-texture skin): v_lid per column from the
    # measured border in f-1 / f+1, v_eye from the pupil centres, v_strand by template matching the strand's log patch
    def border_of(j):
        zj = load(j); rj = J2.get(str(j), {})
        if rj and rj.get("conf") != "CLOSED": return np.polyval(np.load(f"{d}/f{j:05d}_lidBorder.npy"), np.arange(W) + zj["crop"][0]) - zj["crop"][1]
        return np.polyval(zj["lid"], np.arange(W) + zj["crop"][0]) - zj["crop"][1]
    vlid_col = (border_of(i + 1) - border_of(i - 1)) / 2.0
    pp, pn = LT.pupil(zp), LT.pupil(zn); v_eye_pt = np.array([(pn[0] - pp[0]) / 2.0, (pn[1] - pp[1]) / 2.0])
    Lp, Lc, Lnx = logimg(zp), logimg(g), logimg(zn)
    def track(p):
        x0_, x1_ = max(p[:, 0].min() - 6, 0), min(p[:, 0].max() + 7, W); y0_, y1_ = max(p[:, 1].min() - 6, 0), min(p[:, 1].max() + 7, H)
        T = Lc[y0_:y1_, x0_:x1_]; res = []
        for Lo in (Lp, Lnx):
            sx0, sx1 = max(x0_ - 40, 0), min(x1_ + 40, Lo.shape[1]); sy0, sy1 = max(y0_ - 160, 0), min(y1_ + 160, Lo.shape[0])
            Sr = Lo[sy0:sy1, sx0:sx1]
            if Sr.shape[0] < T.shape[0] or Sr.shape[1] < T.shape[1]: res.append((np.nan, np.nan, 0)); continue
            m = cv2.matchTemplate(Sr.astype(np.float32), T.astype(np.float32), cv2.TM_CCOEFF_NORMED); _, mx, _, loc = cv2.minMaxLoc(m)
            res.append((sx0 + loc[0] - x0_, sy0 + loc[1] - y0_, mx))
        (dxp, dyp, cp), (dxn, dyn, cn) = res; return np.array([(dxn - dxp) / 2.0, (dyn - dyp) / 2.0]), float(min(cp, cn))
    e = np.load(f"{d}/f{i:05d}_ev.npz", allow_pickle=False); ev = np.unpackbits(e["events"])[:int(np.prod(e["shape"]))].reshape(e["shape"]) > 0
    if ev.shape != g.shape: ev = cv2.resize(ev.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    mov = cv2.dilate(ev.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    cx, cy, rp = LT.pupil(g); x0, y0 = z["crop"][:2]; xs = np.arange(W); r2 = J2.get(str(i), {})
    if not r2 or r2.get("conf") == "CLOSED": border = np.polyval(z["lid"], xs + x0) - y0; lash_l = border - 66
    else: border = np.polyval(np.load(f"{d}/f{i:05d}_lidBorder.npy"), xs + x0) - y0; lash_l = np.polyval(np.load(f"{d}/f{i:05d}_lidLash.npy"), xs + x0) - y0
    tolL = 60 if r2.get("lash", "measured") == "measured" else 100; tolB = 4 if r2.get("border", "measured") == "measured" else 12
    Y, X = np.mgrid[0:H, 0:W]; rr = np.hypot(X - cx, Y - cy)
    gl = (g > 230) | (cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 35)
    mask = (cv2.dilate(gl.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) | ((rr >= rp - 8) & (rr <= rp + 14)) | (rr < rp - 8)
    lowlid = Y > cy + 0.8 * RL; region = (Y > lash_l[None, :] - 4.5 * PXMM) & ~lowlid; incorn = rr < RL
    dark, best, Ln = ridges(g, region, mask); dark &= region & ~mask
    Sb = sato(Ln, sigmas=[1, 2], black_ridges=False); brt = (Sb > np.percentile(Sb[region & ~mask], 97)) & incorn & ~mask & (Y > border[None, :])
    dp = ridges(zp, region[:zp.shape[0], :zp.shape[1]] if zp.shape == g.shape else np.ones_like(zp, bool), np.zeros_like(zp, bool))[0]
    dn = ridges(zn, region[:zn.shape[0], :zn.shape[1]] if zn.shape == g.shape else np.ones_like(zn, bool), np.zeros_like(zn, bool))[0]
    HP = Ln - cv2.GaussianBlur(Ln, (0, 0), 3)
    lidband = (Y > border[None, :] - 40) & (Y < border[None, :] - 5) & (np.abs(X - cx) < RL); eyeann = (rr > rp + 25) & (rr < RL - 20) & (Y > border[None, :] + 10) & ~mask
    v_lid = np.array([0.0, float(np.median(vlid_col[int(max(cx - RL, 0)):int(min(cx + RL, W))]))]); v_eye = v_eye_pt
    # LED directions from the two corneal GLINTS (glint - pupil centre ~ the LED's direction seen from the eye); a lash's shadow
    # falls AWAY from each LED: unit vectors u_k = -(glint_k - pupil centre) normalised
    gm = ((g > 230) & (rr < RL)).astype(np.uint8); ng, lg, sg, cg = cv2.connectedComponentsWithStats(gm)
    gl_ = sorted([(sg[k, 4], cg[k]) for k in range(1, ng) if sg[k, 4] >= 15], key=lambda t: -t[0])[:2]
    U = [-(c_ - [cx, cy]) / (np.hypot(*(c_ - [cx, cy])) + 1e-6) for _, c_ in gl_]
    cands = []
    for src, sign in ((dark, -1), (brt, +1)):
        for p in pieces(skeletonize(src)):
            L, ext, a_, b_, ax = geom(p)
            if L < 33 or ext / L < 0.6 or p[:, 1].mean() > cy + 0.8 * RL: continue
            rad = np.hypot(*(p.mean(0) - [cx, cy]))
            if rad < rp + 45 and abs(ax @ ((p.mean(0) - [cx, cy]) / (rad + 1e-6))) < 0.5: continue
            rads = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
            if np.abs(rads - RL).mean() < 30 and abs(ax @ ((p.mean(0) - [cx, cy]) / (rad + 1e-6))) < 0.5: continue   # the limbus edge (dark ring), tangential
            # features
            vs, corr = track(p); vl = np.array([0.0, float(np.median(vlid_col[p[:, 0]]))])
            m_lid = float(np.hypot(*(vs - vl))); m_eye = float(np.hypot(*(vs - v_eye)))
            sm = np.zeros((H, W), np.uint8); sm[p[:, 1], p[:, 0]] = 1; inner = cv2.dilate(sm, np.ones((3, 3), np.uint8)) > 0
            ring = (cv2.dilate(sm, np.ones((15, 15), np.uint8)) > 0) & ~(cv2.dilate(sm, np.ones((7, 7), np.uint8)) > 0) & ~mask
            tex = float(HP[inner].std() / (HP[ring].std() + 1e-6)) if ring.sum() > 20 else np.nan
            soft = float(np.median(best[p[:, 1], p[:, 0]]))
            per = [corr]   # persistence = the worse of the f-1 / f+1 template correlations
            cands.append(dict(p=p, sign=sign, a=a_, b=b_, ax=ax, m_lid=m_lid, m_eye=m_eye, tex=tex, soft=soft, persist=float(np.mean(per)), moving=bool(mov[p[:, 1], p[:, 0]].mean() > 0.3)))
    # classification
    for c in cands:
        p = c["p"]; lo_, hi_ = np.minimum(lash_l[p[:, 0]], border[p[:, 0]]), np.maximum(lash_l[p[:, 0]], border[p[:, 0]])
        c["inband"] = ((p[:, 1] >= lo_ - tolB) & (p[:, 1] <= hi_ + tolB)).mean(); c["below"] = (p[:, 1] > border[p[:, 0]] + tolB).mean()
        c["incorn"] = incorn[p[:, 1], p[:, 0]].mean(); c["cls"] = None; c["why"] = ""
        if c["inband"] > 0.6: c["cls"], c["why"] = "margin", "in margin band"
    seeds = [c for c in cands if c["cls"] is None and c["sign"] < 0 and min(abs(c["a"][1] - lash_l[c["a"][0]]), abs(c["b"][1] - lash_l[c["b"][0]])) <= tolL]
    for c in seeds: c["cls"], c["why"] = "lash", "root at lash line"
    grow = True
    while grow:
        grow = False; L_ = [c for c in cands if c["cls"] == "lash"]
        for c in cands:
            if c["cls"] is not None or c["sign"] > 0: continue
            if any(min(np.hypot(*(c["a"] - e)), np.hypot(*(c["b"] - e))) <= 30 and abs(c["ax"] @ l["ax"]) > 0.87 for l in L_ for e in (l["a"], l["b"])):
                c["cls"], c["why"] = "lash", "chained to a lash"; grow = True
    # (4) lashes only across the fissure width
    for c in cands:
        if c["cls"] == "lash" and abs(c["p"][:, 0].mean() - cx) > 1.35 * RL: c["cls"], c["why"] = "drop", "outside fissure"
    # (1) MERGE collinear lash fragments into lashes (end gap <= 15 px, angle <= 25 deg) - union-find
    Ls = [k for k, c in enumerate(cands) if c["cls"] == "lash"]; parent = {k: k for k in Ls}
    def fnd(k):
        while parent[k] != k: parent[k] = parent[parent[k]]; k = parent[k]
        return k
    for ii, a_ in enumerate(Ls):
        for b_ in Ls[ii + 1:]:
            A_, B_ = cands[a_], cands[b_]
            if abs(A_["ax"] @ B_["ax"]) < np.cos(np.radians(25)): continue
            if min(np.hypot(*(e1 - e2)) for e1 in (A_["a"], A_["b"]) for e2 in (B_["a"], B_["b"])) <= 15: parent[fnd(a_)] = fnd(b_)
    lash_id = {k: fnd(k) for k in Ls}
    # SEED export (3D triangulation in the lash job): each merged lash as a picture-px polyline ordered from its ROOT (the end
    # nearest the lash line), every 4 px along the principal axis
    seeds = []
    for gid in sorted(set(lash_id.values())):
        P_ = np.vstack([cands[k]["p"] for k in Ls if lash_id[k] == gid and cands[k]["cls"] == "lash"]) if any(lash_id[k] == gid and cands[k]["cls"] == "lash" for k in Ls) else None
        if P_ is None or len(P_) < 12: continue
        c_ = P_ - P_.mean(0); ax = np.linalg.eigh(np.cov(c_.T))[1][:, -1]; t = c_ @ ax; e0, e1 = P_[t.argmin()], P_[t.argmax()]
        if abs(e1[1] - lash_l[int(e1[0])]) < abs(e0[1] - lash_l[int(e0[0])]): t = -t
        o = np.argsort(t); P_, t = P_[o], t[o]; bins = np.arange(t[0], t[-1] + 4, 4.0); xs_, ys_ = [], []
        for b0 in bins:
            m_ = (t >= b0) & (t < b0 + 4)
            if m_.any(): xs_.append(float(P_[m_, 0].mean() + x0)); ys_.append(float(P_[m_, 1].mean() + y0))
        if len(xs_) >= 3: seeds.append(dict(frame=i, x=xs_, y=ys_))
    SEEDS.extend(seeds)
    # (2) SHADOW corridors: every lash pixel shifted 0.3-2.5 mm along each LED's away-direction, dilated 8 px, below the border
    corr = np.zeros((H, W), np.uint8)
    for k in Ls:
        if cands[k]["cls"] != "lash": continue
        p = cands[k]["p"]
        for u in U:
            for dmm in np.linspace(0.3, 2.5, 12):
                q = np.round(p + u * dmm * PXMM).astype(int); ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < W) & (q[:, 1] < H); corr[q[ok, 1], q[ok, 0]] = 1
    corr = (cv2.dilate(corr, np.ones((17, 17), np.uint8)) > 0) & (Y > border[None, :] + tolB)
    upcorn = incorn & (Y < cy - 0.25 * RL)   # (3) upper cornea band: where lashes / lid can mirror in the cornea
    # v8: MODEL-PREDICTED corridors (3D-triangulated seeded lashes rendered in the fitted rig): shadow = full/no-lash log-ratio
    # < -0.08 off the lashes, components >= 30 render px; reflection = the corneal reflection map's lash hits; render (726x540, screen) -> picture (mirror x)
    SD = os.path.join(d, "..", "seeded", "seed00"); fpth = os.path.join(SD, f"f{i:05d}_full.png"); pred = os.path.exists(fpth)
    if pred:
        fr_ = cv2.imread(fpth, 0).astype(float); nl_ = cv2.imread(os.path.join(SD, f"f{i:05d}_nolash.png"), 0).astype(float); mk_ = cv2.imread(os.path.join(SD, f"f{i:05d}_mask.png"), 0)
        rf_ = cv2.imread(os.path.join(SD, f"f{i:05d}_refl.png")); to_pic = lambda a_: cv2.resize(cv2.flip(a_.astype(np.uint8), 1), (1451, 1080), interpolation=cv2.INTER_NEAREST)[:H, :W] > 0
        sm_ = ((np.log((fr_ + 2) / (nl_ + 2)) < -0.08) & (mk_ < 20)).astype(np.uint8)   # -0.03 picked up render noise (small squares)
        nn_, ll_, st_, _ = cv2.connectedComponentsWithStats(sm_); keep_ = np.zeros(nn_, bool); keep_[1:] = st_[1:, 4] >= 30; sm_ = keep_[ll_]
        Spred = to_pic(sm_); Rpred = to_pic(rf_[..., 2] > 0)
        corr = (cv2.dilate(Spred.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & (Y > border[None, :] + tolB)
        upcorn = (cv2.dilate(Rpred.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & incorn
    for c in cands:
        if c["cls"] is not None: continue
        p = c["p"]
        if c["below"] <= 0.8 or p[:, 1].mean() > cy + 0.7 * RL: c["cls"], c["why"] = "drop", "lid side unlinked / lower lid"; continue
        incor = corr[p[:, 1], p[:, 0]].mean(); inup = upcorn[p[:, 1], p[:, 0]].mean()
        if inup > 0.6 and (c["sign"] > 0 or c["soft"] < 3): c["cls"], c["why"] = "refl", ("in the model's predicted reflection" if pred else "upper cornea band, sharp/bright")
        elif c["sign"] > 0: c["cls"], c["why"] = "drop", "bright outside upper cornea"
        elif incor >= 0.6: c["cls"], c["why"] = "shadow", ("in the model-predicted shadow (3D lashes)" if pred else "in a lash's LED shadow corridor")
        else: c["cls"], c["why"] = "drop", "dark below border, no lash predicts it"
    im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); a1 = np.zeros_like(im); a2 = np.zeros_like(im); k1 = np.zeros((H, W), bool); k2 = k1.copy(); cnt = {k: 0 for k in COL}; cmv = {k: 0 for k in COL}
    for c in cands:
        if c["cls"] not in COL: continue
        p = c["p"]; a1[p[:, 1], p[:, 0]] = COL[c["cls"]]; k1[p[:, 1], p[:, 0]] = True; cnt[c["cls"]] += (c["cls"] != "lash")
        if c["moving"]: a2[p[:, 1], p[:, 0]] = COL[c["cls"]]; k2[p[:, 1], p[:, 0]] = True; cmv[c["cls"]] += (c["cls"] != "lash")
        table[c["cls"]].append([c["m_lid"], c["m_eye"], c["tex"], c["soft"], c["persist"], c["moving"]]); decided[c["cls"]][c["why"]] = decided[c["cls"]].get(c["why"], 0) + 1
    nd = sum(c["cls"] in ("drop", "margin") for c in cands)
    cnt["lash"] = len({lash_id[k] for k, c in enumerate(cands) if c["cls"] == "lash" and k in lash_id}); nfrag = sum(c["cls"] == "lash" for c in cands)
    cmv["lash"] = len({lash_id[k] for k, c in enumerate(cands) if c["cls"] == "lash" and k in lash_id and c["moving"]})
    def show(a, k, title):
        b = im.copy(); kk = cv2.dilate(k.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; b[kk] = cv2.dilate(a, np.ones((3, 3), np.uint8))[kk]
        cv2.polylines(b, [np.c_[xs, border].astype(np.int32)], False, (255, 255, 0), 2, cv2.LINE_AA); cv2.polylines(b, [np.c_[xs, lash_l].astype(np.int32)], False, (0, 160, 0), 2, cv2.LINE_AA)
        cv2.circle(b, (int(cx), int(cy)), int(RL), (200, 200, 200), 1, cv2.LINE_AA)
        cc_, _ = cv2.findContours(corr.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(b, cc_, -1, (180, 90, 0), 1)
        if not pred:
            for u in U: cv2.arrowedLine(b, (int(cx), int(cy)), (int(cx + 150 * u[0]), int(cy + 150 * u[1])), (255, 160, 60), 3, tipLength=0.2)
        else:
            rc_, _ = cv2.findContours((cv2.dilate(Rpred.astype(np.uint8), np.ones((17, 17), np.uint8)) & incorn.astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(b, rc_, -1, (0, 200, 255), 1)
            sc_, _ = cv2.findContours(cv2.dilate(Spred.astype(np.uint8), np.ones((17, 17), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(b, sc_, -1, (255, 140, 0), 2)
        t = cv2.resize(b, (780, int(780 * H / W))); band = np.zeros((26, 780, 3), np.uint8); cv2.putText(band, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); return np.vstack([band, t])
    tiles.append(np.hstack([show(a1, k1, f"f{i} {z['phase']}  ALL: lashes {cnt['lash']} ({nfrag} frags) shadow {cnt['shadow']} refl {cnt['refl']} (dropped {nd})  v_lid dy {v_lid[1]:+.1f}  v_eye ({v_eye[0]:+.1f},{v_eye[1]:+.1f}) px/f"),
                            show(a2, k2, f"f{i}  MOVING (events): lashes {cmv['lash']} shadow {cmv['shadow']} refl {cmv['refl']}")]))
    if i == 322:
        zx0 = int(cx + 0.7 * RL); zy0 = int(np.median(border[zx0:int(cx + 1.25 * RL)]) - 30); zx1, zy1 = min(zx0 + 240, W), min(zy0 + 170, H)   # the strands below the border, image-right
        raw = cv2.resize(cv2.cvtColor(g[zy0:zy1, zx0:zx1], cv2.COLOR_GRAY2BGR), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        lab = raw.copy(); kk = cv2.resize(k1[zy0:zy1, zx0:zx1].astype(np.uint8), (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        col = cv2.resize(a1[zy0:zy1, zx0:zx1], (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_NEAREST); lab[kk] = col[kk]
        zoom = np.hstack([raw, np.zeros((raw.shape[0], 10, 3), np.uint8), lab]); zb = np.zeros((26, zoom.shape[1], 3), np.uint8)
        cv2.putText(zb, f"f322 zoom x3 (image-right, below the border; x {zx0}-{zx1}, y {zy0}-{zy1}): raw | labels", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); ZOOM = np.vstack([zb, zoom])
    rows.append(dict(frame=i, v_lid=[float(v) for v in v_lid], v_eye=[float(v) for v in v_eye], strands=[dict(cls=c["cls"], why=c["why"], m_lid=c["m_lid"], m_eye=c["m_eye"], tex=c["tex"], soft=c["soft"], persist=c["persist"], moving=c["moving"], n=len(c["p"])) for c in cands]))
    print(i, cnt, cmv, "dropped", nd, flush=True)
Hm = max(t.shape[0] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, Hm - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]; Wt = tiles[0].shape[1]
leg = np.zeros((34, Wt, 3), np.uint8); x = 8
for col, txt in ((COL["lash"], "LASH"), (COL["shadow"], "SHADOW"), (COL["refl"], "REFLECTION"), ((255, 255, 0), "lid BORDER"), ((0, 160, 0), "LASH LINE"), ((200, 200, 200), "limbus circle")):
    cv2.rectangle(leg, (x, 9), (x + 16, 25), col, -1); cv2.putText(leg, txt, (x + 22, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); x += 40 + 10 * len(txt)
tab = np.zeros((26 * 9, Wt, 3), np.uint8); yy = 20
cv2.putText(tab, "per-class FEATURES (median over strands, 3 frames): m_lid / m_eye = |v_strand - v_lid / v_eye| px/frame (template tracking f-1..f+1), tex = HP-log texture strand/ring (1 = persists), soft = best Sato sigma px, persist = template corr in f-1/f+1, moving = event-gated %", (8, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
for cl in COL:
    T = np.array(table[cl], float); yy += 28
    txt = f"{cl.upper():7s} n {len(T):3d}" + ("" if not len(T) else f"   m_lid {np.nanmedian(T[:,0]):.2f}   m_eye {np.nanmedian(T[:,1]):.2f}   tex {np.nanmedian(T[:,2]):.2f}   soft {np.nanmedian(T[:,3]):.1f}   persist {np.nanmedian(T[:,4]):.2f}   moving {100*np.mean(T[:,5]):.0f}%")
    cv2.putText(tab, txt, (8, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COL[cl], 1, cv2.LINE_AA); yy += 24
    cv2.putText(tab, "   decided by: " + ", ".join(f"{k} {v}" for k, v in sorted(decided[cl].items(), key=lambda kv: -kv[1])), (8, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
Z = ZOOM if "ZOOM" in globals() else np.zeros((10, Wt, 3), np.uint8); Z = cv2.copyMakeBorder(Z, 0, 0, 0, max(Wt - Z.shape[1], 0), cv2.BORDER_CONSTANT)[:, :Wt]
json.dump(SEEDS, open(os.path.join(os.path.dirname(out), "BN_seed_lashes.json"), "w"))
cv2.imwrite(out, np.vstack([leg] + tiles + [Z, tab])); json.dump(rows, open(out.replace(".png", ".json"), "w"), indent=0)
for cl in COL: print(cl, decided[cl])
