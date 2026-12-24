"""BLINKS pass 2: per-frame eye-openness (EO) signal + pupil-darkness + image-validity signals from the q8 cache (b1_cache.py).

Physical model (lid occlusion; "motion is data"): during a blink the upper lid slides down over a static eye. Every image row
the lid covers shows closed-lid SKIN, which is bright in NIR; rows below the lid margin show the eye (iris, pupil, lashes),
which are darker than skin. So, in vertical column strips through the fissure centre:
  P(y)   = strip-mean grey profile of the frame (q8 rows, 8 full px each)
  S(y)   = the recording's CLOSED-LID SKIN template (per-row median over typical closed frames: valid image, no pupil blob
           or pupil core, strip brightness >= the median of such frames), re-estimated per 10-min block where possible
  y_meet = where the lids meet: the resting row of the closed lid margin = mode of y_u over STEADY closed frames
           (pupil-free runs >= 0.15 s) with the margin in view; the frame bottom if most have it out of view; per 10-min
           block (recording-level fallback)
  d(y)   = P(y) - S(y);  C = median over rows above y_meet of (S - O), O = median open-eye profile;  m = C / 2
  y_u    = the first row from the top that starts a run of 3 rows (24 full px) with d < -m (clearly darker than lid skin),
           after normalising P to S's brightness over the rows above the open border (a relaxed closed lid is uniformly
           dimmer than the template); the frame bottom if there is none (lid down to the meeting line). Rows BELOW the margin do not enter:
           the open eye's lower sclera / lower lid can be brighter than the closed template there (gaze-dependent; a two-sided
           change point failed on BN f31130). A single dark lash cannot start a 3-row run.
  y_open = the open-lid border at the strip column from the validated two-line detector (LID_COVARIATE/s90border, median
           of open measured samples); above it the lid is not on the eye, so y_u is clipped to it.
  EO_px  = 8 * (y_meet - max(y_u, y_open)), median over 5 strips (pupil column +- 128 full px, held through closures), in FULL-FRAME px:
           0 = lids meet, A_open = 8 * (y_meet - y_open) = the open aperture (upper-lid travel to closure).
Pupil constriction turns pupil into iris, which is still far darker than skin, so it does not move y_u; that is the failure of
the old 'visible pupil area / running max' openness (LASH_MATCH/fullrec/blinks.py).
No-image frames (goggle off / camera dark: frame mean far below the recording median) are flagged INVALID (EO = NaN): they are
data loss, not closures.
Also per frame: pupil = largest compact dark (< T_p) component inside the picture area (area, centroid, top/bottom row; q8 px),
lid-skin brightness LB = mean strip grey between the open-lid row and y_meet, normalised 0 (open median) .. 1 (skin template).
usage: python b2_signals.py <cache key>  -> BLINKS/signals/<key>.npz"""
import sys, os, json, numpy as np, cv2
from scipy.ndimage import median_filter
CACHE = "D:/Komisaruk_Lab/Iris Study/BLINKS/cache"; OUT = "D:/Komisaruk_Lab/Iris Study/BLINKS/signals"
H, W = 135, 240; SW = 6; NSTRIP = 5; T_P = 45; MIN_PUPIL = 31   # 31 q8 px = 2000 full px (the two_lines/s92 pupil minimum)
BLOCK_S = 600.0


def load(key):
    m = json.load(open(os.path.join(CACHE, key, "meta.json"))); n = m["n"]
    Q = np.load(os.path.join(CACHE, key, "q8.npy"), mmap_mode="r")[:n]; t = np.load(os.path.join(CACHE, key, "t.npy"))[:n]
    return m, Q, t


def picture_cols(Q, n):
    idx = np.linspace(0, n - 1, 400).astype(int); cm = np.median(np.stack([Q[i].mean(0) for i in idx]), 0)
    c = np.where(cm > 15)[0]; return int(c[0]) + 2, int(c[-1]) - 2


def pupil_level(Q, n, c0, c1):
    """the recording's pupil darkness: median grey of the largest dark blob over 1500 sampled frames where it is large"""
    v = []
    for i in np.linspace(0, n - 1, 1500).astype(int):
        b = cv2.GaussianBlur(np.asarray(Q[i]), (3, 3), 0); m = (b < T_P).astype(np.uint8); m[:, :c0 + 1] = 0; m[:, c1:] = 0
        k, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if k < 2: continue
        j = 1 + int(np.argmax(st[1:, 4]))
        if st[j, 4] >= 300 and st[j, 2] <= 0.6 * (c1 - c0): v.append(np.median(b[lab == j]))
    return float(np.median(v)) if len(v) > 20 else 20.0


def pupil_feats(g, c0, c1, t_core):
    """largest PUPIL-LIKE dark component inside the picture columns -> area, cx, cy, top, bottom, core area, width (q8 px); area 0 if none.
    Hysteresis: component of (blurred < T_P) with >= 30 % of its pixels below the core level t_core (the pupil interior is
    far darker than lash shadow: BN pupil median 11-15 grey, lash band 35-41), compact (fills >= 45 % of its box; a disc
    fills 79 %, a lid-cut disc ~60-75 %), aspect w/h 0.4-4, and not spanning most of the picture (dark frame, lid crease).
    Rejects the lower-lash fringe and the lash band of closed / nearly closed frames (BN f62880, f48244, f31194)."""
    b = cv2.GaussianBlur(g, (3, 3), 0); m = (b < T_P).astype(np.uint8); m[:, :c0 + 1] = 0; m[:, c1:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return (0.0, np.nan, np.nan, np.nan, np.nan, 0.0, np.nan)
    core = np.bincount(lab[b < t_core].ravel(), minlength=n)[1:].astype(float)
    # pupil CORE: largest very dark (< t_core) component, no shape test (a lid-cut pupil merged with the lash band, BN f17840)
    mc = ((b < t_core) & (m > 0)).astype(np.uint8); nc, _, stc, _ = cv2.connectedComponentsWithStats(mc)
    # ... but not the lash band of a closed lid (wide and thin, w/h ~10 in DB_070922 closed frames): w/h <= 4
    okc = ((stc[1:, 2] <= 0.6 * (c1 - c0)) & (stc[1:, 3] <= 0.8 * H) & (stc[1:, 2] <= 4 * np.maximum(stc[1:, 3], 1))) if nc > 1 else np.zeros(0, bool)
    core_a = float(stc[1:, 4][okc].max()) if okc.any() else 0.0
    w, h, a = st[1:, 2].astype(float), st[1:, 3].astype(float), st[1:, 4].astype(float)
    ok = ((a >= 4) & (core >= np.maximum(3, 0.3 * a)) & (a / np.maximum(w * h, 1) >= 0.45) & (w / np.maximum(h, 1) <= 4)
          & (w / np.maximum(h, 1) >= 0.4) & (w <= 0.6 * (c1 - c0)) & (h <= 0.8 * H))
    if not ok.any(): return (0.0, np.nan, np.nan, np.nan, np.nan, core_a, np.nan)
    k = 1 + int(np.argmax(np.where(ok, a, -1))); a = st[k, 4]
    return (float(a), cen[k][0], cen[k][1], float(st[k, 1]), float(st[k, 1] + st[k, 3]), core_a, float(st[k, 2]))


def first_dark_run(P, S, m, ymax, L=3, gain_rows=None):
    """y_u = first row (from the top) that starts a run of L rows darker than the skin template by more than m, searched
    above ymax; ymax if none (the lid covers everything down to there). P (F, Y), S (Y,).
    gain_rows: rows used to normalise each profile to the template's brightness first (gain = median P/S there, clipped
    0.6-1.25): a relaxed closed lid is uniformly dimmer than the template (ML_070222: without this the lid row stopped
    half-way down the closed lid, and closed eyes read as 'partial')."""
    if gain_rows is not None:
        g = np.clip(np.median(P[:, gain_rows] / np.maximum(S[None, gain_rows], 1), 1), 0.6, 1.25); P = P / g[:, None]
    dk = (P[:, :ymax] - S[None, :ymax]) < -m
    c = np.concatenate([np.zeros((len(P), 1), int), np.cumsum(dk, 1)], 1)
    run = (c[:, L:] - c[:, :-L]) == L                                  # run[f, y] = rows y..y+L-1 all dark
    has = run.any(1); y = np.where(has, run.argmax(1), ymax)
    return y.astype(np.float32)


def main(key):
    meta, Q, t = load(key); n = meta["n"]; fps = meta["fps"]
    c0, c1 = picture_cols(Q, n); Lp = pupil_level(Q, n, c0, c1); t_core = Lp + 0.4 * (T_P - Lp)
    # ---- pass A: per-frame image stats + pupil (streamed) ----
    mean = np.zeros(n, np.float32); sd = np.zeros(n, np.float32); PU = np.zeros((n, 7), np.float32)
    for i0 in range(0, n, 4000):
        blk = np.asarray(Q[i0:i0 + 4000]); pic = blk[:, :, c0:c1].reshape(len(blk), -1).astype(np.float32)
        mean[i0:i0 + len(blk)] = pic.mean(1); sd[i0:i0 + len(blk)] = pic.std(1)
        for j, g in enumerate(blk): PU[i0 + j] = pupil_feats(g, c0, c1, t_core)
    med_mean, med_sd = np.median(mean), np.median(sd)
    valid = (mean > 0.6 * med_mean) & (sd > 0.4 * med_sd)
    # ---- eye centre column per 5-min block (head-fixed camera, but goggles slip): median pupil cx of large-pupil frames ----
    big = valid & (PU[:, 0] >= MIN_PUPIL)
    xc_all = np.nanmedian(PU[big, 1]) if big.any() else 0.5 * (c0 + c1)
    blk_id = np.floor((t - t[0]) / 300.0).astype(int); xc = np.full(n, xc_all, np.float32)
    for b in np.unique(blk_id):
        s = (blk_id == b) & big
        if s.sum() > 200: xc[blk_id == b] = np.nanmedian(PU[s, 1])
    # strips FOLLOW the pupil column per frame (a gaze turn otherwise puts bright sclera, as bright as skin, under a fixed strip:
    # BN f1933 / f50876 looked aside and read as closed). During a closure the last visible pupil x is held (<= 2 s; the eye
    # barely moves under the lid), else the 5-min block median.
    px = np.where(PU[:, 0] >= MIN_PUPIL, PU[:, 1], np.nan); last = np.nan; age = 1e9; hold = int(2 * fps)
    for i in range(n):
        if np.isfinite(px[i]): last = px[i]; age = 0
        else:
            age += 1
            if age <= hold and np.isfinite(last): px[i] = last
    xc = np.where(np.isfinite(px), px, xc).astype(np.float32)
    offs = np.linspace(-16, 16, NSTRIP)                                # +- 128 full px: within the iris (limbus R ~390 px)
    # ---- strip profiles (F, NSTRIP, H) ----
    PR = np.zeros((n, NSTRIP, H), np.float32)
    for i0 in range(0, n, 4000):
        blk = np.asarray(Q[i0:i0 + 4000]).astype(np.float32)
        for j in range(len(blk)):
            for k, o in enumerate(offs):
                x = int(round(xc[i0 + j] + o)); x = min(max(x, c0 + SW // 2), c1 - SW // 2)
                PR[i0 + j, k] = blk[j, :, x - SW // 2:x + SW // 2].mean(1)
    sb = PR.mean((1, 2))                                               # strip brightness
    # ---- templates per 10-min block: closed = valid, no pupil, strip brightness >= 97th pct of valid frames ----
    # closed template frames = TYPICAL closures: valid, no pupil and no pupil core, strip brightness >= the median of such
    # frames (the brightest 3 % used before were squeezed closures; relaxed closed lids are dimmer, ML_070222)
    nopup = (PU[:, 0] < MIN_PUPIL) & (PU[:, 5] < MIN_PUPIL)
    thr_c = np.median(sb[valid & nopup]) if (valid & nopup).sum() > 50 else np.percentile(sb[valid], 97)
    closed0 = valid & nopup & (sb >= thr_c)
    openm = valid & (PU[:, 0] >= MIN_PUPIL)
    tb = np.floor((t - t[0]) / BLOCK_S).astype(int)
    S_glob = np.median(PR[closed0], 0); O_glob = np.median(PR[openm][::7], 0)
    yopen, src = open_border(meta, xc, offs)
    if yopen is None: yopen, src = np.full(NSTRIP, 4.0, np.float32), "fallback: none (row 4)"
    closed0g = closed0
    YU = np.zeros((n, NSTRIP), np.float32); TEMPL = {}; YM = np.zeros((n, NSTRIP), np.float32)
    for b in np.unique(tb):
        sel = tb == b; cs = sel & closed0; os_ = sel & openm
        S = np.median(PR[cs], 0) if cs.sum() >= 15 else S_glob
        O = np.median(PR[os_][::3], 0) if os_.sum() >= 300 else O_glob
        ym = np.zeros(NSTRIP, np.float32)
        for k in range(NSTRIP):
            # y_meet = where the lids meet in the closed template: the steepest skin -> lash-fringe descent in the lower 45 %
            # y_meet = where the lids meet = the median lid row of the block's closed-template frames (self-consistent)
            Cc = np.median((S[k] - O[k])[:int(0.8 * H)]); m = max(0.5 * Cc, 6.0)
            gr = np.arange(0, max(4, int(np.ceil(yopen[k])) + 2))
            YU[sel, k] = first_dark_run(PR[sel, k], S[k], m, H, gain_rows=gr)
        YM[sel] = ym; TEMPL[int(b)] = dict(S=S, O=O, n_closed=int(cs.sum()), n_open=int(os_.sum()), y_meet=ym.copy())
    # ---- open-lid border per strip: the validated two-line border (LID_COVARIATE/s90border, open measured samples) ----
    # y_meet = where the lids meet = the RESTING row of the closed lid margin: the mode of y_u over pupil-free frames whose
    # margin is in view (y_u < H - 2, below the open border). Closures (>= 2-3 frames each, plus long closures) outnumber the
    # transient frames of partial blinks. The closed-template median was wrong where squeezed closures push the margin out of
    # view (DB_070922: template frames y_u = frame bottom, relaxed closed margin at rows 80-100 = on the lower lid).
    pf = valid & (PU[:, 0] < MIN_PUPIL) & (PU[:, 5] < MIN_PUPIL)
    def mode_row(v):
        v = v[(v < H - 2)]
        if len(v) < 30: return np.nan
        h = np.bincount(v.astype(int), minlength=H).astype(float); h = np.convolve(h, np.ones(5) / 5, "same"); return float(np.argmax(h))
    # only STEADY closed frames (pupil-free runs >= 0.15 s), not the transient frames of a lid passing; if most of them have the
    # margin out of view (lid down to the frame bottom, BN_070622), y_meet = the frame bottom
    st = np.zeros(n, bool)
    d_ = np.diff(np.r_[0, pf.astype(int), 0])
    for a_, b_ in zip(np.where(d_ == 1)[0], np.where(d_ == -1)[0]):
        if b_ - a_ >= max(3, int(round(0.15 * fps))): st[a_ + 1:b_ - 1] = True
    def meet(m_):
        out = []
        for k in range(NSTRIP):
            v = YU[m_, k]
            if len(v) < 30: out.append(np.nan); continue
            out.append(float(H) if np.mean(v >= H - 2) > 0.5 else mode_row(v[v > yopen[k] + 5]))
        return np.array(out)
    ymg = meet(st); ymg = np.where(np.isfinite(ymg), ymg, H)
    for b in np.unique(tb):
        sel = tb == b; ym = meet(sel & st) if (sel & st).sum() >= 100 else ymg
        ym = np.where(np.isfinite(ym), ym, ymg); YM[sel] = ym; TEMPL[int(b)]["y_meet"] = ym
    yop = np.minimum(yopen[None, :], YM - 2)
    eo = 8.0 * (YM - np.maximum(YU, yop))                              # full-frame px, per strip; 0 = lids meet
    EO = np.clip(np.median(eo, 1), 0, None).astype(np.float32)
    A_open = float(np.median(8.0 * (YM - yop)))                        # the open aperture (upper lid travel to closure), px
    # ---- eye in view: a frame shows the eye if it has a pupil blob OR matches the closed-lid image (NCC >= CLOSED_NCC).
    # Full-image NCC with an OPEN reference is NOT used: it falls with gaze (BN f1900, f31300, f50700 looked aside, NCC < 0).
    # 'noeye' = runs failing both for >= 0.5 s (goggle off / hands / fabric, BN f13034-13140, end of recording); a blink's
    # mid-closure frames last < 0.5 s and match the closed image, so they are never flagged.
    tb10 = np.floor((t - t[0]) / BLOCK_S).astype(int); refc = {}
    allc = np.where(closed0)[0]
    gc = np.median(np.stack([np.asarray(Q[i])[:, c0:c1] for i in allc[::max(1, len(allc) // 300)]]), 0).astype(np.float32)
    for bb in np.unique(tb10):
        ii = np.where((tb10 == bb) & closed0)[0]
        refc[int(bb)] = np.median(np.stack([np.asarray(Q[i])[:, c0:c1] for i in ii[::max(1, len(ii) // 150)]]), 0).astype(np.float32) if len(ii) >= 15 else gc
    view = np.zeros(n, np.float32)
    for i0 in range(0, n, 1000):
        X = np.asarray(Q[i0:i0 + 1000])[:, :, c0:c1].astype(np.float32); m_ = len(X)
        Cp = np.stack([refc[int(bb)] for bb in tb10[i0:i0 + m_]])
        X = X.reshape(m_, -1); Cp = Cp.reshape(m_, -1); X -= X.mean(1, keepdims=True); Cp -= Cp.mean(1, keepdims=True)
        view[i0:i0 + m_] = (X * Cp).sum(1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(Cp, axis=1) + 1e-6)
    eye = valid & ((PU[:, 0] >= MIN_PUPIL) | (PU[:, 5] >= MIN_PUPIL) | (view >= CLOSED_NCC))
    noeye = np.zeros(n, bool); d = np.diff(np.r_[0, (~eye).astype(int), 0]); on, off = np.where(d == 1)[0], np.where(d == -1)[0]
    for a_, b_ in zip(on, off):
        if (b_ - a_) >= 0.5 * fps: noeye[a_:b_] = True
    # islands of 'eye' shorter than 2 s between two bad runs (dark or no-eye) are the same disturbance (goggle re-seat:
    # BN f13033-14584 alternates dark / fabric / unseated lid) -> no-eye
    badm = noeye | ~valid; d = np.diff(np.r_[0, badm.astype(int), 0]); on, off = np.where(d == 1)[0], np.where(d == -1)[0]
    for e_, s_ in zip(off[:-1], on[1:]):
        if (s_ - e_) < 2 * fps: noeye[e_:s_] = True
    noeye &= valid
    dark = ~valid
    bad = dark | noeye
    EO[bad] = np.nan
    # ---- lid-skin brightness, normalised (0 = open median, 1 = skin template) ----
    yo = int(np.clip(np.median(yop), 0, H - 3)); ymi = int(np.clip(np.median(YM), yo + 2, H))
    LBraw = PR[:, :, yo:ymi].mean((1, 2)); lo = np.median(LBraw[openm]); hi = np.median(LBraw[closed0])
    LB = ((LBraw - lo) / max(hi - lo, 1e-3)).astype(np.float32); LB[bad] = np.nan
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, key + ".npz"), t=t, EO=EO, eo_strips=eo.astype(np.float32), y_u=YU, y_meet=YM, y_open=yopen,
                        y_open_src=src, A_open_px=A_open, LB=LB, pupil=PU, dark=dark, noeye=noeye, ncc_closed=view, mean=mean, sd=sd, xc=xc,
                        strip_offsets=offs, picture_cols=np.array([c0, c1]), fps=fps, pupil_level=Lp, t_core=t_core,
                        templ_S=np.stack([TEMPL[b]["S"] for b in sorted(TEMPL)]), templ_O=np.stack([TEMPL[b]["O"] for b in sorted(TEMPL)]),
                        templ_n_closed=np.array([TEMPL[b]["n_closed"] for b in sorted(TEMPL)]), closed_template_frames=closed0)
    print(key, "n", n, "dark %.4f noeye %.4f" % (dark.mean(), noeye.mean()), "open aperture %.0f px" % A_open,
          "y_open", np.round(yopen, 1), "(%s)" % src, "y_meet", np.round(np.median(YM, 0), 1),
          "closed-template frames", int(closed0.sum()), "| picture cols", c0, c1, "pupil level %.1f core<%.1f" % (Lp, t_core), flush=True)


S90 = "D:/Komisaruk_Lab/Iris Study/LID_COVARIATE/s90border"
CLOSED_NCC = 0.7


def open_border(meta, xc, offs):
    """median open-lid border row (q8) at each strip column from the validated two-line detector (s90border), open measured
    samples only (not closed, not blink-flagged, border measured, not relocated)"""
    f = os.path.join(S90, "%s_%s.npy" % (meta["subject"], meta["eye"]))
    if not os.path.exists(f): return None, None
    d = np.load(f, allow_pickle=True).item(); xs_full = 8.0 * (np.median(xc) + offs) + 4.0; Y = []
    for c, b in d.items():
        M = b["M"]; ci = {k: i for i, k in enumerate(b["cols"])}
        ok = (np.nan_to_num(M[:, ci["closed"]]) == 0) & (np.nan_to_num(M[:, ci["blink"]]) == 0) & (np.nan_to_num(M[:, ci["border_meas"]]) == 1) \
             & (np.nan_to_num(M[:, ci["relocated"]]) == 0) & np.isfinite(M[:, ci["ba"]])
        for r in M[ok]: Y.append(np.polyval(r[[ci["ba"], ci["bb"], ci["bc"]]], xs_full) / 8.0)
    if len(Y) < 50: return None, None
    return np.median(np.array(Y), 0).astype(np.float32), "s90border %s_%s (%d open samples)" % (meta["subject"], meta["eye"], len(Y))


if __name__ == "__main__":
    main(sys.argv[1])
