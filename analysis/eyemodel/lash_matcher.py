"""
lash_matcher.py (v3) -- measure a subject's UPPER-eyelash geometry from a real IR eye frame, per lid segment, so the
Unity lash generator (unity_eye ShadowMatchJob 'strands', lashShape 'curlup') can be matched per subject.

Individual lashes cross and merge in these frames, so the matcher measures the lash population, not single lashes:

  1. ROOT LINE (lash line / lower boundary of the dark lid-margin + lash band) detected across the whole fissure by
     dynamic programming over image columns: per pixel a step score = mean gray just below minus mean gray just above
     (dark band above, bright eye below), a smoothness penalty between columns, the band kept above the pupil and
     below cy - 1.7 R. A traced lid_line (target JSON) is used as a soft prior where it exists; otherwise the seed
     is only the pupil and limbus.
  2. Lid frame: every pixel gets (s, d) from the nearest root-line point: s = position along the lid
     (-1 temporal .. +1 nasal, in units of EXT x limbus radius from the pupil centre), d = signed distance along the
     local lid normal (+ = out / up away from the eye, - = down onto the eye). px/mm from limbus radius = 5.85 mm.
  3. Dark thin-ridge map (Sato, black ridges, scales tied to px/mm) + ridge orientation and coherence from the
     Hessian. Ridges are normalised by the 95th percentile above the root line.
  4. TYPICAL LASH per segment = a constant-curvature arc model (take-off angle theta0 vs the lid normal, curvature
     kappa deg/mm) fitted as a FAMILY: the same arc is planted at every root point of the segment and the score is the
     orientation-gated ridge response (ridge * cos^2(ridge direction - arc tangent)) averaged along all of them.
     Exhaustive grid search -> no streamline integration, no sign flips. Length = arc length where the mean
     response along the fitted family falls back to background (censored if the arcs leave the frame first).
  5. DENSITY: lash crossings (ridge peaks) along a curve parallel to the root line at d = DENS_MM -> lashes/mm and
     a visible-count estimate per segment (a LOWER bound: overlapping lashes and rows merge in the image).
  6. HANGING lashes: ridge components below the root line that are connected to the root band, lash-oriented,
     coherent and reach >= HANG_MIN_MM onto the eye. The same detector run on a control line shifted into the iris
     (pure iris texture) gives the background rate. Reports fraction hanging, mean hanging direction and depth.

All angles are IMAGE-PLANE (projected) angles relative to the local lid normal: 0 = straight out of the lid,
+ = leaning toward NASAL, - = toward temporal. curl_deg = tip - take-off (+ = turns nasal). Also given relative to
image-up: *_img_deg (0 = straight up in the image, + = toward nasal).

Outputs <out>.json (per-segment parameters + a 'unity' block) and <out>_overlay.png (root line, fitted lash family per
segment, hanging lashes, to check by eye).

Usage:
  python lash_matcher.py <frame.png> <target.json> <out_prefix>
      target.json needs pupil_centre_px, limbus_radius_px; optional lid_line [[x,y],...] (or a JSON string of it),
      pupil_radius_px, nasal_is_image_right (default true = LEFT-eye Cloner video), eye ('LEFT'/'RIGHT').
  python lash_matcher.py --batch <out_dir>      # pick frames for all subjects/eyes, run, contact sheet, params JSON
"""
import sys, os, json, glob, numpy as np, cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.signal import find_peaks
from skimage.filters import sato
from skimage.feature import hessian_matrix
from skimage.measure import label, regionprops

LIMBUS_MM = 5.85
EXT = 2.1                 # root line searched to +-EXT x limbus radius from the pupil centre
NSEG = 7                  # segments along the lid, s in [-1, 1]
D_UP_MM, D_DN_MM = 9.0, 3.0
DENS_MM = 0.6             # density measured on a curve this far out from the root line
HANG_MIN_MM = 0.35        # a hanging lash reaches at least this far below the root line
TH_GRID = np.arange(-65, 66, 5.0)        # take-off, deg vs lid normal (+ nasal)
K_GRID = np.arange(-36, 37, 3.0)         # curvature, deg per mm (+ turns nasal)
FIT_MM = 2.5              # arc length used for the shape fit
LMAX_MM = 12.0
OCC_T = 0.25              # ridge x orientation-gate level that counts as 'on a lash'


# ----------------------------------------------------------------------------------------------- root line
def _step_score(g, h):
    """per pixel: mean of h px below (from +2) minus mean of h px above (to -2) -> large at the lower edge of a dark band."""
    gf = g.astype(np.float32)
    hi = np.percentile(gf[gf > 8], 90) if (gf > 8).any() else 255
    f = cv2.blur(np.minimum(gf, hi), (7, 1))           # glints / wet sparkle clipped: they must not make an 'edge' 
    c = np.vstack([np.zeros((1, f.shape[1]), np.float32), np.cumsum(f, 0)])
    H = f.shape[0]; y = np.arange(H)
    lo_a, lo_b = np.clip(y + 2, 0, H), np.clip(y + 2 + h, 0, H)
    up_a, up_b = np.clip(y - 2 - h, 0, H), np.clip(y - 2, 0, H)
    below = (c[lo_b] - c[lo_a]) / np.maximum(lo_b - lo_a, 1)[:, None]
    above = (c[up_b] - c[up_a]) / np.maximum(up_b - up_a, 1)[:, None]
    sc = below - above
    sc[:h + 3] = 0; sc[-h - 3:] = 0
    # the band above must be DARK (lash / margin), not just darker than the sclera: mild bonus for dark above
    return sc - 0.25 * above


def detect_root_line(g, cx, cy, rp, R, px_mm, lid_line=None, x_lim=None):
    H, W = g.shape
    h = max(6, int(round(0.2 * px_mm)))
    S = _step_score(g, h)
    xa = int(max(x_lim[0] if x_lim else 0, cx - EXT * R)); xb = int(min(x_lim[1] if x_lim else W - 1, cx + EXT * R))
    step = 3
    xs = np.arange(xa, xb + 1, step)
    ymin = int(max(h + 4, cy - 1.75 * R))
    ylo = np.full(len(xs), ymin)
    yhi = np.empty(len(xs), int)
    for k, x in enumerate(xs):
        dx = abs(x - cx); rr = 1.08 * rp + 10
        env = cy + 0.3 * R - 0.6 * R * max(0.0, 1 - (dx / (EXT * R)) ** 2)    # lid envelope: low only toward the canthi
        yhi[k] = int(min(env, cy - np.sqrt(rr ** 2 - dx ** 2) - 8)) if dx < rr else int(env)
    yhi = np.clip(yhi, ymin + 5, H - h - 4)
    ys_all = np.arange(ymin, int(yhi.max()) + 1)
    ny = len(ys_all)
    sc = np.full((len(xs), ny), -1e9, np.float32)
    for k, x in enumerate(xs):
        col = S[ys_all, x]
        ok = (ys_all >= ylo[k]) & (ys_all <= yhi[k])
        sc[k, ok] = col[ok]
    if lid_line is not None and len(lid_line) > 2:
        L = np.asarray(lid_line, float); o = np.argsort(L[:, 0]); L = L[o]
        tol = 0.35 * px_mm
        for k, x in enumerate(xs):
            if L[0, 0] <= x <= L[-1, 0]:
                yl = np.interp(x, L[:, 0], L[:, 1]); dev = np.maximum(np.abs(ys_all - yl) - tol, 0)
                sc[k] -= 0.08 * dev   # gray levels per px beyond tolerance
    # DP: maximise sum(score) - lam * dy^2, |dy| <= J per column step
    J = 5; lam = 1.0
    acc = sc[0].copy(); back = np.zeros((len(xs), ny), np.int16)
    for k in range(1, len(xs)):
        best = np.full(ny, -1e18); arg = np.zeros(ny, np.int16)
        for j in range(-J, J + 1):
            sh = np.full(ny, -1e18)
            if j >= 0: sh[j:] = acc[:ny - j] if j else acc
            else: sh[:j] = acc[-j:]
            v = sh - lam * j * j
            m = v > best; best[m] = v[m]; arg[m] = j
        acc = best + sc[k]; back[k] = arg
    yi = np.zeros(len(xs), int); yi[-1] = int(np.argmax(acc))
    for k in range(len(xs) - 1, 0, -1): yi[k - 1] = yi[k] - back[k, yi[k]]
    ys = ys_all[yi].astype(float)
    strength = sc[np.arange(len(xs)), yi]
    # smooth (the DP path is piecewise; lid is smooth)
    ys = ndi.gaussian_filter1d(ys, max(3, 0.3 * px_mm / step), mode='nearest')
    # trim ends where the edge is weak (beyond the canthi / out of the picture)
    st = ndi.uniform_filter1d(strength, 9)
    good = st > 0.25 * np.percentile(st, 75)
    if good.any():
        i0 = np.argmax(good); i1 = len(good) - np.argmax(good[::-1])
        xs, ys, strength = xs[i0:i1], ys[i0:i1], strength[i0:i1]
    return xs.astype(float), ys, strength


def resample_line(xs, ys, step=1.0):
    p = np.c_[xs, ys]; seg = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    u = np.arange(0, seg[-1], step)
    return np.c_[np.interp(u, seg, p[:, 0]), np.interp(u, seg, p[:, 1])]


# ----------------------------------------------------------------------------------------------- ridge maps
def ridge_maps(sub, px_mm):
    k = px_mm / 67.0
    R = sato(sub, sigmas=[2.0 * k, 2.8 * k, 3.6 * k], black_ridges=True, mode='reflect')
    # specular glints / wet-skin sparkle make dark 'rings' between bright spots: blank a halo around bright pixels
    hi = sub > max(0.75, np.percentile(sub, 99.0))
    hi = cv2.dilate(hi.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(9 * k) | 1, int(9 * k) | 1))) > 0
    R[hi] = 0
    sg = 2.0 * k
    Hrr, Hrc, Hcc = hessian_matrix(sub, sigma=sg, order='rc', use_gaussian_derivatives=False)
    th = 0.5 * np.arctan2(2 * Hrc, Hcc - Hrr)          # direction of max curvature (x = cols, y = rows)
    ang = th + np.pi / 2                               # along the dark line
    tr = Hrr + Hcc; dd = np.sqrt((Hrr - Hcc) ** 2 + 4 * Hrc ** 2)
    l1, l2 = 0.5 * (tr + dd), 0.5 * (tr - dd)
    coh = (np.abs(l1) - np.abs(l2)) / (np.abs(l1) + np.abs(l2) + 1e-9)
    coh = np.abs(coh)
    # dark ridge -> positive curvature across it
    R = R * (np.maximum(l1, 0) > 0)
    return R, ang, coh


# ----------------------------------------------------------------------------------------------- main measurement
def measure(g, T, out=None, title="", root_line=None, black_level=6):
    """root_line: optional [[x, y], ...] picture px (e.g. the KNOWN lash line of a rendered model frame) used instead
    of the detected one; black_level: grey at or below which a pixel counts as outside the picture (default 6)."""
    H, W = g.shape
    cx, cy = map(float, T['pupil_centre_px'])
    Rl = float(T['limbus_radius_px']); px_mm = Rl / LIMBUS_MM
    rp = float(T.get('pupil_radius_px', 0.55 * Rl))
    nasal_right = bool(T.get('nasal_is_image_right', True))
    lid_line = T.get('lid_line')
    if isinstance(lid_line, str): lid_line = json.loads(lid_line)
    cols = np.where(g.mean(0) > black_level)[0]
    x_lim = (int(cols[0]), int(cols[-1])) if len(cols) else (0, W - 1)

    if root_line is not None:
        rl = np.asarray(root_line, float); rl = rl[np.argsort(rl[:, 0])]
        xs = np.arange(int(max(x_lim[0], rl[0, 0])), int(min(x_lim[1], rl[-1, 0])) + 1).astype(float); ys = np.interp(xs, rl[:, 0], rl[:, 1])
    else:
        xs, ys, strength = detect_root_line(g, cx, cy, rp, Rl, px_mm, lid_line, x_lim)
    P = resample_line(xs, ys, 1.0)
    Ps = ndi.gaussian_filter1d(P, 1.2 * px_mm, axis=0, mode='nearest')                    # normals from a ~1 mm-smoothed line
    tg = np.gradient(Ps, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9   # toward +x
    nrm = np.c_[tg[:, 1], -tg[:, 0]]                                                          # up (out of the eye)
    tn = tg if nasal_right else -tg                                                           # toward nasal
    s_of = (P[:, 0] - cx) / (EXT * Rl); s_of = s_of if nasal_right else -s_of

    # ROI and per-pixel (s, d)
    up, dn = D_UP_MM * px_mm, D_DN_MM * px_mm
    x0 = int(max(0, P[:, 0].min() - 0.5 * up)); x1 = int(min(W - 1, P[:, 0].max() + 0.5 * up))
    y0 = int(max(0, P[:, 1].min() - up)); y1 = int(min(H - 1, P[:, 1].max() + dn))
    sub = g[y0:y1 + 1, x0:x1 + 1].astype(np.float32) / 255.0
    Rr, ang, coh = ridge_maps(sub, px_mm)
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    tree = cKDTree(P)
    dist, idx = tree.query(np.c_[xx.ravel(), yy.ravel()]); idx = idx.reshape(xx.shape)
    D = (xx - P[idx, 0]) * nrm[idx, 0] + (yy - P[idx, 1]) * nrm[idx, 1]
    endp = (idx == 0) | (idx == len(P) - 1)
    above = (D > 2) & (D < up) & ~endp
    nrm95 = np.percentile(Rr[above], 95) if above.any() else 1.0
    Rn = np.clip(Rr / (nrm95 + 1e-9), 0, 1.5)
    # orientation of each ridge pixel relative to the local lid normal (+ nasal), folded to (-90, 90]
    nang = np.arctan2(nrm[idx, 1], nrm[idx, 0]); tang = np.arctan2(tn[idx, 1], tn[idx, 0])
    vx, vy = np.cos(ang), np.sin(ang)
    rel = np.degrees(np.arctan2(vx * np.cos(tang) + vy * np.sin(tang), vx * np.cos(nang) + vy * np.sin(nang)))
    rel = (rel + 90) % 180 - 90

    def sample(img, px, py):
        return ndi.map_coordinates(img, [py - y0, px - x0], order=1, mode='constant', cval=np.nan)

    bg_resp = float(np.median((Rn * 0.5)[above]))     # random orientation -> <cos^2> = 0.5
    bg_occ = float(np.mean((Rn * np.cos(np.radians(rel)) ** 2)[above] > OCC_T))   # chance occupancy
    segs = []
    sb = np.linspace(-1, 1, NSEG + 1)
    fams = []
    for i in range(NSEG):
        m = (s_of >= sb[i]) & (s_of < sb[i + 1])
        seg = dict(segment=i, s_range=[round(sb[i], 2), round(sb[i + 1], 2)])
        if m.sum() < 0.8 * px_mm:
            seg['status'] = 'outside picture / no root line'; segs.append(seg); fams.append(None); continue
        ii = np.where(m)[0]; seg['root_len_mm'] = round(len(ii) / px_mm, 2)
        c_ = ii[len(ii) // 2]; room = 0.0
        while room < LMAX_MM * px_mm:
            q_ = P[c_] + (room + 2) * nrm[c_]
            if not (0 <= q_[0] < W and 0 <= q_[1] < H) or g[int(q_[1]), int(q_[0])] <= black_level: break
            room += 2
        seg['room_above_mm'] = round(room / px_mm, 2)
        if room < 1.0 * px_mm:
            seg['status'] = 'lashes out of frame (%.1f mm above the root line)' % (room / px_mm)
            segs.append(seg); fams.append(None); continue
        seg['covered_frac'] = round(len(ii) / (2 * EXT * Rl / NSEG), 2)
        roots = ii[::max(1, int(0.2 * px_mm))]
        r0 = P[roots]; n0 = nrm[roots]; t0 = tn[roots]
        # ---- family arc fit
        # samples are weighted by their OUTWARD progress (cos phi): the score is an average over distance from the
        # lid (0.15 .. FIT_MM), so arcs lying along the lid band cannot win by riding the crowded lash bases
        u = np.linspace(0.05, 4 * FIT_MM, 160) * px_mm
        TH, KK = np.radians(TH_GRID), np.radians(K_GRID) / px_mm
        scores = np.zeros((len(TH), len(KK)))
        for a, th in enumerate(TH):
            for b, kk in enumerate(KK):
                if abs(kk) < 1e-9:
                    cn, ct = u * np.cos(th), u * np.sin(th)
                else:
                    cn = (np.sin(th + kk * u) - np.sin(th)) / kk; ct = (np.cos(th) - np.cos(th + kk * u)) / kk
                phi = th + kk * u
                w = np.maximum(np.cos(phi), 0) * (cn >= 0.3 * px_mm) * (cn <= FIT_MM * px_mm)   # skip the crowded lash bases
                turn = np.where(np.cos(phi) <= 0)[0]
                if len(turn): w[turn[0]:] = 0
                reach = min(1.0, cn[w > 0].max() / (FIT_MM * px_mm)) if (w > 0).any() else 0
                if reach < 0.8: scores[a, b] = -1; continue
                k_ = w > 0
                px = r0[:, 0:1] + cn[None, k_] * n0[:, 0:1] + ct[None, k_] * t0[:, 0:1]
                py = r0[:, 1:2] + cn[None, k_] * n0[:, 1:2] + ct[None, k_] * t0[:, 1:2]
                rr = sample(Rn, px, py); ra = sample(rel, px, py)
                v = rr * np.cos(np.radians(ra) - phi[None, k_]) ** 2
                ww = np.broadcast_to(w[k_][None], v.shape) * np.isfinite(v)
                scores[a, b] = reach * np.nansum(v * ww) / max(ww.sum(), 1e-9)
        a, b = np.unravel_index(np.argmax(scores), scores.shape)
        th, kk = TH[a], KK[b]
        # ---- length from the response profile along the fitted family
        uL = np.arange(0.1, LMAX_MM, 0.1) * px_mm
        if abs(kk) < 1e-9: cn, ct = uL * np.cos(th), uL * np.sin(th)
        else: cn = (np.sin(th + kk * uL) - np.sin(th)) / kk; ct = (np.cos(th) - np.cos(th + kk * uL)) / kk
        phi = th + kk * uL
        px = r0[:, 0:1] + cn[None] * n0[:, 0:1] + ct[None] * t0[:, 0:1]
        py = r0[:, 1:2] + cn[None] * n0[:, 1:2] + ct[None] * t0[:, 1:2]
        rr = sample(Rn, px, py); ra = sample(rel, px, py)
        prof_all = rr * np.cos(np.radians(ra) - phi[None]) ** 2
        # length from lash OCCUPANCY: the fraction of the planted arcs that still lie on a lash-oriented ridge. A single
        # long structure (skin crease, brow hair) moves one arc, not the population, so it cannot extend the length.
        valid = np.isfinite(prof_all).mean(0)
        with np.errstate(all='ignore'):
            occ = np.nanmean(np.where(np.isfinite(prof_all), prof_all > OCC_T, np.nan), 0)
        prof = ndi.uniform_filter1d(np.nan_to_num(occ), 5)
        prof[valid < 0.3] = np.nan
        pk = np.nanmax(prof[:30]) if np.isfinite(prof[:30]).any() else np.nan
        thr = bg_occ + 0.3 * (pk - bg_occ)
        L_mm = np.nan; censored = False
        if np.isfinite(pk) and pk > bg_occ:
            ipk = int(np.nanargmax(prof[:30]))
            below = np.where((prof[ipk:] < thr) | ~np.isfinite(prof[ipk:]))[0]
            if len(below):
                j = ipk + below[0]; L_mm = uL[j] / px_mm; censored = not np.isfinite(prof[j])
            else:
                L_mm = uL[-1] / px_mm; censored = True
        # ---- density: lash crossings along the root line offset by DENS_MM
        q = P[ii] + DENS_MM * px_mm * nrm[ii]
        rq = sample(Rn, q[:, 0], q[:, 1]); aq = sample(rel, q[:, 0], q[:, 1])
        lashlike = np.nan_to_num(rq) * (np.abs(np.nan_to_num(aq, nan=90)) < 70)
        pk_i, _ = find_peaks(ndi.gaussian_filter1d(lashlike, 1.0), height=0.25, distance=max(2, int(0.12 * px_mm)))
        per_mm = len(pk_i) / (len(ii) / px_mm)
        seg.update(takeoff_deg=round(float(np.degrees(th)), 1), curvature_deg_per_mm=round(float(np.degrees(kk) * px_mm), 1),
                   fit_score=round(float(scores[a, b]), 3), fit_contrast=round(float(scores[a, b] / max(np.median(scores), 1e-6)), 2),
                   length_mm=None if not np.isfinite(L_mm) else round(float(L_mm), 2), length_censored=bool(censored),
                   lashes_per_mm=round(per_mm, 2), visible_count=int(len(pk_i)))
        if np.isfinite(L_mm):
            seg['tip_deg'] = round(float(np.degrees(th + kk * L_mm * px_mm)), 1)
            seg['curl_deg'] = round(seg['tip_deg'] - seg['takeoff_deg'], 1)
        # image-up referenced angles at the segment centre root
        c = ii[len(ii) // 2]; nup = np.degrees(np.arctan2(nrm[c, 0] * (1 if nasal_right else -1), -nrm[c, 1]))
        seg['lid_normal_img_deg'] = round(float(nup), 1)
        seg['takeoff_img_deg'] = round(float(nup + seg['takeoff_deg']), 1)
        if 'tip_deg' in seg: seg['tip_img_deg'] = round(float(nup + seg['tip_deg']), 1)
        why = []
        if seg['fit_contrast'] < 1.3: why.append('weak fit (contrast %.2f < 1.3)' % seg['fit_contrast'])
        if abs(seg['takeoff_deg']) >= TH_GRID.max(): why.append('take-off at the grid limit (along-lid structure likely)')
        if abs(seg.get('curl_deg', 0)) > 90: why.append('curl > 90 deg')
        if seg['length_mm'] is None or seg['length_mm'] > 8: why.append('length missing or > 8 mm')
        seg['reliable'] = not why
        if why: seg['unreliable_because'] = '; '.join(why)
        segs.append(seg); fams.append((roots, th, kk, L_mm, ii, pk_i))

    # ---- hanging lashes: root-connected, lash-oriented ridge components below the root line
    def hanging(shift_px):
        Dsh = D + shift_px
        thr_r = 0.3
        mk = (Rn > thr_r) & (coh > 0.35) & (np.abs(rel) < 65) & (Dsh > -2.5 * px_mm) & (Dsh < 0.25 * px_mm) & ~endp
        lab = label(mk, connectivity=2)
        res = []
        for rgn in regionprops(lab):
            cc = rgn.coords; dv = Dsh[cc[:, 0], cc[:, 1]]
            if dv.max() < -0.05 * px_mm: continue            # not touching the root band
            if dv.min() > -HANG_MIN_MM * px_mm: continue      # does not reach onto the eye
            if rgn.major_axis_length < 0.4 * px_mm: continue
            low = cc[dv < -0.1 * px_mm]
            if len(low) < 5: continue
            ra = rel[low[:, 0], low[:, 1]]
            res.append(dict(coords=cc, s=float(np.median(s_of[idx[cc[:, 0], cc[:, 1]]])), depth_mm=float(-dv.min() / px_mm),
                            ori=float(np.degrees(0.5 * np.arctan2(np.sin(np.radians(2 * ra)).mean(), np.cos(np.radians(2 * ra)).mean())))))
        return res
    hang = hanging(0.0)
    ctrl = hanging(0.45 * Rl)            # control line inside the iris: iris texture only
    # control band shifted 0.45 R down; restrict the control to columns over the iris but clear of the pupil
    for i, seg in enumerate(segs):
        if fams[i] is None: continue
        hs = [h for h in hang if sb[i] <= h['s'] < sb[i + 1]]
        cs = [h for h in ctrl if sb[i] <= h['s'] < sb[i + 1]]
        nvis = max(seg['visible_count'], 1)
        seg['hanging_count'] = len(hs); seg['hanging_control_count'] = len(cs)
        seg['hanging_frac'] = round(max(len(hs) - len(cs), 0) / nvis, 2)
        if hs:
            seg['hanging_depth_mm'] = round(float(np.median([h['depth_mm'] for h in hs])), 2)
            # hanging direction: 0 = straight down onto the eye, + toward nasal (lines are undirected: down-going reading)
            seg['hanging_dir_deg'] = round(float(-np.median([h['ori'] for h in hs])), 1)

    # ---- overlay
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for h in hang:
        cc = h['coords']; vis[cc[:, 0] + y0, cc[:, 1] + x0] = (40, 40, 255)
    cv2.polylines(vis, [P.astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
    if lid_line is not None:
        cv2.polylines(vis, [np.asarray(lid_line, np.int32)], False, (255, 0, 255), 1, cv2.LINE_AA)
    for i, seg in enumerate(segs):
        sx = sb[i] * EXT * Rl * (1 if nasal_right else -1) + cx
        jj = int(np.argmin(np.abs(P[:, 0] - sx)))
        if 0 < jj < len(P) - 1:
            a_ = P[jj] - 12 * nrm[jj]; b_ = P[jj] + 12 * nrm[jj]
            cv2.line(vis, tuple(a_.astype(int)), tuple(b_.astype(int)), (255, 255, 255), 2)
        if fams[i] is None: continue
        roots, th, kk, L_mm, ii, pk_i = fams[i]
        Ld = (L_mm if np.isfinite(L_mm) else 2.0) * px_mm
        uu = np.linspace(0, Ld, 60)
        if abs(kk) < 1e-9: cn, ct = uu * np.cos(th), uu * np.sin(th)
        else: cn = (np.sin(th + kk * uu) - np.sin(th)) / kk; ct = (np.cos(th) - np.cos(th + kk * uu)) / kk
        for k, r in enumerate(roots[::3]):
            p = P[r][None] + cn[:, None] * nrm[r][None] + ct[:, None] * tn[r][None]
            col = (0, 230, 0) if seg['reliable'] else (150, 150, 150)
            cv2.polylines(vis, [p.astype(np.int32)], False, col, 3 if k == len(roots[::3]) // 2 else 1, cv2.LINE_AA)
        q = P[ii[pk_i]] + DENS_MM * px_mm * nrm[ii[pk_i]]
        for qq in q: cv2.circle(vis, tuple(qq.astype(int)), 3, (255, 160, 0), -1)
        r = roots[len(roots) // 2]; tp = P[r] + (Ld + 25) * nrm[r]
        txt = ("" if seg['reliable'] else "? ") + "%+d %+.0f/mm %s%.1fmm" % (seg['takeoff_deg'], seg['curvature_deg_per_mm'], '>' if seg['length_censored'] else '',
                                          seg['length_mm'] or 0)
        tp = np.clip(tp, [5, 18], [W - 260, H - 120])
        cv2.putText(vis, txt, tuple(tp.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, txt, tuple(tp.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 120), 1, cv2.LINE_AA)
    nas = 'nasal ->' if nasal_right else '<- nasal'
    hdr = [title, "yellow: detected lash ROOT line   green: fitted typical lash family per segment (thick = segment centre)",
           "orange dots: lash crossings at %.1f mm (density)   red: lashes hanging onto the eye   magenta: traced lid_line   %s" % (DENS_MM, nas),
           "label: take-off deg vs lid normal (+nasal), curvature deg/mm, length (> = censored by frame); gray + '?' = unreliable segment"]
    hdr = [h for h in hdr if h]
    for k, t in enumerate(hdr):
        yb = H - 12 - 24 * (len(hdr) - 1 - k)
        cv2.rectangle(vis, (0, yb - 19), (W, yb + 6), (0, 0, 0), -1)
        cv2.putText(vis, t, (12, yb), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, t, (12, yb), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    res = dict(px_per_mm=round(px_mm, 2), limbus_radius_px=Rl, pupil_centre_px=[cx, cy], nasal_is_image_right=nasal_right,
               root_line_px=[[round(float(a), 1), round(float(b), 1)] for a, b in P[::10]],
               background_response=round(bg_resp, 3), background_occupancy=round(bg_occ, 3), segments=segs)
    res['summary'] = summarize(segs)
    res['note'] = ("image-plane angles vs the local lid normal: 0 = straight out of the lid, + toward nasal; curl = tip - takeoff "
                   "(+ turns nasal); *_img_deg = same vs image-up; length censored = arcs left the frame before the lashes ended; "
                   "visible_count is a lower bound (overlapping lashes/rows merge); hanging_frac = (root-connected lash ridges "
                   "reaching >= %.2f mm onto the eye - iris-texture control) / visible lashes" % HANG_MIN_MM)
    if out:
        cv2.imwrite(out + '_overlay.png', vis)
        json.dump(res, open(out + '.json', 'w'), indent=1)
    return res, vis


def summarize(segs):
    ok = [s for s in segs if s.get('reliable')]
    if not ok: return dict(n_reliable_segments=0)
    w = np.array([s['root_len_mm'] for s in ok])
    cen = [s for s in ok if abs(0.5 * (s['s_range'][0] + s['s_range'][1])) < 0.35]
    nas = [s for s in ok if 0.5 * (s['s_range'][0] + s['s_range'][1]) > 0.35]
    tem = [s for s in ok if 0.5 * (s['s_range'][0] + s['s_range'][1]) < -0.35]
    f = lambda L, k: round(float(np.median([s[k] for s in L if s.get(k) is not None])), 2) if [s for s in L if s.get(k) is not None] else None
    lens = [s['length_mm'] for s in ok if s.get('length_mm')]
    tot_mm = 2 * EXT * LIMBUS_MM   # full s range in mm (limbus units)
    dens = float(np.average([s['lashes_per_mm'] for s in ok], weights=w))
    hang_n = sum(max(s.get('hanging_count', 0) - s.get('hanging_control_count', 0), 0) for s in ok)
    vis_n = sum(s['visible_count'] for s in ok)
    return dict(n_reliable_segments=len(ok), takeoff_central_deg=f(cen, 'takeoff_deg'), takeoff_nasal_deg=f(nas, 'takeoff_deg'), takeoff_temporal_deg=f(tem, 'takeoff_deg'),
                curl_central_deg=f(cen, 'curl_deg'), curl_nasal_deg=f(nas, 'curl_deg'), curl_temporal_deg=f(tem, 'curl_deg'),
                length_central_mm=f(cen, 'length_mm'), length_nasal_mm=f(nas, 'length_mm'), length_temporal_mm=f(tem, 'length_mm'),
                length_any_censored=any(s['length_censored'] for s in ok),
                lashes_per_mm=round(dens, 2), visible_count_measured=vis_n,
                visible_count_full_lid_est=int(round(dens * tot_mm)),
                hanging_frac=round(hang_n / max(vis_n, 1), 2), hanging_frac_nasal=f(nas, 'hanging_frac'),
                hanging_dir_nasal_deg=f(nas, 'hanging_dir_deg'))


def main(frame_p, target_p, out, root_line=None, black_level=6):
    g = cv2.imread(frame_p, 0)
    T = json.load(open(target_p))
    rl = None
    if root_line:   # a JSON file: [[x, y], ...] or {"root_line_px": [...]} (e.g. a previous lash_matcher output)
        J = json.load(open(root_line)); rl = J["root_line_px"] if isinstance(J, dict) else J
    res, _ = measure(g, T, out, title=os.path.basename(out), root_line=rl, black_level=black_level)
    res['frame'] = frame_p; json.dump(res, open(out + '.json', 'w'), indent=1)
    for s in res['segments']: print(s)
    print(res['summary'])


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--batch':
        from lash_batch import run_batch
        run_batch(sys.argv[2])
    else:
        import argparse
        ap = argparse.ArgumentParser(description="lash matcher: frame.png target.json out_prefix")
        ap.add_argument("frame"); ap.add_argument("target"); ap.add_argument("out")
        ap.add_argument("--root-line", default=None, help="JSON with the known root (lash) line [[x,y],...] or a lash_matcher output (root_line_px)")
        ap.add_argument("--black-level", type=float, default=6, help="grey <= this counts as outside the picture (default 6)")
        A = ap.parse_args(); main(A.frame, A.target, A.out, A.root_line, A.black_level)
