"""Summary statistics for the lash fit, computed IDENTICALLY on real frames and model renders, at the model render scale
(picture 1451 x 1080 -> 363 x 270, model renders mirrored back to the picture). Three classes kept separate by region and
signature (Valentin):
  LASH       continuous thin dark strands from the root band: zone = from 0.3 mm below to 2.5 mm above the measured lid
             contour; thin-ridge (Sato sigma 0.7-1.2 px at this scale) coverage per lid segment (5), orientation histogram
             (6 bins over 0-180 deg, structure tensor), coverage profile vs height above the lid (5 bands of 0.5 mm).
  SHADOW     soft multiplicative darkening on lit surfaces below the lid: zone = 0.3-3 mm below the lid, eye only (pupil and
             glints excluded); log-brightness profile vs depth (5 bands of 0.5 mm) relative to the 2.5-3 mm band, per segment.
  REFLECTION faint streaks inside the cornea: thin BRIGHT-ridge coverage inside the upper half of the pupil (dark backdrop),
             glints excluded (real), vs the model's corneal reflection map (lash hits x Fresnel) in the same area.
Stuck pixels are already filled in the real frames (step A); the same pixels are excluded from the statistics on both.
"""
import json, numpy as np, cv2
from skimage.filters import sato
S = 0.25; W, H = 363, 270; NSEG = 5
def _prep_real(z):
    x0, y0, x1, y1 = z["crop"]; g = np.zeros((1080, 1451), np.float32); g[y0:y1, x0:x1] = z["gray"]; valid = np.zeros((1080, 1451), np.uint8); valid[y0:y1, x0:x1] = 1
    dm = np.zeros((1080, 1451), np.uint8)
    if "defects" in z.files: dm[y0:y1, x0:x1] = z["defects"]
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA), cv2.resize(valid, (W, H), interpolation=cv2.INTER_NEAREST) > 0, cv2.resize(dm, (W, H), interpolation=cv2.INTER_NEAREST) > 0
def _prep_model(png):
    im = cv2.imread(png, cv2.IMREAD_GRAYSCALE)[:, ::-1].astype(np.float32); return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
def stats(g, lid, pupil, limbus_r, pxmm, valid, defects, refl=None):
    """g: grey image at 363x270 (picture orientation); lid: polynomial in picture px; pupil (x, y, r) picture px."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); Xp, Yp = xx / S, yy / S
    ylid = np.polyval(lid, Xp); dz = (ylid - Yp) / pxmm          # mm above the lid contour (+ = above)
    cx, cy, rp = pupil; span = (Xp > cx - 1.3 * limbus_r) & (Xp < cx + 1.3 * limbus_r)
    seg = np.clip(((Xp - (cx - 1.3 * limbus_r)) / (2.6 * limbus_r) * NSEG).astype(int), 0, NSEG - 1)
    glint = cv2.dilate((g > 225).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ok = valid & ~defects & ~glint & span
    G = g / 255.0; thin = sato(G, sigmas=[0.7, 1.0, 1.2], black_ridges=True); thin /= (np.percentile(thin[ok], 99.5) + 1e-9)
    Jx = cv2.Sobel(G, cv2.CV_32F, 1, 0, ksize=3); Jy = cv2.Sobel(G, cv2.CV_32F, 0, 1, ksize=3)
    Jxx, Jyy, Jxy = [cv2.GaussianBlur(a, (0, 0), 1.5) for a in (Jx * Jx, Jy * Jy, Jx * Jy)]; ori = (np.degrees(0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)) + 90) % 180   # strand direction
    out = {}
    lz = ok & (dz > -0.3) & (dz < 2.5); strand0 = (thin > 0.25) & lz
    # FIX 2 (strand continuity): a lash is a continuous strand from the root band -> keep only ridge components that touch the
    # band |dz| < 0.3 mm (isolated skin texture / pores / brow hairs are dropped); identical on real and model
    ncomp, labl = cv2.connectedComponents(strand0.astype(np.uint8), connectivity=8)
    root_lab = np.unique(labl[strand0 & (np.abs(dz) < 0.3)]); strand = np.isin(labl, root_lab[root_lab > 0]) & strand0
    out["lash_cov"] = [float(strand[lz & (seg == s)].mean()) if (lz & (seg == s)).any() else 0.0 for s in range(NSEG)]
    h, _ = np.histogram(ori[lz & strand], bins=6, range=(0, 180)); out["lash_ori"] = list((h / max(1, h.sum())).astype(float))
    out["lash_height"] = [float(strand[ok & (dz >= b) & (dz < b + 0.5)].mean()) if (ok & (dz >= b) & (dz < b + 0.5)).any() else 0.0 for b in np.arange(0, 2.5, 0.5)]
    eye = ok & (dz < -0.3) & (dz > -3.0) & (np.hypot(Xp - cx, Yp - cy) > rp + 4)
    L = np.log(g + 12.0); prof = []
    for s in range(NSEG):
        ref = L[eye & (seg == s) & (dz < -2.5)]; r0 = np.median(ref) if ref.size > 10 else np.nan
        prof += [float(np.median(L[eye & (seg == s) & (dz <= -b) & (dz > -b - 0.5)]) - r0) if (eye & (seg == s) & (dz <= -b) & (dz > -b - 0.5)).sum() > 10 else np.nan for b in np.arange(0.3, 2.8, 0.5)]
    out["shadow_prof"] = prof
    # FIX 4: lash-SHADOW texture separated from the smooth lid shadow + lighting field: high-pass of log brightness along the
    # lid (Gaussian 1.5 mm subtracted; slow fan / lid-shadow gradients cancel), dark-streak strength in the 0.3-1.5 mm band
    hp = L - cv2.GaussianBlur(L, (0, 0), 1.5 * pxmm * S); band = eye & (dz < -0.3) & (dz > -1.5)
    out["shadow_hf"] = [float(np.std(hp[band & (seg == s)])) if (band & (seg == s)).sum() > 10 else 0.0 for s in range(NSEG)]
    out["shadow_dark"] = [float((hp[band & (seg == s)] < -0.05).mean()) if (band & (seg == s)).sum() > 10 else 0.0 for s in range(NSEG)]
    pup_up = valid & ~glint & (np.hypot(Xp - cx, Yp - cy) < 0.9 * rp) & (Yp < cy)
    if refl is None:
        bright = sato(G, sigmas=[0.7, 1.0], black_ridges=False); out["refl"] = float((bright[pup_up] > 0.02).mean()) if pup_up.any() else 0.0
    else: out["refl"] = float((refl[pup_up] > 0).mean()) if pup_up.any() else 0.0
    return out
def real_stats(npz_path, lid, pupil, limbus_r, pxmm):
    z = np.load(npz_path, allow_pickle=False); g, valid, dm = _prep_real(z); return stats(g, lid, pupil, limbus_r, pxmm, valid, dm)
def model_stats(dirseed, frame, lid, pupil, limbus_r, pxmm, defects):
    g = _prep_model(f"{dirseed}/f{frame:05d}_full.png"); rf = cv2.imread(f"{dirseed}/f{frame:05d}_refl.png")[:, ::-1, 2]; rf = cv2.resize(rf, (W, H), interpolation=cv2.INTER_NEAREST)
    valid = np.ones((H, W), bool); return stats(g, lid, pupil, limbus_r, pxmm, valid, defects, refl=rf)
def vec(st, use_refl=False):
    v = np.r_[st["lash_cov"], st["lash_ori"], st["lash_height"], st.get("shadow_hf", [0] * 5), st.get("shadow_dark", [0] * 5)]   # (the absolute shadow profile is kept in the json but not used: lid shadow + lighting dominate it)
    return np.r_[v, st["refl"]] if use_refl else v
