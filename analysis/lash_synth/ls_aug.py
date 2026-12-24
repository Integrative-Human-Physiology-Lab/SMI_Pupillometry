"""lash_synth/ls_aug.py -- real-data augmentations shared by the trainers (public research data; local or private Kaggle only):
  - EyelashNet captured lash-fringe alpha mattes (Xiao et al. 2021; non-commercial research, no redistribution) as REAL 2D lash shapes
    composited into synthetic frames (ls_scene.render_seq overlay=...), their alpha / orientation part of the ground truth;
  - PopEYE_2022 dark-floor texture bank (Gibertoni 2022, CC BY 4.0) for ls_scene.FLOOR_TEX."""
import numpy as np, cv2, torch

def make_overlay(rng, Hp, Wp, masks, dev, dec):
    """a random real lash fringe: matte scaled x1.5-3.5 (their lashes 1-2 px -> ours 3-6 px), rotated, flipped, defocused, translucent
    (x0.4-1); orientation from the matte's structure tensor; per-frame shift (motion). dec = ls_scene.dec (grey -> linear)."""
    m = cv2.imread(masks[int(rng.integers(len(masks)))], cv2.IMREAD_GRAYSCALE)
    if m is None: return None
    m = m.astype(np.float32) / 255.0; s = rng.uniform(1.5, 3.5); m = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    M_ = cv2.getRotationMatrix2D((m.shape[1] / 2, m.shape[0] / 2), rng.uniform(-40, 40) + (180 if rng.random() < 0.5 else 0), 1.0)
    m = cv2.warpAffine(m, M_, (m.shape[1], m.shape[0]))
    if rng.random() < 0.5: m = m[:, ::-1]
    ys, xs = np.nonzero(m > 0.3)
    if len(ys) < 50: return None
    k = int(rng.integers(len(ys))); cy, cx = ys[k] + int(rng.normal(0, Hp / 6)), xs[k] + int(rng.normal(0, Wp / 6))
    m = np.pad(m, ((Hp, Hp), (Wp, Wp))); crop = np.ascontiguousarray(m[cy + Hp - Hp // 2:cy + Hp - Hp // 2 + Hp, cx + Wp - Wp // 2:cx + Wp - Wp // 2 + Wp])
    if crop.shape != (Hp, Wp) or crop.max() < 0.2: return None
    sg = rng.uniform(0.0, 2.5)
    if sg > 0.3: crop = cv2.GaussianBlur(crop, (0, 0), sg)
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    Jxx, Jyy, Jxy = (cv2.GaussianBlur(v, (0, 0), 2.0) for v in (gx * gx, gy * gy, gx * gy))
    th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2
    a_ = np.clip(crop, 0, 1) * rng.uniform(0.4, 1.0)
    l_ = dec(rng.uniform(4, 60) if rng.random() < 0.7 else rng.uniform(100, 230))
    v_ = rng.normal(0, 1.5, 2); T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32, device=dev)
    return dict(a=T(a_), l=l_, oc=T(np.cos(2 * th)), os=T(np.sin(2 * th)), shift=[(int(round(-v_[0])), int(round(-v_[1]))), (0, 0), (int(round(v_[0])), int(round(v_[1])))])
