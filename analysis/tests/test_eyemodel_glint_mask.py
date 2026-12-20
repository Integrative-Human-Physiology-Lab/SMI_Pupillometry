"""Plan 2, Task 7 (pure part): halo model, predicted glint mask, edge crossing. The per-session report needs the rig
fit in the full head+goggle setup and is tested there."""
import cv2
import numpy as np

from eyemodel import glint_mask as GM


def _render_glint(shape, u, v, peak, halo, base=90.0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    r = np.hypot(xx - u, yy - v)
    return base + GM.halo_profile(r, peak, halo)


def test_halo_fit_recovers_synthetic():
    true = dict(sigma_px=3.0, bloom_lambda_px=8.0, bloom_frac=0.2)
    r = np.linspace(0, 30, 121)
    rng = np.random.default_rng(0)
    prof = GM.halo_profile(r, 160.0, true) + rng.normal(0, 0.5, r.size)
    h = GM.fit_halo_profiles([(r, prof, 160.0)])
    for k in true:
        assert abs(h[k] - true[k]) / true[k] < 0.15, (k, h[k])


def test_mask_catches_dim_glint():
    """a dim glint (peak 180 < glint_th 200) beside the pupil edge: the threshold mask misses it, the predicted
    mask covers it and the edge point next to it."""
    halo = dict(sigma_px=3.0, bloom_lambda_px=8.0, bloom_frac=0.2, level=3)
    shape = (400, 400)
    img = _render_glint(shape, 260, 200, 180.0 - 90.0, halo)          # peak brightness 180
    img = np.clip(img, 0, 255).astype(np.uint8)
    _, th = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY)
    assert th.max() == 0
    m = GM.glint_mask(shape, [dict(u=260, v=200, rel=0.5, kind="P1", peak=None)], halo, p1_peak=180.0)
    assert m[200, 260] > 0 and m[200, 252] > 0                         # the edge point 8 px away
    assert m[200, 200] == 0


def test_edge_crossing_flag():
    """a glint disc at 0.9 r, frame angle 15 deg: the flagged edge angles include 10..25 deg."""
    cx, cy, a = 200.0, 200.0, 50.0
    ell = ((cx, cy), (2 * a, 2 * a), 0.0)
    th = np.radians(15)
    g = [dict(u=cx + 0.9 * a * np.cos(th), v=cy + 0.9 * a * np.sin(th), rel=1.0, kind="P1", peak=250.0)]
    halo = dict(sigma_px=3.0, bloom_lambda_px=8.0, bloom_frac=0.2, level=3)
    ang = GM.edge_crossing(g, halo, ell, band_px=6)
    for t in range(10, 26):
        assert any(abs(((x - t + 180) % 360) - 180) < 0.6 for x in ang), t
    assert not any(abs(((x - 195 + 180) % 360) - 180) < 30 for x in ang)
