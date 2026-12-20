"""Plan 2, Task 3: observations from our frames (glints, lids, darkening). Pure Python; no Unity."""
import json

import numpy as np
import pytest

from eyemodel import glints as G
from eyemodel import observations as OB
from eyemodel import sessions as S


def _blob(img, u, v, r, peak):
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    d2 = (xx - u) ** 2 + (yy - v) ** 2
    img[d2 <= r * r] = peak


def test_glint_sides_left_eye():
    """LEFT eye, mirrored frame: nasal = image RIGHT of the pupil centre, temporal = image left."""
    g = np.full((600, 800), 80, np.uint8)
    cx, cy, Rr = 400, 300, 60
    _blob(g, 450, 305, 4, 250)      # image right -> nasal
    _blob(g, 340, 300, 5, 245)      # image left  -> temporal
    r = G.detect_glints(g, cx, cy, Rr, eye="LEFT")
    assert r["nasal"] is not None and abs(r["nasal"]["u"] - 450) < 1
    assert r["temporal"] is not None and abs(r["temporal"]["u"] - 340) < 1
    # the RIGHT eye flips the sides
    r2 = G.detect_glints(g, cx, cy, Rr, eye="RIGHT")
    assert abs(r2["nasal"]["u"] - 340) < 1 and abs(r2["temporal"]["u"] - 450) < 1


def test_glint_extra_and_missing():
    """one main blob (>= glint_th) + one small dim blob (small_th..glint_th): the dim one is never a main glint."""
    g = np.full((600, 800), 80, np.uint8)
    cx, cy, Rr = 400, 300, 60
    _blob(g, 455, 300, 4, 252)      # nasal main
    _blob(g, 350, 310, 2, 170)      # dim, temporal side
    r = G.detect_glints(g, cx, cy, Rr, eye="LEFT")
    assert r["nasal"] is not None
    assert r["temporal"] is None
    assert len(r["extra"]) == 1 and abs(r["extra"][0]["u"] - 350) < 1
    # a bright blob far outside max_dist pupil radii is ignored entirely
    _blob(g, 790, 20, 3, 255)
    r = G.detect_glints(g, cx, cy, Rr, eye="LEFT")
    assert all(abs(e["u"] - 790) > 5 for e in r["extra"]) and abs(r["nasal"]["u"] - 455) < 1


def test_observed_darkening_synthetic():
    """iris 120; a lid shadow of depth 0.4 (factor 0.6) from the lid line down to row 228, then linear back to 1
    over 0 px (a step): the ratio profile finds the step within 1 px and the depth within 0.02."""
    H, W = 600, 800
    cx, cy, Rr = 400.0, 300.0, 50.0
    g = np.full((H, W), 120.0, np.float32)
    g[(np.mgrid[:H, :W][0] - cy) ** 2 + (np.mgrid[:H, :W][1] - cx) ** 2 <= Rr ** 2] = 20   # pupil
    lid_row = 200.0
    up = np.array([0.0, 0.0, lid_row])          # flat lid line y = 200
    g[:int(lid_row)] = 40                        # the lid itself
    g[int(lid_row):228, :] = np.where(g[int(lid_row):228, :] > 30, 120 * 0.6, g[int(lid_row):228, :])
    rows, ratio = OB.observed_darkening(g.astype(np.uint8), cx, cy, Rr, up, np.zeros((H, W), np.uint8))
    assert rows[0] >= lid_row and rows[-1] <= cy - Rr
    in_band = ratio[(rows >= 205) & (rows <= 224)]
    assert abs(np.median(in_band) - 0.6) < 0.02
    edge = OB.band_lower_edge(rows, ratio)
    assert abs(edge - 228) <= 1.0


def test_limbus_cal_bn_finite():
    clip = S.clip_path("BN_070622", "05_R_Scratch")
    L = S.limbus_cal_for(clip, 100)
    assert L is not None and np.isfinite(L[0]) and 330 <= L[2] <= 430
    sh = S.eye_shift_for(clip, 100)
    assert sh is None or all(np.isfinite(sh))


def test_session_for_clip():
    assert S.session_for_clip(S.clip_path("BN_070622", "06_L_Scratch")) == "BN_070622_LEFT"
    assert S.session_for_clip(S.clip_path("CL_06012022", "08_L_Nipple")) == "CL_06012022_LEFT"
    assert S.session_for_clip("D:/x/KC_070222_LEFT_whatever_03_R_Pupil.mp4") is None



def test_build_writes_entries(tmp_path):
    p = OB.build("BN_070622_LEFT", n_auto=4, out_root=tmp_path)
    obs = json.loads(p.read_text())
    fr = obs["frames"]
    hand = [f for f in fr if f["lid_src"] == "hand"]
    assert len(hand) >= 10
    assert any(f["clip"].endswith("06_L_Scratch.mp4") and f["frame"] == 530 for f in fr)
    for f in fr:
        for k in ("clip", "frame", "lid_src", "lid_coef", "ellipse", "Rr", "limbus", "eye_shift", "glints",
                  "darkening", "use"):
            assert k in f
    assert (p.parent / "contact_sheet.png").exists()


def test_glint_off_cornea_is_not_main():
    """a big bright blob outside the limbus (lid / sclera reflection) is never a main glint (BN f531)."""
    g = np.full((800, 1000), 80, np.uint8)
    cx, cy, Rr = 500, 400, 100
    _blob(g, 585, 400, 5, 250)          # nasal corneal glint
    _blob(g, 720, 260, 14, 255)         # bigger, brighter, outside the limbus (R 160)
    r = G.detect_glints(g, cx, cy, Rr, eye="LEFT", limbus=(500, 400, 160))
    assert abs(r["nasal"]["u"] - 585) < 1
    assert any(abs(e["u"] - 720) < 1 for e in r["extra"])


def test_glint_far_above_pupil_is_not_main():
    """the rim LEDs are at eye level: a bright blob well above the pupil centre is not a main glint (DB R Nipple)."""
    g = np.full((800, 1000), 80, np.uint8)
    cx, cy, Rr = 500, 400, 100
    _blob(g, 585, 405, 5, 250)          # nasal
    _blob(g, 440, 300, 6, 255)          # up-left (temporal side), 1.0 Rr above
    r = G.detect_glints(g, cx, cy, Rr, eye="LEFT")
    assert r["temporal"] is None and abs(r["nasal"]["u"] - 585) < 1
