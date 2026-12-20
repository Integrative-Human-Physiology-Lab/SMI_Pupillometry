"""Integration tests for the Unity HDRP eye rig (Plan 1). Real headless renders on the GPU.
Run from analysis/:  ../.venv/Scripts/python.exe -m pytest tests/test_unity_rig.py -v"""
import numpy as np

from unity_helpers import render, imread_gray

BASE = {"width": 640, "height": 480}


# ---------------- Task 1: HDRP + ray tracing + harness ----------------

def test_hdrp_render_not_black():
    out, info = render(BASE, "t1_stub")
    img = imread_gray(out / "t1_stub_lit.png")
    assert img.shape == (480, 640)
    assert img.mean() > 5, f"render is black (mean {img.mean():.2f})"
    assert info["hdrp"] is True


def test_shadow_mode_reported():
    out, info = render(BASE, "t1_stub")
    assert "shadowMode" in info
    assert info["shadowMode"] == "raytraced", f"expected ray-traced shadows on the RTX 3060 Ti, got {info['shadowMode']}"
    assert info["unityVersion"].startswith("6000.5")


# ---------------- Task 2: the official HDRP eye at anatomical scale ----------------

# Eye-geometry tests light the eye with one LED in front of it, slightly below the axis, inside the eye cup.
# (The plan's default rim LEDs, 18 mm from the eye centre at pupil height, lie behind the cornea apex plane and
# light the front of the eye only at grazing angles: the iris is too dark to measure.)
FRONT_LED = [{"name": "LED_front", "x": 0.0, "y": -7.0, "z": -19.5, "size": 1.0, "intensity": 120.0}]
EYE = {"width": 720, "height": 540, "camDist": 60.0, "camFovDeg": 30.0, "eyeR": 12.0, "pupilR": 2.5,
       "leds": FRONT_LED}


def focal_px(p):
    return (p["height"] / 2) / np.tan(np.radians(p["camFovDeg"]) / 2)


def find_pupil(img):
    """the pupil: the largest solid (disc-like) near-black blob that does not touch the image border."""
    import cv2
    sclera_level = np.percentile(img[img > 0], 90)
    m = (img < 0.15 * sclera_level).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    h, w = img.shape
    best = None
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h or area < 50:
            continue
        if area / (np.pi / 4 * bw * bh) < 0.8:        # rings, slivers
            continue
        if best is None or area > stats[best][4]:
            best = k
    assert best is not None, "no pupil found"
    return lab == best, sclera_level


def find_pupil_iris(img):
    """pupil = largest solid near-black blob; iris width = distance between the sclera crossings (half-way
    between iris and sclera levels) of the row profile through the pupil centre."""
    h, w = img.shape
    pupil, sclera_level = find_pupil(img)
    ys, xs = np.nonzero(pupil)
    pc = (ys.mean(), xs.mean())
    pd = 2 * np.sqrt(pupil.sum() / np.pi)
    row = img[int(round(pc[0])) - 2: int(round(pc[0])) + 3].mean(axis=0)
    x0, x1 = xs.min(), xs.max()
    iris_level = np.median(np.r_[row[max(x0 - int(0.3 * pd), 0): x0 - 2], row[x1 + 3: x1 + int(0.3 * pd)]])
    win = int(0.3 * pd)

    def edge(start, step):
        """walk out from the pupil to the dark limbal ring, then to half-way up to the local sclera level."""
        i = start
        while 0 < i < w - 1 and row[i] >= 0.3 * iris_level:
            i += step
        ring = row[i]
        j = np.clip(i + step * win, 0, w - 1)
        seg = row[min(i, j): max(i, j) + 1]
        sclera = seg.max()
        while 0 < i < w - 1 and row[i] < ring + 0.5 * (sclera - ring):
            i += step
        return i

    left, right = edge(x0 - 1, -1), edge(x1 + 1, +1)
    iw = right - left - 1                 # iris (+ pupil) width on the row through the pupil centre
    return pc, pd, iw, (left, right)


def test_eye_iris_diameter_px():
    out, info = render(EYE, "t2_eye")
    img = imread_gray(out / "t2_eye_lit.png")
    pc, pd, iw, _ = find_pupil_iris(img)
    f = focal_px(EYE)
    z_limbus = np.sqrt(12.0 ** 2 - 6.0 ** 2)          # limbus plane on a 12 mm globe, iris radius 6 mm
    expected = 2 * 6.0 * f / (EYE["camDist"] - z_limbus)
    assert abs(iw - expected) / expected <= 0.05, f"iris {iw:.1f} px, expected {expected:.1f} px (+-5 %)"
    assert abs(pc[1] - EYE["width"] / 2) < 0.05 * iw and abs(pc[0] - EYE["height"] / 2) < 0.05 * iw


def test_gaze_moves_pupil():
    out0, _ = render(EYE, "t2_eye")
    out1, _ = render({**EYE, "gazeX": 20.0}, "t2_gaze20")
    pc0, _, iw0, _ = find_pupil_iris(imread_gray(out0 / "t2_eye_lit.png"))
    pc1, _, _, _ = find_pupil_iris(imread_gray(out1 / "t2_gaze20_lit.png"))
    assert pc1[1] - pc0[1] >= 0.10 * iw0, f"pupil moved {pc1[1] - pc0[1]:.1f} px, need >= {0.1 * iw0:.1f}"


# ---------------- Task 3: SMI goggles, hot mirror, side camera ----------------

def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def eye_region(p):
    """disc around the image centre covering the eyeball's projection (90 % of its radius)."""
    f = focal_px(p)
    r_px = 0.9 * f * p["eyeR"] / np.sqrt(p["camDist"] ** 2 - p["eyeR"] ** 2)
    yy, xx = np.mgrid[0:p["height"], 0:p["width"]]
    return (yy - (p["height"] - 1) / 2) ** 2 + (xx - (p["width"] - 1) / 2) ** 2 < r_px ** 2


def test_side_cam_equals_flipped_virtual():
    p = {**EYE, "camDist": 73.0, "gazeX": 10.0, "gazeY": 5.0}      # default goggle geometry: lens-to-plate 35 mm
    out_v, info_v = render({**p, "camMode": "virtual"}, "t3_virtual")
    out_s, info_s = render({**p, "camMode": "side"}, "t3_side")
    assert info_v["camMode"] == "virtual" and info_s["camMode"] == "side"
    v = imread_gray(out_v / "t3_virtual_lit.png")
    s = imread_gray(out_s / "t3_side_lit.png")
    m = eye_region(p)
    c = ncc(s[m], np.fliplr(v)[m])
    assert c >= 0.95, f"side vs flipped virtual NCC {c:.3f} < 0.95"


def test_side_cam_sees_eye_only_via_mirror():
    """the foam eye cup blocks every direct line from SideCam to the eye: with the mirror's reflectivity at 0 (and
    in the unlit segmentation, which hides the mirror) no eye pixel is visible from SideCam."""
    p = {"width": 720, "height": 540, "camMode": "side", "mirrorReflectivity": 0.0, "leds": FRONT_LED}
    out, info = render(p, "t3_side_nomirror")
    lid, eye = seg_masks(out, "t3_side_nomirror")
    assert eye.sum() == 0, f"{eye.sum()} eye pixels seen directly by SideCam"
    lit = imread_gray(out / "t3_side_nomirror_lit.png")
    assert lit.mean() < 2.0, f"something lit is visible without the mirror (mean {lit.mean():.2f})"


def test_temple_box_blocks_direct_view_wide_angle():
    """the eye cup is an OPEN cushion ring (no front wall); SideCam's direct view of the eye is blocked by the temple
    box: the lens sits in its inner wall inside a barrel. With a wide field of view (70 deg) the eye would be in
    SideCam's direct view; there must be no eye pixels in the side segmentation (the mirror is hidden there)."""
    p = {"width": 720, "height": 540, "camMode": "side", "camFovDeg": 70.0, "mirrorReflectivity": 0.0,
         "leds": FRONT_LED, "writeIllumination": False}
    out, info = render(p, "t3_side_wide")
    lid, eye = seg_masks(out, "t3_side_wide")
    assert eye.sum() == 0, f"{eye.sum()} eye pixels seen directly by SideCam (fov 70)"
    p0 = {**p, "lensBarrelLength": 0.0}                       # control: without the barrel the eye is visible
    out0, _ = render(p0, "t3_side_wide_nobarrel")
    _, eye0 = seg_masks(out0, "t3_side_wide_nobarrel")
    assert eye0.sum() > 1000, "control failed: the eye is not in SideCam's wide view even without the lens barrel"


def test_eye_cup_is_open():
    """no front wall: the eye cup (cushion + frame, blue in the segmentation) covers nothing inside the frame's inner
    opening seen from the virtual camera, so the eye's mirror image and the LEDs' light pass freely."""
    import cv2
    p = {"width": 720, "height": 540, "camFovDeg": 45.0, "writeIllumination": False}
    out, info = render(p, "t3_cup_open")
    seg = cv2.imread(str(out / "t3_cup_open_seg.png"), cv2.IMREAD_COLOR).astype(int)
    blue = (seg[..., 0] > 64) & (seg[..., 0] > 2 * seg[..., 1]) & (seg[..., 0] > 2 * seg[..., 2])
    assert blue.sum() > 1000, "the eye cup is not in the segmentation"
    # inner opening (superellipse, nasal 15 / temporal 20 / half-height 16 mm) at the frame's front (z -20)
    f, D, W, H = focal_px({**p, "camDist": 73.0}), 73.0, p["width"], p["height"]
    a = np.linspace(0, 2 * np.pi, 400)
    hw = np.where(np.cos(a) >= 0, 20.0, 15.0) - 1.5
    x = hw * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / 3.2)
    y = (16.0 - 1.5) * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / 3.2)
    z = -20.0
    poly = np.c_[W / 2 + f * x / (z + D), H / 2 - f * y / (z + D)].astype(np.int32)
    inside = np.zeros((H, W), np.uint8)
    cv2.fillPoly(inside, [poly], 1)
    inside = cv2.erode(inside, np.ones((7, 7), np.uint8)).astype(bool)
    assert blue[inside].sum() == 0, f"{blue[inside].sum()} eye-cup pixels inside the opening (a front wall?)"


# ---------------- Task 4: the parameterized upper lid ----------------

LID = {"lidY0": 2.0, "lidCurv": 0.015, "lidTilt": 0.0, "lidGap": 0.02, "lidThick": 1.5}


def seg_masks(out, name):
    """<name>_seg.png: lid red, eye green (unlit), everything else black."""
    import cv2
    seg = cv2.imread(str(out / f"{name}_seg.png"), cv2.IMREAD_COLOR).astype(int)
    b, g, r = seg[..., 0], seg[..., 1], seg[..., 2]
    return (r > 64) & (r > 2 * g) & (r > 2 * b), (g > 64) & (g > 2 * r) & (g > 2 * b)


def lid_edge_rows(p, info):
    """image row (continuous, row 0 = top) of the lid's lower edge for every image column: the lower of the
    projected inner and outer margin edges (3D polylines exported by the harness, whose y must follow the margin
    curve). NaN where the lid has no margin."""
    f, D, W, H = focal_px(p), p["camDist"], p["width"], p["height"]
    best = np.full(W, np.nan)
    for key in ("lidMarginInner", "lidMarginOuter"):
        P = np.asarray(info[key], float).reshape(-1, 3)
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        ym = p["lidY0"] - p["lidCurv"] * x ** 2 - p["lidTilt"] * x
        assert np.abs(y - ym).max() < 1e-3, f"{key} does not follow the margin curve"
        col = W / 2 + f * x / (z + D)
        row = H / 2 - f * y / (z + D)
        o = np.argsort(col)
        rr = np.interp(np.arange(W) + 0.5, col[o], row[o], left=np.nan, right=np.nan)
        best = np.fmax(best, rr)
    return best


def above_margin(p, info, margin_px=2.0):
    """pixels above the projected lid edge, with 2 px vertical and 1 column horizontal tolerance (where the edge is
    nearly vertical in the image, at the lateral ends of the margin, a sub-pixel shift moves it by several rows)."""
    e = lid_edge_rows(p, info)
    rows = np.fmin(np.fmin(e, np.r_[np.nan, e[:-1]]), np.r_[e[1:], np.nan])
    yy = np.arange(p["height"])[:, None] + 0.5
    return yy < (rows[None, :] - margin_px)


def test_lid_margin_position():
    p = {**EYE, **LID}
    out, info = render(p, "t4_lid")
    lid, eye = seg_masks(out, "t4_lid")
    c = p["width"] // 2
    col = lid[:, c - 1: c + 1].any(axis=1)
    rows = np.nonzero(col)[0]
    assert rows.size > 0, "no lid at the centre column"
    top = rows[0]
    edge = top + np.argmin(col[top:])   # end of the (single) lid run from its top = the lid's lower edge (continuous)
    assert not col[edge:].any(), "lid at the centre column is not one contiguous run"
    expected = lid_edge_rows(p, info)[c]
    assert abs(edge - expected) <= 2.0, f"lid edge at row {edge}, expected {expected:.1f} (+-2 px)"


def test_lid_over_pupil_renders():
    p = {**EYE, **LID, "lidY0": 0.5}        # below the pupil top (pupil radius 2.5 mm)
    out, info = render(p, "t4_lid_low")
    lid, eye = seg_masks(out, "t4_lid_low")
    region = above_margin(p, info) & eye_region({**p, "eyeR": 13.0})
    cover = lid[region].mean()
    assert cover >= 0.99, f"lid covers {100 * cover:.2f} % of its region (need >= 99 %)"
    assert eye[region].sum() == 0, f"{eye[region].sum()} eye pixels show through the lid"


def test_extreme_gaze_no_artifacts():
    for gy in (30.0, -30.0):
        p = {**EYE, **LID, "gazeY": gy}
        name = f"t4_gaze{int(gy):+d}".replace("+", "p").replace("-", "m")
        out, info = render(p, name)
        lid, eye = seg_masks(out, name)
        bad = eye & above_margin(p, info)
        assert bad.sum() == 0, f"gazeY {gy}: {bad.sum()} eye pixels above the margin curve"
        assert lid.sum() > 0


GAZES = [(0.0, 0.0), (25.0, 0.0), (-25.0, 0.0), (0.0, 20.0), (0.0, -20.0)]


def test_lid_rests_on_eye():
    """the lid's inner surface follows the eye surface (sclera or cornea, for the current gaze) at the tear-film
    gap: max gap <= 0.05 mm, never inside the eye. Measured by the harness with physics raycasts against the eye mesh
    (independent of the lid construction), at the lid's vertices and triangle centres."""
    for gx, gy in GAZES:
        p = {**EYE, **LID, "gazeX": gx, "gazeY": gy, "writeIllumination": False, "accum": 1, "measureLidGap": True}
        name = f"t4_rest_{int(gx)}_{int(gy)}".replace("-", "m")
        out, info = render(p, name)
        assert info["lidGapSamples"] > 10000
        assert info["lidGapMax"] <= 0.05, f"gaze ({gx},{gy}): max gap {info['lidGapMax']:.3f} mm"
        assert info["lidGapMin"] >= 0.0, f"gaze ({gx},{gy}): lid inside the eye by {-info['lidGapMin']:.4f} mm"


# ---------------- Task 5: rim LEDs and the iris illumination map ----------------

# The plan said "LEDs below the eye"; that cannot shadow the iris just below the margin: a ray from an iris point
# below the margin to a light below it runs downward, away from the lid (checked: factor 1.000 everywhere). Light
# from ABOVE-FRONT does: rays from points just below the margin graze up into the lip, while rays from the lower
# iris pass in front of it. Two LEDs above the axis, in front of the cornea, inside the eye cup.
LEDS_BAND = [{"name": "LED_high_a", "x": 5.0, "y": 6.0, "z": -21.5, "size": 1.0, "intensity": 300.0},
             {"name": "LED_high_b", "x": 10.0, "y": 6.0, "z": -21.0, "size": 1.0, "intensity": 300.0}]


def shadow_factor_local(out, name):
    from unity_helpers import imread_exr
    w = imread_exr(out / f"{name}_iris_withlid.exr")
    n = imread_exr(out / f"{name}_iris_nolid.exr")
    f = np.full(n.shape, np.nan, np.float32)
    m = n > 0.2 * n.max()
    f[m] = w[m] / n[m]
    return f


def test_shadow_band_below_lid():
    p = {**EYE, **LID, "leds": LEDS_BAND}
    out, info = render(p, "t5_band")
    assert info["illumination"] == "t5_band_iris_withlid.exr / t5_band_iris_nolid.exr"
    f = shadow_factor_local(out, "t5_band")
    edge = lid_edge_rows(p, info)
    c = p["width"] // 2
    e = int(np.ceil(edge[c]))
    band = f[e + 1: e + 16, c - 3: c + 4]                 # ~0.7 mm just below the margin, centre columns
    assert np.nanmin(band) < 0.5, f"no shadow band below the lid (min factor {np.nanmin(band):.3f})"
    lower = f[p["height"] // 2:, :]
    lower = lower[np.isfinite(lower)]
    assert lower.size > 1000
    assert np.percentile(lower, 5) > 0.95, f"lower iris shadowed: 5th percentile {np.percentile(lower, 5):.3f}"


def glints(lit_exr, pc, pr):
    """centres of glints within 3 pupil radii of the pupil centre: peaks of the linear HDR image well above their
    neighbourhood (a glint on bright sclera saturates an 8-bit image but stands out in HDR)."""
    import scipy.ndimage as ndi
    from unity_helpers import imread_exr
    L = imread_exr(lit_exr)
    win = max(21, int(0.8 * pr) | 1)                       # neighbourhood scaled with the image's pupil size
    med = ndi.median_filter(L, size=win)
    pk = (L == ndi.maximum_filter(L, size=max(9, int(0.25 * pr) | 1))) & (L > 3 * np.maximum(med, 1e-4)) & (L > 0.5)
    lab, n = ndi.label(ndi.binary_dilation(pk, iterations=2))
    out = []
    for c in ndi.center_of_mass(pk, lab, range(1, n + 1)):
        if np.hypot(c[0] - pc[0], c[1] - pc[1]) < 3 * pr:
            out.append(c)
    return out


def test_default_leds_glints_at_pupil_height():
    """default rim LEDs (nasal and temporal, eye level): the iris is lit and there are two glints near pupil height,
    one on each side of the pupil centre (as in BN frame 531)."""
    p = {"width": 720, "height": 540, "lidY0": 6.0}       # lid well above the pupil: glints are not hidden
    out, info = render(p, "t5_default_leds")
    img = imread_gray(out / "t5_default_leds_lit.png")
    pc, pd, iw, _ = find_pupil_iris(img)
    pr = pd / 2
    g = glints(out / "t5_default_leds_lit.exr", pc, pr)
    left = [q for q in g if q[1] < pc[1] and abs(q[0] - pc[0]) < 0.4 * pr]
    right = [q for q in g if q[1] > pc[1] and abs(q[0] - pc[0]) < 0.4 * pr]
    assert left and right, f"glints {g} around pupil centre {pc} (r {pr:.1f} px)"
    row = img[int(pc[0]) - 2: int(pc[0]) + 3].mean(axis=0)
    iris = np.r_[row[int(pc[1] - 1.6 * pr): int(pc[1] - 1.2 * pr)], row[int(pc[1] + 1.2 * pr): int(pc[1] + 1.6 * pr)]]
    assert np.median(iris) > 20, f"iris is dark (median {np.median(iris):.1f})"


def test_lens_led_option():
    """optional LED beside the camera lens (off by default; Valentin: the post is most likely the aim/focus linkage).
    Rendered at its mirror image (the hot mirror reflects IR): it adds an on-axis corneal highlight, so the pupil
    centre gets clearly brighter than without it. (Its highlight is broad and dim: the image is ~60 mm away.)"""
    from unity_helpers import imread_exr
    base = {"width": 720, "height": 540, "lidY0": 6.0}
    out0, _ = render(base, "t5_default_leds")
    pc, pd, iw, _ = find_pupil_iris(imread_gray(out0 / "t5_default_leds_lit.png"))
    out, info = render({**base, "ledAtLens": True}, "t5_lens_led")
    r, c, w = int(pc[0]), int(pc[1]), max(3, int(0.15 * pd))
    a = imread_exr(out0 / "t5_default_leds_lit.exr")[r - w: r + w, c - w: c + w].mean()
    b = imread_exr(out / "t5_lens_led_lit.exr")[r - w: r + w, c - w: c + w].mean()
    assert b > a + 0.005 and b > 3 * a, f"pupil centre {a:.4f} -> {b:.4f} with the lens LED"


def test_led_outside_cup_rejected():
    bad = [{"name": "LED_behind", "x": 0.0, "y": 0.0, "z": 30.0, "size": 1.0, "intensity": 300.0}]
    rc, log = render({**EYE, "leds": bad}, "t5_badled", expect_fail=True)
    assert rc != 0
    assert "LED_behind" in log and "outside the eye cup" in log


# ---------------- Task 7: hand-over scene ----------------

def test_saved_scene_exists_and_has_rig():
    from unity_helpers import PROJECT
    scene = PROJECT / "Assets" / "Scenes" / "SMI_Rig.unity"
    assert scene.exists(), f"missing {scene} (run SaveScene.Build)"
    text = scene.read_text(errors="replace")
    for name in ("Eye", "Lid", "HotMirror", "SideCam", "LED_nasal", "LED_temporal"):
        assert f"m_Name: {name}\n" in text.replace("\r\n", "\n"), f"{name} not in the scene"


# ---------------- shadows ON the eye (Valentin 2026-12-20: "no shadow on the eyeball itself") ----------------

SHADOW_LED = [{"name": "LED_front", "x": 0.0, "y": -7.0, "z": -19.5, "size": 1.0, "intensity": 120.0}]
IRIS_PT, SCLERA_PT = (0.0, -2.0, -13.4), (6.0, -6.0, -8.5)       # targets on the cornea (over the iris) / sclera


def _occluder_on_line(target, lash=False, name="occ"):
    """a 2.5 x 2.5 mm occluder half-way between the LED and the target (a lash card: alpha-clipped stripes)."""
    led = np.array([SHADOW_LED[0][k] for k in "xyz"])
    m = (led + np.array(target)) / 2
    return {"name": name, "x": float(m[0]), "y": float(m[1]), "z": float(m[2]), "sx": 2.5, "sy": 2.5, "sz": 0.3,
            "lash": lash}


def _target_px(p, pt):
    f, D = focal_px(p), p["camDist"]
    return int(round(p["height"] / 2 - f * pt[1] / (pt[2] + D))), int(round(p["width"] / 2 + f * pt[0] / (pt[2] + D)))


def _drop(base, occl, p, pt, name0, name1):
    from unity_helpers import imread_exr
    r, c = _target_px(p, pt)
    a = imread_exr(base / f"{name0}_lit.exr")[r - 2: r + 3, c - 2: c + 3].mean()
    b = imread_exr(occl / f"{name1}_lit.exr")[r - 2: r + 3, c - 2: c + 3].mean()
    return a, b


SHADOW_P = {"width": 720, "height": 540, "camDist": 73.0, "camFovDeg": 30.0, "lidY0": 9.0, "leds": SHADOW_LED,
            "writeIllumination": False, "writeSeg": False}


def test_eye_receives_shadows_raytraced():
    """an opaque occluder (and a lash card) between the LED and a point on the iris / the sclera darkens that point
    in the ray-traced render: the eye material (EyeIOR shader) receives shadows."""
    out0, _ = render(SHADOW_P, "sh_base")
    for tgt, nm in ((IRIS_PT, "iris"), (SCLERA_PT, "sclera")):
        for lash in (False, True):
            name = f"sh_{nm}_{'lash' if lash else 'box'}"
            out1, _ = render({**SHADOW_P, "occluders": [_occluder_on_line(tgt, lash)]}, name)
            a, b = _drop(out0, out1, SHADOW_P, tgt, "sh_base", name)
            need = 0.25 if lash else 0.6                        # a lash card is half stripes: a partial shadow
            assert a > 1e-3 and b < (1 - need) * a, f"{name}: {a:.4f} -> {b:.4f} (need a drop of {need:.0%})"


def test_eye_receives_shadows_pathtraced():
    """the same with the path tracer and the geometric eye (refracting cornea, iris disc, sclera)."""
    pt = {**SHADOW_P, "eyeModel": "geometric", "pathTracing": True, "ptSamples": 512, "illumLook": False,
          "emitterRadiance": 30.0, "lidVisible": False}
    out0, _ = render(pt, "shpt_base")
    for tgt, nm in ((IRIS_PT, "iris"), (SCLERA_PT, "sclera")):
        name = f"shpt_{nm}_box"
        out1, _ = render({**pt, "occluders": [_occluder_on_line(tgt)]}, name)
        a, b = _drop(out0, out1, pt, tgt, "shpt_base", name)
        assert a > 1e-4 and b < 0.5 * a, f"{name}: {a:.5f} -> {b:.5f}"
