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

EYE = {"width": 720, "height": 540, "camDist": 60.0, "camFovDeg": 30.0, "eyeR": 12.0, "pupilR": 2.5}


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
    thr = 0.5 * (iris_level + sclera_level)
    left = x0 - 1
    while left > 0 and row[left] < thr:
        left -= 1
    right = x1 + 1
    while right < w - 1 and row[right] < thr:
        right += 1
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
    p = {**EYE, "gazeX": 10.0, "gazeY": 5.0}
    out_v, info_v = render({**p, "camMode": "virtual"}, "t3_virtual")
    out_s, info_s = render({**p, "camMode": "side"}, "t3_side")
    assert info_v["camMode"] == "virtual" and info_s["camMode"] == "side"
    v = imread_gray(out_v / "t3_virtual_lit.png")
    s = imread_gray(out_s / "t3_side_lit.png")
    m = eye_region(p)
    c = ncc(s[m], np.fliplr(v)[m])
    assert c >= 0.95, f"side vs flipped virtual NCC {c:.3f} < 0.95"
