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
