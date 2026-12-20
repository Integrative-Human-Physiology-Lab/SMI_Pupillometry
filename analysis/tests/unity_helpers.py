"""Shared helpers for the Unity eye-rig integration tests (real HDRP renders, headless, GPU)."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402  (must come after the EXR switch)

UNITY = Path("C:/Program Files/Unity 6000.5.1f1/Editor/Unity.exe")
PROJECT = Path(__file__).resolve().parents[2] / "unity_eye"
OUT = Path("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/tests")


def project_locked() -> bool:
    """True when a Unity Editor holds the project (Temp/UnityLockfile open)."""
    lock = PROJECT / "Temp" / "UnityLockfile"
    if not lock.exists():
        return False
    try:
        with open(lock, "a"):
            return False
    except OSError:
        return True


def skip_if_locked():
    if project_locked():
        pytest.skip("unity_eye is open in the Unity Editor (Temp/UnityLockfile held): close it to run render tests")


def code_fingerprint() -> str:
    """Hash of the rig's C# sources, so cached renders are invalidated when the code changes."""
    h = hashlib.sha1()
    for f in sorted((PROJECT / "Assets" / "IrisModel").rglob("*.cs")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:10]


def run_unity(method: str, extra_args=(), log: Path = None, timeout: int = 1800):
    skip_if_locked()
    log = log or OUT / f"{method.replace('.', '_')}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(UNITY), "-batchmode", "-force-d3d12", "-projectPath", str(PROJECT), "-executeMethod", method,
           *extra_args, "-quit", "-logFile", str(log)]
    rc = subprocess.run(cmd, timeout=timeout).returncode
    return rc, log


def render(params: dict, name: str, expect_fail: bool = False, timeout: int = 1800):
    """Render `params` (RigParams fields) via RenderHarness.RenderFromJson; cached by params + code.
    Returns (outDir, info dict). With expect_fail, returns (returncode, log text) instead."""
    p = dict(params)
    key = hashlib.sha1((json.dumps(p, sort_keys=True) + code_fingerprint()).encode()).hexdigest()[:10]
    out = OUT / f"{name}_{key}"
    p.update(outDir=str(out).replace("\\", "/"), name=name)
    info_path = out / f"{name}_info.json"
    if info_path.exists() and not expect_fail:
        return out, json.loads(info_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    pj = out / f"{name}_params.json"
    pj.write_text(json.dumps(p, indent=1))
    rc, log = run_unity("RenderHarness.RenderFromJson", ["-params", str(pj)], out / f"{name}.log", timeout)
    if expect_fail:
        return rc, log.read_text(errors="replace")
    if rc != 0 or not info_path.exists():
        tail = log.read_text(errors="replace")[-4000:] if log.exists() else "(no log)"
        raise RuntimeError(f"Unity render failed (rc={rc}):\n{tail}")
    return out, json.loads(info_path.read_text())


def imread_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert img is not None, f"cannot read {path}"
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)


def imread_exr(path: Path) -> np.ndarray:
    """linear float image (mean of RGB) from an EXR (OpenEXR bindings: this OpenCV build has no EXR codec)."""
    import OpenEXR
    with OpenEXR.File(str(path)) as f:
        ch = f.channels()
        if "RGBA" in ch or "RGB" in ch:
            px = (ch.get("RGBA") or ch.get("RGB")).pixels
            img = px[..., :3].mean(axis=2)
        else:
            img = np.mean([ch[k].pixels for k in ("R", "G", "B") if k in ch], axis=0)
    return np.asarray(img, dtype=np.float32)
