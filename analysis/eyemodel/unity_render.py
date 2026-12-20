"""Python driver for the Unity HDRP eye rig (Iris Study, Plan 1, Task 6).

render(params, name) writes a RigParams JSON under UNITY_RENDERS/, runs Unity headless
(-batchmode, GPU; never -nographics), and returns the output paths. Renders are cached by a hash of the
params (plus the rig's C# sources): a second call with the same params returns at once.
shadow_factor(withlid, nolid) = the lid's shadow factor on the iris (NaN outside the iris).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

UNITY = Path("C:/Program Files/Unity 6000.5.1f1/Editor/Unity.exe")
PROJECT = Path(__file__).resolve().parents[2] / "unity_eye"
RENDERS = Path("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS")


class ProjectLocked(RuntimeError):
    """The Unity project is open in an Editor (Temp/UnityLockfile is held): batch Unity cannot open it."""


def project_locked(project: Path = PROJECT) -> bool:
    lock = project / "Temp" / "UnityLockfile"
    if not lock.exists():
        return False
    try:
        with open(lock, "a"):
            return False
    except OSError:
        return True


def code_fingerprint(project: Path = PROJECT) -> str:
    h = hashlib.sha1()
    for f in sorted((project / "Assets" / "IrisModel").rglob("*.cs")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:10]


def params_key(params: dict) -> str:
    return hashlib.sha1((json.dumps(params, sort_keys=True) + code_fingerprint()).encode()).hexdigest()[:12]


def _unity_pids_for(project: Path) -> list[int]:
    """PIDs of Unity.exe processes whose command line names this project."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='Unity.exe'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
    key = str(project).replace("\\", "/").lower()
    pids = []
    for line in out.splitlines():
        if "\t" in line:
            pid, cmd = line.split("\t", 1)
            if key in cmd.replace("\\", "/").lower():
                pids.append(int(pid))
    return pids


def _kill_tree(pid: int):
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)


def _log_tail(log: Path, n: int = 4000) -> str:
    return log.read_text(errors="replace")[-n:] if log.exists() else "(no log)"


def render(params: dict, name: str, timeout_s: int = 600, out_root: Path = RENDERS, project: Path = PROJECT) -> dict:
    """Render the rig. Returns {"lit": Path, "iris_withlid": Path, "iris_nolid": Path, "info": dict, "dir": Path}."""
    p = dict(params)
    out = Path(out_root) / f"{name}_{params_key(p)}"
    p.update(outDir=str(out).replace("\\", "/"), name=name)
    res = {"dir": out, "lit": out / f"{name}_lit.png",
           "iris_withlid": out / f"{name}_iris_withlid.exr", "iris_nolid": out / f"{name}_iris_nolid.exr"}
    info_path = out / f"{name}_info.json"
    if info_path.exists():
        res["info"] = json.loads(info_path.read_text())
        return res
    if project_locked(project):
        raise ProjectLocked(f"{project} is open in the Unity Editor; close it to render")
    out.mkdir(parents=True, exist_ok=True)
    pj = out / f"{name}_params.json"
    pj.write_text(json.dumps(p, indent=1))
    log = out / f"{name}.log"
    cmd = [str(UNITY), "-batchmode", "-force-d3d12", "-projectPath", str(project),
           "-executeMethod", "RenderHarness.RenderFromJson", "-params", str(pj), "-quit", "-logFile", str(log)]
    proc = subprocess.Popen(cmd)
    try:
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_tree(proc.pid)
        proc.wait()
        deadline = time.time() + 30          # Unity can leave helper processes on this project: wait them out
        while time.time() < deadline:
            pids = _unity_pids_for(project)
            if not pids:
                break
            for pid in pids:
                _kill_tree(pid)
            time.sleep(1)
        raise TimeoutError(f"Unity render '{name}' exceeded {timeout_s}s and was killed. Log tail:\n{_log_tail(log)}")
    if rc != 0 or not info_path.exists():
        raise RuntimeError(f"Unity render '{name}' failed (exit {rc}). Log tail:\n{_log_tail(log)}")
    res["info"] = json.loads(info_path.read_text())
    return res


def _read_exr(path: Path) -> np.ndarray:
    """linear float image (mean of RGB). Uses the OpenEXR package: the venv's OpenCV has no EXR codec."""
    import OpenEXR
    if not Path(path).exists():
        raise FileNotFoundError(path)
    with OpenEXR.File(str(path)) as f:
        ch = f.channels()
        px = (ch.get("RGBA") or ch.get("RGB"))
        if px is not None:
            img = px.pixels[..., :3].mean(axis=2)
        else:
            img = np.mean([ch[k].pixels for k in ("R", "G", "B") if k in ch], axis=0)
    return np.asarray(img, dtype=np.float32)


def shadow_factor(withlid: Path, nolid: Path, iris_frac: float = 0.2) -> np.ndarray:
    """Lid shadow factor per pixel = iris lit with the lid casting shadows / iris lit without the lid.
    float32, NaN outside the iris (the iris is the only bright surface in the illumination renders)."""
    w = _read_exr(withlid)
    n = _read_exr(nolid)
    mask = n > iris_frac * np.nanmax(n)
    f = np.full(n.shape, np.nan, np.float32)
    f[mask] = w[mask] / n[mask]
    return f
