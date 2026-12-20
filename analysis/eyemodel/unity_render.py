"""Python driver for the Unity HDRP eye rig (Iris Study, Plan 1, Task 6).

render(params, name) renders a RigParams dict headless (-batchmode, GPU; never -nographics) and returns the output
paths. It goes through a persistent render server (Unity starts once; stop_server() frees the project for the
Editor); render(..., one_shot=True) launches Unity for that one render instead. render_many() submits many jobs. Renders are cached by a hash of the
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


RIG_SOURCES = ("*.cs", "*.shadergraph", "*.asset")      # what a render depends on, under Assets/IrisModel


def _rig_files(project: Path = PROJECT):
    root = project / "Assets" / "IrisModel"
    return sorted(f for pat in RIG_SOURCES for f in root.rglob(pat) if "SceneAssets" not in f.parts)


def code_fingerprint(project: Path = PROJECT) -> str:
    """hash of the rig's sources (C#, the eye shader graph, the HDRP settings asset): cached renders are invalidated
    when any of them changes."""
    h = hashlib.sha1()
    for f in _rig_files(project):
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


# ------------------------------------------------------------------------------------------------------------------
# Rendering. By default through a persistent Unity render server (RenderServer.Run): Unity starts once (~1 min),
# then each job costs only its own build + render. one_shot=True keeps the old behaviour (one Unity launch per
# render). While the server runs it holds the project lock: stop_server() before opening the Editor.
# ------------------------------------------------------------------------------------------------------------------

def _project_key(project: Path) -> str:
    """one server folder per Unity project (copies of the project must not share jobs or heartbeats)."""
    norm = str(Path(project).resolve()).replace("\\", "/").lower()
    return f"{Path(project).resolve().parent.name}_{hashlib.sha1(norm.encode()).hexdigest()[:8]}"


SERVER_DIR = RENDERS / "_server" / _project_key(PROJECT)
SERVER_JOBS = SERVER_DIR / "jobs"
HEARTBEAT = SERVER_DIR / "heartbeat.json"
SERVER_LOG = SERVER_DIR / "server.log"
STARTUP_TIMEOUT_S = 900


def _prepare(params: dict, name: str, out_root: Path):
    p = dict(params)
    out = Path(out_root) / f"{name}_{params_key(p)}"
    p.update(outDir=str(out).replace("\\", "/"), name=name)
    res = {"dir": out, "lit": out / f"{name}_lit.png",
           "iris_withlid": out / f"{name}_iris_withlid.exr", "iris_nolid": out / f"{name}_iris_nolid.exr"}
    return p, res, out / f"{name}_info.json"


def _kill_project_unity(project: Path, first_pid: int | None = None):
    if first_pid:
        _kill_tree(first_pid)
    deadline = time.time() + 30          # Unity can leave helper processes on this project: wait them out
    while time.time() < deadline:
        pids = _unity_pids_for(project)
        if not pids:
            return
        for pid in pids:
            _kill_tree(pid)
        time.sleep(1)


def _render_one_shot(p: dict, res: dict, info_path: Path, name: str, timeout_s: int, project: Path) -> dict:
    out = res["dir"]
    pj = out / f"{name}_params.json"
    pj.write_text(json.dumps(p, indent=1))
    log = out / f"{name}.log"
    cmd = [str(UNITY), "-batchmode", "-force-d3d12", "-projectPath", str(project),
           "-executeMethod", "RenderHarness.RenderFromJson", "-params", str(pj), "-quit", "-logFile", str(log)]
    proc = subprocess.Popen(cmd)
    try:
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_project_unity(project, proc.pid)
        proc.wait()
        raise TimeoutError(f"Unity render '{name}' exceeded {timeout_s}s and was killed. Log tail:\n{_log_tail(log)}")
    if rc != 0 or not info_path.exists():
        raise RuntimeError(f"Unity render '{name}' failed (exit {rc}). Log tail:\n{_log_tail(log)}")
    res["info"] = json.loads(info_path.read_text())
    return res


def _pid_alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def server_status() -> dict | None:
    """the server's heartbeat if it is alive (fresh within 5 s, or busy with a job and its process alive)."""
    hb = None
    for _ in range(5):                       # the server may be replacing the file right now
        try:
            hb = json.loads(HEARTBEAT.read_text())
            break
        except (OSError, ValueError):
            time.sleep(0.05)
    if hb is None:
        return None
    if hb.get("state") == "stopped":
        return None
    if str(hb.get("project", "")).lower() != str(PROJECT.resolve()).replace("\\", "/").lower():
        return None                                   # another project's server

    if time.time() - hb.get("time", 0) < 5.0:
        return hb
    if hb.get("busy") and _pid_alive(int(hb.get("pid", 0))):
        return hb
    return None


def _code_newer_than(t: float, project: Path) -> bool:
    return any(f.stat().st_mtime > t for f in _rig_files(project))


def start_server(project: Path = PROJECT, timeout_s: int = STARTUP_TIMEOUT_S) -> dict:
    """start the render server unless one is alive (restarting it when the rig's C# changed since it started)."""
    hb = server_status()
    if hb and _code_newer_than(hb.get("started", 0), project):
        stop_server(project)
        hb = None
    if hb:
        return hb
    if project_locked(project):
        raise ProjectLocked(f"{project} is open in the Unity Editor; close it to render")
    SERVER_JOBS.mkdir(parents=True, exist_ok=True)
    for f in list(SERVER_JOBS.glob("*")):          # stale jobs/results from a previous server of THIS project
        f.unlink(missing_ok=True)
    HEARTBEAT.unlink(missing_ok=True)
    t0 = time.time()
    cmd = [str(UNITY), "-batchmode", "-force-d3d12", "-projectPath", str(project),
           "-executeMethod", "RenderServer.Run", "-serverDir", str(SERVER_DIR).replace("\\", "/"),
           "-logFile", str(SERVER_LOG)]
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(cmd, creationflags=flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, close_fds=True)
    while time.time() - t0 < timeout_s:
        hb = server_status()
        if hb:
            hb["startupSeconds"] = time.time() - t0
            return hb
        if proc.poll() is not None:
            raise RuntimeError(f"render server exited (code {proc.returncode}) during startup. Log tail:\n{_log_tail(SERVER_LOG)}")
        time.sleep(0.5)
    _kill_project_unity(project, proc.pid)
    raise TimeoutError(f"render server did not start within {timeout_s}s. Log tail:\n{_log_tail(SERVER_LOG)}")


def stop_server(project: Path = PROJECT, timeout_s: int = 120) -> bool:
    """stop the render server (a 'stop' job; killed if it does not exit) and wait for the project lock to go.
    Returns True if a server was running."""
    hb = None
    try:
        hb = json.loads(HEARTBEAT.read_text())
    except (OSError, ValueError):
        pass
    pid = int(hb["pid"]) if hb and hb.get("pid") else None
    if not pid or not _pid_alive(pid):
        return False
    _submit({"stop": True}, "zzzz_stop")
    t0 = time.time()
    while time.time() - t0 < timeout_s and _pid_alive(pid):
        time.sleep(0.5)
    if _pid_alive(pid):
        _kill_project_unity(project, pid)
    t0 = time.time()
    while time.time() - t0 < 30 and (project_locked(project) or _unity_pids_for(project)):
        time.sleep(0.5)
    return True


def _submit(job: dict, name: str) -> str:
    SERVER_JOBS.mkdir(parents=True, exist_ok=True)
    jid = f"{time.time_ns()}_{name}"
    tmp = SERVER_JOBS / f"{jid}.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    os.replace(tmp, SERVER_JOBS / f"{jid}.json")         # atomic: the server only picks up *.json
    return jid


def submit_raw(text: str, name: str) -> str:
    """submit a job file with arbitrary text (tests: malformed jobs)."""
    SERVER_JOBS.mkdir(parents=True, exist_ok=True)
    jid = f"{time.time_ns()}_{name}"
    tmp = SERVER_JOBS / f"{jid}.tmp"
    tmp.write_text(text)
    os.replace(tmp, SERVER_JOBS / f"{jid}.json")
    return jid


def wait_job(jid: str, timeout_s: float, project: Path = PROJECT) -> dict:
    """wait for <jid>.done (returns its JSON) or <jid>.error (raises RuntimeError); kills the server on timeout."""
    done, err = SERVER_JOBS / f"{jid}.done", SERVER_JOBS / f"{jid}.error"
    t0 = time.time()
    while True:
        if done.exists():
            return json.loads(done.read_text())
        if err.exists():
            raise RuntimeError(f"render job {jid} failed:\n{err.read_text(errors='replace')}")
        if time.time() - t0 > timeout_s:
            hb = server_status() or {}
            _kill_project_unity(project, int(hb.get("pid", 0)) or None)
            raise TimeoutError(f"render job {jid} exceeded {timeout_s}s; the render server was killed. "
                               f"Log tail:\n{_log_tail(SERVER_LOG)}")
        if not server_status() and not done.exists() and not err.exists():
            time.sleep(1.0)
            if not server_status() and not done.exists() and not err.exists():
                raise RuntimeError(f"render server died during job {jid}. Log tail:\n{_log_tail(SERVER_LOG)}")
        time.sleep(0.05)


def render(params: dict, name: str, timeout_s: int = 600, out_root: Path = RENDERS, project: Path = PROJECT,
           one_shot: bool = False) -> dict:
    """Render the rig. Returns {"lit": Path, "iris_withlid": Path, "iris_nolid": Path, "info": dict, "dir": Path}.
    Cached by params (+ the rig's C# sources). timeout_s bounds the render itself (not the server's startup)."""
    p, res, info_path = _prepare(params, name, out_root)
    if info_path.exists():
        res["info"] = json.loads(info_path.read_text())
        return res
    res["dir"].mkdir(parents=True, exist_ok=True)
    if one_shot:
        if server_status():
            stop_server(project)
        elif project_locked(project):
            raise ProjectLocked(f"{project} is open in the Unity Editor; close it to render")
        return _render_one_shot(p, res, info_path, name, timeout_s, project)
    (res["dir"] / f"{name}_params.json").write_text(json.dumps(p, indent=1))
    for attempt in (1, 2):
        start_server(project)
        try:
            wait_job(_submit(p, name), timeout_s, project)
            break
        except RuntimeError as e:
            # the server can die with the GPU (device hung/removed when several Unity instances share it):
            # restart it and retry the job once; a job's own error (.error) is not retried
            if attempt == 2 or "render server died" not in str(e):
                raise
    if not info_path.exists():
        raise RuntimeError(f"render job '{name}' reported done but wrote no {info_path.name}")
    res["info"] = json.loads(info_path.read_text())
    return res


def run_job(kind: str, params: dict, name: str = None, timeout_s: int = 1800, project: Path = PROJECT) -> dict:
    """run a server job of the given kind (C# IIrisJob) and return its result JSON."""
    start_server(project)
    jid = _submit({"kind": kind, **params}, name or kind)
    return wait_job(jid, timeout_s, project)


def render_many(jobs, timeout_s: int = 600, out_root: Path = RENDERS, project: Path = PROJECT) -> list[dict]:
    """Render many (params, name) pairs through the server: all are submitted, then awaited in order."""
    prepared, pending = [], []
    for params, name in jobs:
        p, res, info_path = _prepare(params, name, out_root)
        prepared.append((res, info_path))
        if not info_path.exists():
            res["dir"].mkdir(parents=True, exist_ok=True)
            pending.append((p, name))
    if pending:
        start_server(project)
        ids = [_submit(p, name) for p, name in pending]
        for jid in ids:
            wait_job(jid, timeout_s, project)
    out = []
    for res, info_path in prepared:
        res["info"] = json.loads(info_path.read_text())
        out.append(res)
    return out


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
