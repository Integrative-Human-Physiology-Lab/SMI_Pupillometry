"""Python client for the render server's JOBS (Plan 2, Task 1).

submit(kind, payload) writes ONE job file (the payload plus "kind") into the persistent server's job folder, waits
for <id>.done (the job's result JSON), reports <id>.progress through on_progress(frac, msg), and raises JobFailed
(<id>.error + the server log tail), TimeoutError (the job is asked to cancel via <id>.cancel; the server stays up)
or ProjectLocked (the Editor holds the project). The server is started on demand (unity_render.start_server).
"""
from __future__ import annotations

import json
import time

from . import unity_render as ur
from .unity_render import ProjectLocked  # noqa: F401  (re-exported)


class JobFailed(RuntimeError):
    pass


def _read_json(p, tries=20):
    for _ in range(tries):
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            time.sleep(0.02)
    return None


def start(project=ur.PROJECT, wait_s: float = 900):
    """the server's heartbeat; when another client is starting the server (project locked by a batch Unity of this
    project, no heartbeat yet), wait for it instead of failing. ProjectLocked only for an Editor."""
    t0 = time.time()
    while True:
        try:
            return ur.start_server(project)
        except ProjectLocked:
            if time.time() - t0 > wait_s or not ur._unity_pids_for(project):
                raise
            time.sleep(3.0)


def post(kind: str, payload: dict, name: str | None = None) -> str:
    """write the job file; returns the job id (no waiting)."""
    job = dict(payload)
    job["kind"] = kind
    start()
    return ur._submit(job, name or kind)


def wait(jid: str, timeout_s: float, on_progress=None) -> dict:
    jobs = ur.SERVER_JOBS
    done, err, prog = jobs / f"{jid}.done", jobs / f"{jid}.error", jobs / f"{jid}.progress"
    t0 = time.time(); last_n = -1
    while True:
        if prog.exists() and on_progress is not None:
            p = _read_json(prog)
            if p and p.get("n", 0) != last_n:
                last_n = p.get("n", 0)
                on_progress(float(p.get("frac", 0)), str(p.get("msg", "")))
        if done.exists():
            r = _read_json(done)
            if prog.exists() and on_progress is not None:          # the last progress message, if not yet seen
                p = _read_json(prog)
                if p and p.get("n", 0) != last_n:
                    on_progress(float(p.get("frac", 0)), str(p.get("msg", "")))
            if isinstance(r, dict):
                r.pop("kind", None)
            return r
        if err.exists():
            raise JobFailed(f"job {jid} failed:\n{err.read_text(errors='replace')}\n--- server log tail ---\n"
                            f"{ur._log_tail(ur.SERVER_LOG, 3000)}")
        if time.time() - t0 > timeout_s:
            (jobs / f"{jid}.cancel").write_text("timeout")
            raise TimeoutError(f"job {jid} exceeded {timeout_s}s (cancel requested; the server keeps running)")
        if not ur.server_status():
            time.sleep(2.0)
            if not ur.server_status() and not done.exists() and not err.exists():
                raise JobFailed(f"render server died during job {jid}. Log tail:\n{ur._log_tail(ur.SERVER_LOG)}")
        time.sleep(0.05)


def submit(kind: str, payload: dict, timeout_s: float = 600, on_progress=None) -> dict:
    return wait(post(kind, payload), timeout_s, on_progress)


def submit_many(kind: str, payloads: list[dict], timeout_s: float = 600, on_progress=None) -> list[dict]:
    """all jobs are queued first (the server runs them in order), then awaited in order."""
    ids = [post(kind, p, f"{kind}_{i:04d}") for i, p in enumerate(payloads)]
    return [wait(j, timeout_s, on_progress) for j in ids]
