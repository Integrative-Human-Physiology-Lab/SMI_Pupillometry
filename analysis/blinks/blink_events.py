"""blink_events.py -- read the NEW blink detector's events (BLINKS/<subject>_<eye>_blinks.json, Nystrom 2024 method)
for one video the GUI has open, in that video's own frame index.

Why (DIAMONDS.md, 2026-12-24): BLINKS/RESULTS.md found the calib_pass blinks the GUI timeline shows were substantially
wrong (19 % of excluded frames open eye, 61 % of blink-event frames kept) and listed the GUI as a consumer that "could
load the new <subject>_<eye>_blinks.json instead". This is that loader; the GUI keeps calib_pass as the default.

Frame convention. The json's start_f / end_f are GLOBAL decoded frame indices (sequential decode, the recording's parts
concatenated; part k starts at parts[k]['first_frame']). The GUI's calibration caches are indexed by the decoded frame
within one part, and task clips map to (part, first part frame) through _clipSource (PTS-aware since 7ca47cb), so

    clip frame = global frame - (part first_frame + first part frame of the clip piece) + first clip frame of the piece

Kinds: full -> 2, long (> 1 s closure) -> 2, partial -> 1 (the GUI's 2 = full / 1 = partial labels).
"""
import json
import os

import numpy as np

BLINKS_DIR = "D:/Komisaruk_Lab/Iris Study/BLINKS"
KIND = {"full": 2, "long": 2, "partial": 1}
_CACHE = {}


def _load(path):
    st = os.stat(path)
    key = (path, st.st_mtime, st.st_size)
    if key not in _CACHE:
        with open(path) as fh:
            d = json.load(fh)
        for r in d.get("recordings", []):
            r.pop("per_frame", None)            # large per-frame arrays: not needed for the events
        _CACHE.clear()
        _CACHE[key] = d
    return _CACHE[key]


def find_part(part_path, blinks_dir=BLINKS_DIR, subject=None):
    """(blinks json path, recording dict, part dict) for a raw Cloner/REC part file, or None.
    The subject is the RAW/<subject>/ folder name unless given; both eyes' files are searched by part file name."""
    base = os.path.basename(part_path)
    subject = subject or os.path.basename(os.path.dirname(part_path))
    for eye in ("LEFT", "RIGHT"):
        jp = os.path.join(blinks_dir, "%s_%s_blinks.json" % (subject, eye))
        if not os.path.exists(jp):
            continue
        d = _load(jp)
        for r in d["recordings"]:
            for part in r["parts"]:
                if part["file"] == base:
                    return jp, r, part
    return None


def events_for_pieces(pieces, n_frames, blinks_dir=BLINKS_DIR, subject=None):
    """Blink events of the new detector in the open video's frame index.

    pieces: [(raw part path, raw part frames, first raw frame in the part, first video frame, n frames)] -- the GUI's
    _clipSource() list for a task clip, or [(path, n, 0, 0, n)] for a raw part opened directly.
    Returns (events int array (k, 3) of (start, end, kind) inclusive, info dict) or (None, reason) if no piece is covered.
    """
    out = []
    found = []
    for raw, _nraw, a, k, L in pieces:
        hit = find_part(raw, blinks_dir, subject)
        if hit is None:
            continue
        jp, rec, part = hit
        g0 = int(part["first_frame"]) + int(a)          # global frame of this piece's first frame
        found.append((os.path.basename(jp), rec["rid"]))
        for ev in rec["events"]:
            s, e = int(ev["start_f"]) - g0, int(ev["end_f"]) - g0
            if e < 0 or s > L - 1:
                continue
            out.append((max(0, s) + k, min(L - 1, e) + k, KIND.get(ev["kind"], 1)))
    if not found:
        return None, "no BLINKS file covers %s" % ", ".join(os.path.basename(p[0]) for p in pieces)
    ev = np.array(sorted(out), int).reshape(-1, 3)
    ev[:, 0] = np.clip(ev[:, 0], 0, n_frames - 1)
    ev[:, 1] = np.clip(ev[:, 1], 0, n_frames - 1)
    return ev, dict(files=sorted(set(found)), n_events=len(ev))
