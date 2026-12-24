"""frametime.py -- time <-> DECODED-frame index for the RAW videos (2026-12-23, RIGHT_EYE_FIX).

Why: every per-frame cache (calib_*.npz: blink, bright/dark fingerprint, limbus, pupil, eye motion) is indexed by
DECODED frame count (calib_pass.py reads the file sequentially). The analysis scripts select frames by TIME
(ffmpeg -ss = first frame with PTS >= ss) and then converted that time back to an index with round(t * fps).
That is exact only for a gap-free constant-rate stream. The LEFT Cloner (V0215, 30 fps) has no PTS gaps; the
RIGHT recorder (REC, 60 fps) delivers 60.000 images per real second but its clock runs ~69 ppm fast, so its PTS
skips one slot every ~240 s (plus 4-5 slots right after frame 0): round(t * fps) then points 4-16 frames
(67-267 ms) AFTER the frame actually decoded (PUZZLES puzzle 6).

The right mapping: index = number of frames with PTS < t = searchsorted(PTS, t - eps). PTS lists are cached per
file in _cache/pts_<file>_<nframes>.npy (ffprobe packets, sorted; no B-frames in these files, so packet order =
display order after sorting).
"""
import os, subprocess, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = os.path.join(HERE, "_cache")
EPS = 1e-4          # ffmpeg -ss is printed with %.6f; PTS are multiples of 1/fps with 1/90000 or 1/15360 tick rounding
_mem = {}


def pts_list(path, n_expected=None):
    """Sorted video PTS (s, relative to the first frame's PTS = what ffmpeg -ss addresses) of every frame of path."""
    key = os.path.basename(path)
    if key in _mem: return _mem[key]
    san = "".join(c if c.isalnum() else "_" for c in key)
    cf = os.path.join(CACHE, "pts_%s.npy" % san)
    if os.path.exists(cf): p = np.load(cf)
    else:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                              "-of", "csv=p=0", path], capture_output=True, text=True).stdout.split()
        p = np.sort(np.array([float(x.strip(",")) for x in out if x.strip(",") not in ("", "N/A")]))
        os.makedirs(CACHE, exist_ok=True); np.save(cf, p)
    if n_expected is not None and len(p) != n_expected:
        raise RuntimeError("%s: %d PTS but %d frames expected" % (key, len(p), n_expected))
    _mem[key] = p
    return p


def first_index_at(pts, t):
    """Decoded index of the first frame with PTS >= t (the frame ffmpeg -ss t returns first)."""
    return int(np.searchsorted(pts, pts[0] + t - EPS))


def has_gaps(pts, fps):
    """True if the stream is not a gap-free constant-rate grid (then round(t*fps) != decoded index)."""
    d = np.diff(pts) * fps
    return bool(np.any(d > 1.5))
