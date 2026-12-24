"""Check queue frames against the calibration pass's per-frame fingerprint (quarter-scale eye-ROI mean + dark fraction,
the same check as rightfix/rf01). For each chosen item: decode clip frames frame-150 .. frame+150 from the TASK CLIP
(sequential decode, the image the GUI shows), fingerprint them, and compare with the source recording's calibration
cache at the item's raw_index. Reports the error at the queue's frame, at frame_v1, and the best-matching clip frame.
usage: python verify_queue_frames.py <queue.json> <id> [<id> ...]"""
import os, sys, json, glob, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); A = os.path.dirname(HERE); sys.path.insert(0, A); sys.path.insert(0, HERE)
import calib_pass as cp, clipframe as cf
san = lambda s: "".join(c if c.isalnum() else "_" for c in s)
Q = json.load(open(sys.argv[1]))["items"]; byid = {str(d["id"]): d for d in Q}; H = 150
for i in sys.argv[2:]:
    it = byid[i]; c = it["clip"]; j = json.load(open(c[:-4] + ".json"))
    R = cf.recording(j["subject"], j["eye"], j["recording"])
    src = cf.clip_source(c[:-4] + ".json", cf.clip_nframes(c))
    part = [s for s in src if s[2] <= it["raw_index"] < s[2] + s[4]][0][0]
    z = np.load(glob.glob(A + "/_cache/calib_" + san(part) + "_*.npz")[0]); br, dk = z["bright"], z["dark"]
    W, Hh = [int(v) for v in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                             "-of", "csv=p=0", c], capture_output=True, text=True).stdout.strip().split(",")[:2]]
    k0 = max(0, it["frame"] - H)
    pr = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", "select=between(n\\,%d\\,%d)" % (k0, it["frame"] + H), "-vsync", "0",
                         "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    F = np.frombuffer(pr, np.uint8).reshape(-1, Hh, W); FB, FD = [], []
    for g in F:
        r = cp._roi(cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)); FB.append(r.mean()); FD.append((r < cp.DARK_T).mean())
    FB, FD = np.array(FB), np.array(FD); kk = k0 + np.arange(len(FB))
    # error of clip frame k against the cache frame raw_index + (k - frame), averaged over the +-150-frame neighbourhood (both indices are decoded counts)
    def err(shift):   # shift = clip frame - queue frame assumed to be the record frame
        e = []
        for q in range(-H, H + 1):
            k = it["frame"] + shift + q; r = it["raw_index"] + q
            if k0 <= k < k0 + len(FB) and 0 <= r < len(br): e.append(abs(FB[k - k0] - br[r]) + 50 * abs(FD[k - k0] - dk[r]))
        return float(np.mean(e))
    errs = {d: err(d) for d in range(-12, 13)}; best = min(errs, key=errs.get)
    single = lambda k: float(abs(FB[k - k0] - br[it["raw_index"]]) + 50 * abs(FD[k - k0] - dk[it["raw_index"]]))
    print("id %s %s %s %s  queue frame %d (v1 %d)  raw %d | single-frame err: queue %.3f  v1 %.3f | 301-frame err: queue %.3f  v1 %.3f"
          "  best shift %+d (%.3f)" % (i, it["subject"], it["eye"], it["task"], it["frame"], it.get("frame_v1", it["frame"]), it["raw_index"],
                                      single(it["frame"]), single(it.get("frame_v1", it["frame"])), errs[0], errs[it.get("frame_v1", it["frame"]) - it["frame"]], best, errs[best]))

# ---- direct pixel check: decode the RAW frame raw_index itself (ffmpeg -ss at its own PTS = frametime's definition of a
# decoded index) and find which clip frame (queue frame -12 .. +12) is that image: mean abs grey difference after a
# 5x5 blur (codec noise), whole frame. 0 = the queue frame IS the record's image.
print("pixel check (raw frame raw_index vs clip frames queue frame + d):")
import frametime as ft
for i in sys.argv[2:]:
    it = byid[i]; c = it["clip"]; j = json.load(open(c[:-4] + ".json")); src = cf.clip_source(c[:-4] + ".json", cf.clip_nframes(c))
    part = [s for s in src if s[2] <= it["raw_index"] < s[2] + s[4]][0][0]; rawf = os.path.join(cf.RAW, j["subject"], part)
    pts = ft.pts_list(rawf); T = pts[it["raw_index"]] - pts[0]
    assert ft.first_index_at(pts, float("%.6f" % T)) == it["raw_index"]
    W, Hh = [int(v) for v in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                             "-of", "csv=p=0", rawf], capture_output=True, text=True).stdout.strip().split(",")[:2]]
    g = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.6f" % T, "-i", rawf, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                                     capture_output=True).stdout, np.uint8).reshape(Hh, W).astype(np.float32)
    k0 = max(0, it["frame"] - 12)
    F = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", "select=between(n\\,%d\\,%d)" % (k0, it["frame"] + 12), "-vsync", "0",
                                      "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout, np.uint8).reshape(-1, Hh, W)
    gb = cv2.GaussianBlur(g, (5, 5), 0)
    D = {k0 + q - it["frame"]: float(np.mean(np.abs(cv2.GaussianBlur(F[q].astype(np.float32), (5, 5), 0) - gb))) for q in range(len(F))}
    best = min(D, key=D.get); dv1 = it.get("frame_v1", it["frame"]) - it["frame"]
    print("id %s %s %s: best d %+d (MAD %.2f) | queue frame MAD %.2f | v1 frame (d %+d) MAD %.2f | 2nd best %.2f" % (
        i, it["subject"], it["task"], best, D[best], D[0], dv1, D[dv1], sorted(D.values())[1]))
