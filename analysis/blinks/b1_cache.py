"""BLINKS pass 1: one SEQUENTIAL decode of a whole recording (all its 2 GB parts, in order) into an eighth-scale grey cache.

Why a cache: every later step (eye-openness signal, Nystrom et al. 2024 detection, contact sheets) then runs offline; the
Cloner H.264 files are never seeked (cv2 seeking is off by one past ~frame 25000, memory frame-seek-and-detector-warmup).

Per recording (manifest id) writes D:/Komisaruk_Lab/Iris Study/BLINKS/cache/<sub>_<eye>_<rid>/
  q8.npy   uint8 (N + 200, 135, 240), valid rows [:meta['n']]: full 1920x1080 frame, INTER_AREA-averaged 8x8 (1 q8 px = 8 full-frame px)
  t.npy    float64 (N,): presentation time (s) of each frame from the container packets, parts concatenated by the
           manifest's part start (part k time = its own pts + first_frame_k / fps). RIGHT recorders drop frames, so time,
           not frame count, is the clock (memory cloner-recorder-timing).
  meta.json  manifest parts, frame counts decoded vs manifest, fps.
usage: python b1_cache.py <subject> <manifest recording id>
Raw videos are read only."""
import sys, os, json, subprocess, numpy as np
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"
OUT = "D:/Komisaruk_Lab/Iris Study/BLINKS/cache"
H, W = 135, 240


def packet_times(f):
    """video packet pts (s), sorted = display order (no B-frames on either recorder; sorting is harmless if there were)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                        "-of", "csv=p=0", f], capture_output=True, text=True)
    t = np.array([float(x.split(",")[0]) for x in r.stdout.split() if x.strip() and x.split(",")[0] != "N/A"])
    return np.sort(t)


def main(sub, rid):
    M = json.load(open(os.path.join(MAN, sub + ".json")))
    Rec = [R for R in M["recordings"] if R["id"] == rid][0]
    key = "%s_%s_%s" % (sub, Rec["eye"], rid)
    od = os.path.join(OUT, key); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "meta.json")):
        print("done already", key); return
    fps = Rec["fps"]; N = sum(p["frames"] for p in Rec["parts"])
    Q = np.lib.format.open_memmap(os.path.join(od, "q8_partial.npy"), mode="w+", dtype=np.uint8, shape=(N + 200, H, W))
    T = []; n = 0; info = []
    for p in Rec["parts"]:
        f = os.path.join(RAW, sub, p["file"]); tp = packet_times(f)
        pr = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "3", "-i", f, "-map", "0:v:0", "-vf",
                               "scale=%d:%d:flags=area" % (W, H), "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                              stdout=subprocess.PIPE, bufsize=H * W * 64)
        k = 0
        while True:
            b = pr.stdout.read(H * W)
            if len(b) < H * W: break
            Q[n] = np.frombuffer(b, np.uint8).reshape(H, W); n += 1; k += 1
            if k % 20000 == 0: print(key, p["file"], k, flush=True)
        pr.wait()
        tk = tp[:k] - (tp[0] if len(tp) else 0) + p["first_frame"] / fps
        if len(tk) < k: tk = np.r_[tk, tk[-1] + np.arange(1, k - len(tk) + 1) / fps]
        T.append(tk); info.append(dict(file=p["file"], first_frame=p["first_frame"], manifest_frames=p["frames"], decoded=k, packets=int(len(tp))))
        print(key, p["file"], "decoded", k, "manifest", p["frames"], "packets", len(tp), flush=True)
    Q.flush(); del Q
    os.replace(os.path.join(od, "q8_partial.npy"), os.path.join(od, "q8.npy"))   # padded by 200 rows: use Q[:meta n]
    np.save(os.path.join(od, "t.npy"), np.concatenate(T))
    json.dump(dict(subject=sub, eye=Rec["eye"], rid=rid, fps=fps, n=n, parts=info, scale=8), open(os.path.join(od, "meta.json"), "w"), indent=1)
    print("DONE", key, n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
