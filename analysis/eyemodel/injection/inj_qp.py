"""Mean H.264 QP of I and P frames of a video segment (ffmpeg -debug qp), to match the re-encode to the source's
quantisation. The segment must start on a keyframe; frame i is I iff i % gop == 0 (the sources are I/P only, fixed GOP).
usage: python inj_qp.py <video> <start_s> <nframes> <gop>"""
import sys, re, subprocess, numpy as np
def qp_stats(f, ss, n, gop):
    p = subprocess.run(["ffmpeg", "-debug", "qp", "-ss", str(ss), "-i", f, "-frames:v", str(n), "-f", "null", "-"], capture_output=True, text=True, errors="ignore")
    frames = []; vals = None
    for line in p.stderr.splitlines():
        m = re.match(r"\[h264 @ [0-9a-fA-Fx]+\]\s+(\d+) (\d+)\s*$", line)
        if not m: continue
        row, s = int(m.group(1)), m.group(2)
        if row == 0:
            if vals: frames.append(np.mean(vals))
            vals = []
        if vals is not None: vals += [int(s[i:i + 2]) for i in range(0, len(s) - 1, 2)]
    if vals: frames.append(np.mean(vals))
    q = np.array(frames); i = np.arange(len(q)) % int(gop) == 0
    return dict(n=len(q), I=float(q[i].mean()), P=float(q[~i].mean()), P_sd=float(q[~i].std()))
if __name__ == "__main__":
    print(qp_stats(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]))
