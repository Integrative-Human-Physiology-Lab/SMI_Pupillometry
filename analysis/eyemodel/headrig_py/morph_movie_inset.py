"""Composite a polar r(phi) inset (measured margin profile driving the morph) onto the iris-morph movie frames and encode
MP4. Inset: the profile's deviation from its mean x gain around a reference circle (Eye-frame angle drawn in IMAGE
orientation of the SMI picture: subject's left = image left), time from stimulus onset, stimulus on/off bar.
usage: morph_movie_inset.py <frames dir> <prf> <gain> <title> <out.mp4>   (gain must be 1 = measured; > 1 is labelled EXAGGERATED, not physical)"""
import sys, os, struct, numpy as np, cv2, subprocess
fd, prf, gain, title, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
b = open(prf, "rb").read(); assert b[:4] == b"PRF1"; nF, nA = struct.unpack_from("<2i", b, 4); off = struct.unpack_from("<f", b, 12)[0]
t = np.frombuffer(b, "<f4", nF, 16); R = np.frombuffer(b, "<f4", nF * nA, 16 + 4 * nF).reshape(nF, nA)
times = [float(l) for l in open(os.path.join(fd, "frame_drive.txt")) if l.strip()]
frames = sorted(f for f in os.listdir(fd) if f.endswith(".png")); od = os.path.join(fd, "_inset"); os.makedirs(od, exist_ok=True)
phi = np.radians(np.arange(nA))
for k, f in enumerate(frames):
    im = cv2.imread(os.path.join(fd, f)); H, W = im.shape[:2]; tt = times[min(k, len(times) - 1)]
    i = int(np.clip(np.searchsorted(t, tt), 1, nF - 1)); w = (tt - t[i - 1]) / max(1e-6, t[i] - t[i - 1]); r = (1 - w) * R[i - 1] + w * R[i]
    m = r.mean(); rr = 1 + gain * (r - m) / m
    S = 230; pan = np.full((S, S, 3), 20, np.uint8); c = S // 2; base = 70
    cv2.circle(pan, (c, c), base, (90, 90, 90), 1)
    # Eye-frame phi: x = subject's left -> image LEFT in the SMI picture (mirrored video), y up -> image up
    xs = c - base * rr * np.cos(phi); ys = c - base * rr * np.sin(phi)
    cv2.polylines(pan, [np.c_[xs, ys].astype(np.int32)], True, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(pan, "r(phi), measured (x1)" if gain == 1 else f"EXAGGERATED x{gain:g} - not physical", (6, 16), 0, .45, (255, 255, 255) if gain == 1 else (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(pan, f"t {tt:+.1f} s  mean r {m:.2f} mm", (6, S - 26), 0, .45, (255, 255, 255), 1, cv2.LINE_AA)
    on = 0 <= tt <= (off if off > 0 else 1e9); cv2.putText(pan, "STIMULUS ON" if on else "stimulus off", (6, S - 8), 0, .45, (0, 0, 255) if on else (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(pan, "T", (4, c + 4), 0, .4, (200, 200, 200), 1); cv2.putText(pan, "N", (S - 14, c + 4), 0, .4, (200, 200, 200), 1)
    im[10:10 + S, W - S - 10:W - 10] = pan
    cv2.putText(im, title, (12, 28), 0, .7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(od, f), im)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(od, "f%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out], check=True)
print("ok", out)
