"""Puzzle 7 morph: one representative raw LEFT-eye frame per session for drawing the outlines on.
Choice: in the session's FINALFIX rest windows (on-16..on-1), the frame with the most valid profile angles, among frames whose pupil
size is within 3 % of the session's median rest size. Decoded exactly like pz07_collect (s90's ffmpeg call: -ss window start, select
every STEP-th frame, -vsync 0; frame k = FINALFIX frame k), sequential read, RAW read-only.
Saved with the frame's FINALFIX profile R(theta), centre C, and the chan limbus (limb_cal and the registered outline).
usage: python -I pz07_morph_frame.py <sub> [cond k] -> PUZZLES/P7_MORPH/frame_<sub>.npz"""
import sys, os, json, glob, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pz07_limbreg import register
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX"; P7 = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p7/"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/P7_MORPH/"
LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']
def onset(b): return b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
def pick(sub):
    W = np.load(os.path.join(FF, "FINALFIX_LEFT", "gradient_gated", sub + "_windows.npy"), allow_pickle=True).item(); CH = np.load(P7 + "chan_%s_LEFT.npy" % sub, allow_pickle=True).item()
    cand = []
    for c, v in W.items():
        if c not in LABELS or c not in CH: continue
        on = onset(v['block']); n = min(len(v['x']), len(CH[c]['x'])); w = (v['x'][:n] >= on - 16) & (v['x'][:n] < on - 1)
        nv = np.isfinite(v['R'][:n]).sum(1); size = np.nanmean(np.where(nv[:, None] >= 180, v['R'][:n], np.nan), 1)
        for k in np.where(w & (nv >= 180) & np.isfinite(CH[c]['limb_cal'][:n, 0]))[0]: cand.append((c, int(k), int(nv[k]), float(size[k])))
    med = np.median([s for *_, s in cand]); cand = [x for x in cand if abs(x[3] / med - 1) < 0.03]
    return max(cand, key=lambda x: x[2])[:2]
def decode(sub, cond, k):
    M = json.load(open(os.path.join(MAN, sub + ".json"))); W = np.load(os.path.join(FF, "FINALFIX_LEFT", "gradient_gated", sub + "_windows.npy"), allow_pickle=True).item()
    for Rr in M['recordings']:
        if Rr['eye'] != 'LEFT': continue
        fps = Rr['fps']; STEP = int(round(fps / 5))
        for b in Rr['blocks']:
            if b['name'] != cond or not b['on_video'] or b['label_frame'] != W[cond]['block']['label_frame']: continue
            on = onset(b); x0, x1 = on - 16, on - 1; v0, v1 = b['label_frame'] / fps + (x0 - b['label_s']), b['label_frame'] / fps + (x1 - b['label_s']); i = 0
            for p in Rr['parts']:
                a, e = max(v0, p['first_frame'] / fps), min(v1, (p['first_frame'] + p['frames']) / fps)
                if e <= a: continue
                f = os.path.join(RAW, sub, p['file'])
                Wd = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", f], capture_output=True, text=True).stdout.split()[0])
                pr = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", "%.6f" % (a - p['first_frame'] / fps), "-t", "%.6f" % (e - a), "-i", f, "-vf", "select=not(mod(n\\,%d))" % STEP,
                                       "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
                while True:
                    buf = pr.stdout.read(Wd * 1080)
                    if len(buf) < Wd * 1080: break
                    if i == k: G = np.frombuffer(buf, np.uint8).reshape(1080, Wd).copy(); pr.kill(); pr.wait(); return G, a + 0 * fps
                    i += 1
                pr.wait()
    raise RuntimeError("frame not found")
if __name__ == "__main__":
    sub = sys.argv[1]; cond, k = (sys.argv[2], int(sys.argv[3])) if len(sys.argv) > 3 else pick(sub)
    G, _ = decode(sub, cond, k)
    W = np.load(os.path.join(FF, "FINALFIX_LEFT", "gradient_gated", sub + "_windows.npy"), allow_pickle=True).item(); CH = np.load(P7 + "chan_%s_LEFT.npy" % sub, allow_pickle=True).item()
    L = register(CH[cond]['sect'], CH[cond]['R0'])[0]
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(OUT + "frame_%s.npz" % sub, G=G, R=W[cond]['R'][k], C=W[cond]['C'][k], x=W[cond]['x'][k], cond=cond, k=k, limb_cal=CH[cond]['limb_cal'][k], limb_reg=L[k], R0=CH[cond]['R0'])
    print(sub, cond, k, "x %.2f" % W[cond]['x'][k], "C", W[cond]['C'][k], "valid angles", int(np.isfinite(W[cond]['R'][k]).sum()), "limb_cal", CH[cond]['limb_cal'][k])
