"""Upper lid from the SAM visible-eye masks (our own pipeline output, every frame, scale 0.176) for the BN L Scratch
frames: clip frame i -> video_time = clip video_start_s + i / fps; upper boundary per mask column -> picture px
(X = crop_x0 + col / scale - 235, Y = row / scale), quadratic fit. Compared per column with the step-A automatic lid and
with every GUI lid tracing present (GUI_RECORDS, read only): mean / max |dy| over the common columns. Writes a table
+ a sheet. usage: sam_lids.py frames_dir sam.npz gui_record_dir out_prefix"""
import sys, glob, os, json, numpy as np, cv2
d, samf, gui, pre = sys.argv[1:5]
CLIP = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.json"; t0 = json.load(open(CLIP))["video_start_s"]; fps = json.load(open(CLIP))["fps"]
Z = np.load(samf, allow_pickle=False); vt = Z["video_time"]; h, w = Z["mask_shape"]; sc = float(Z["scale"]); cx0 = float(Z["crop_x0"])
refs = {}
for f in glob.glob(os.path.join(gui, "lidref_f*.npz")):
    z = np.load(f, allow_pickle=False); refs[int(z["frame"])] = np.array(z["pts"], float)
def sam_lid(i):
    t = t0 + i / fps; k = int(np.argmin(np.abs(vt - t)))
    if abs(vt[k] - t) > 0.02 or k >= len(Z["eye_mask"]): return None, None
    e = np.unpackbits(Z["eye_mask"][k])[:h * w].reshape(h, w).astype(bool)
    if e.sum() < 30: return "closed", None
    cols = np.where(e.any(0))[0]; top = np.argmax(e[:, cols], 0); X = cx0 + cols / sc - 235; Y = top / sc
    if len(X) < 8: return "closed", None
    return np.polyfit(X, Y, 2), (X, Y)
I = json.load(open(d + "/index.json")); rows = ["| frame | phase | step-A lid src | SAM vs auto mean/max |dy| (px) | SAM vs GUI mean/max (px) | auto vs GUI mean/max (px) |", "|---|---|---|---|---|---|"]
res = []
for f in I["frames"]:
    i = f["frame"]
    try: a = np.load(f"{d}/f{i:05d}.npz", allow_pickle=False)
    except FileNotFoundError: continue
    c, pts = sam_lid(i); auto = a["lid"]
    if c is None or isinstance(c, str): res.append((i, f["phase"], str(a["lid_src"]), c)); continue
    X = pts[0]; m = (X > X.min() + 20) & (X < X.max() - 20)
    d_sa = np.abs(np.polyval(c, X[m]) - np.polyval(auto, X[m])) if np.all(np.isfinite(auto)) else np.array([np.nan])
    sg = ag = "-"
    if i in refs:
        P = refs[i]; xr = np.linspace(P[:, 0].min(), P[:, 0].max(), 40); yr = np.interp(xr, *P[np.argsort(P[:, 0])].T)
        sg = f"{np.abs(np.polyval(c, xr) - yr).mean():.1f} / {np.abs(np.polyval(c, xr) - yr).max():.1f}"; ag = f"{np.abs(np.polyval(auto, xr) - yr).mean():.1f} / {np.abs(np.polyval(auto, xr) - yr).max():.1f}" if np.all(np.isfinite(auto)) else "-"
    rows.append(f"| {i} | {f['phase']} | {a['lid_src']} | {np.nanmean(d_sa):.1f} / {np.nanmax(d_sa):.1f} | {sg} | {ag} |")
    np.save(f"{d}/f{i:05d}_samlid.npy", c)
for r in res: rows.append(f"| {r[0]} | {r[1]} | {r[2]} | SAM: {r[3] or 'no frame'} | - | - |")
open(pre + ".md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows[:12])); print("GUI refs:", sorted(refs))
