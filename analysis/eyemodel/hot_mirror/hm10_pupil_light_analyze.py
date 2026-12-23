"""Item 5 analysis of pupil_light.npz: for each Pupil clip, the per-frame peripheral brightness (16x12 grid cells outside the
central eye region: top 2 rows, bottom 2 rows, outer 2 columns), the dark (pupil) fraction, and the largest single-frame step
of the peripheral brightness that coincides with the light ON/OFF (found as the largest dark-fraction change within +-3 s of
the clip's 20 s / 40 s marks; we take the biggest 1-frame jump of the periphery in that window). Converted to linear light
(gamma 0.4, black 6). Writes _scratch/pupil_light_steps.json."""
import numpy as np, json
z = np.load("D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/pupil_light.npz"); meta = json.loads(str(z["meta"]))
lin = lambda e: (np.clip(e - 6, 0, None) / 249) ** 2.5
per = np.zeros((12, 16), bool); per[:2] = per[-2:] = True; per[:, :2] = per[:, -2:] = True
out = {}
for k in meta:
    G = z[k + "__G"]; D = z[k + "__D"]; n = len(D); P = lin(G[:, per]).mean(1); fps = 30.0
    # light-driven pupil change: dark fraction smoothed, its biggest drop (ON) and rise (OFF)
    Ds = np.convolve(D, np.ones(15) / 15, "same"); dD = Ds[30:] - Ds[:-30]
    on = int(np.argmin(dD)) + 15 if len(dD) else 0; off = int(np.argmax(dD)) + 15 if len(dD) else 0
    res = {}
    for nm, c in (("on", on), ("off", off)):
        a, b = max(c - 90, 1), min(c + 30, n - 1)
        j = np.abs(np.diff(P[a - 1:b + 1])); i = int(np.argmax(j)) + a - 1
        base = np.median(np.abs(np.diff(P)))
        res[nm] = dict(frame=c, pupil_change=float(dD[c - 15]) if 0 <= c - 15 < len(dD) else None,
                       max_step_lin_rel=float(j.max() / P[a:b].mean()), median_frame_jump_rel=float(base / P.mean()),
                       step_frame=i)
    res["periph_lin_mean"] = float(P.mean()); res["eye"] = meta[k]["eye"]; res["task"] = meta[k]["task"]
    out[k] = res
    print("%-58s %-5s %-7s pupil dD on %.3f off %.3f | max periph 1-frame step near ON %.2f%% OFF %.2f%% (typical frame jump %.2f%%)" % (
        k[:58], res["eye"], res["task"], res["on"]["pupil_change"] or 0, res["off"]["pupil_change"] or 0,
        100 * res["on"]["max_step_lin_rel"], 100 * res["off"]["max_step_lin_rel"], 100 * res["on"]["median_frame_jump_rel"]))
json.dump(out, open("D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/pupil_light_steps.json", "w"), indent=1)
