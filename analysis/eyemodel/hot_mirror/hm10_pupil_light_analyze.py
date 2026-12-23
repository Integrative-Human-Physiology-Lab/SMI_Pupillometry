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

# ---- sustained level test: periphery median during the light (ON+1 s .. OFF-1 s) vs before (ON-6 .. ON-1 s) and after
# (OFF+1 .. OFF+6 s). A leak raises the level for the whole stimulus; blinks are transients and drop out of the medians.
print("\nsustained periphery level during light vs rest (linear, relative)")
sus = {}
for k in meta:
    G = z[k + "__G"]; D = z[k + "__D"]; P = lin(G[:, per]).mean(1); n = len(P); on, off = out[k]["on"]["frame"], out[k]["off"]["frame"]
    if not (60 < on < off - 90 < n - 90): print("%-58s skipped (on %d off %d)" % (k[:58], on, off)); continue
    pre = np.median(P[max(on - 180, 0):on - 30]); dur = np.median(P[on + 30:off - 30]); post = np.median(P[off + 30:min(off + 180, n)])
    rest = 0.5 * (pre + post); sus[k] = dict(pre=float(pre), during=float(dur), post=float(post), rel=float(dur / rest - 1), drift=float(post / pre - 1))
    print("%-58s %-5s %-8s during/rest - 1 = %+6.2f %%   (post/pre - 1 = %+6.2f %%)" % (k[:58], meta[k]["eye"], meta[k]["task"], 100 * sus[k]["rel"], 100 * sus[k]["drift"]))
json.dump(sus, open("D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/pupil_light_sustained.json", "w"), indent=1)
r = np.array([v["rel"] for v in sus.values()]); d = np.array([abs(v["drift"]) for v in sus.values()])
print("all clips: median %+.2f %%, IQR %.2f..%.2f %%, |rest drift| median %.2f %%" % (100 * np.median(r), 100 * np.percentile(r, 25), 100 * np.percentile(r, 75), 100 * np.median(d)))

# ---- same test with the protocol times (clip json: stim_on/off_clip_s, default 20 / 40 s; fps = frames / clip duration);
# the pupil response must confirm the light: dark fraction during vs rest must drop.
print("\nprotocol-timed test")
sus2 = {}
for k in meta:
    G = z[k + "__G"]; D = z[k + "__D"]; P = lin(G[:, per]).mean(1); n = len(P); mt = meta[k]
    fps = n / (mt["video_end_s"] - mt["video_start_s"]); on = int((mt.get("stim_on_clip_s") or 20.0) * fps); off = int((mt.get("stim_off_clip_s") or 40.0) * fps)
    w = int(fps)
    if off + 6 * w > n: off = min(off, n - 6 * w)
    seg = lambda a, b: slice(max(a, 0), min(b, n))
    pre, dur, post = (np.median(P[seg(on - 6 * w, on - w)]), np.median(P[seg(on + w, off - w)]), np.median(P[seg(off + w, off + 6 * w)]))
    dpre, ddur, dpost = (np.median(D[seg(on - 6 * w, on - w)]), np.median(D[seg(on + 3 * w, off - w)]), np.median(D[seg(off + 3 * w, off + 8 * w)]))
    sus2[k] = dict(rel=float(dur / (0.5 * (pre + post)) - 1), drift=float(post / pre - 1), pupil_rel=float(ddur / (0.5 * (dpre + dpost)) - 1), fps=fps)
    print("%-58s %-5s %-8s light/rest-1 %+6.2f %% (post/pre-1 %+6.2f %%) | pupil dark area light/rest-1 %+6.1f %%" % (k[:58], mt["eye"], mt["task"], 100 * sus2[k]["rel"], 100 * sus2[k]["drift"], 100 * sus2[k]["pupil_rel"]))
json.dump(sus2, open("D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/pupil_light_protocol.json", "w"), indent=1)
ok = [v for v in sus2.values() if v["pupil_rel"] < -0.15]
r = np.array([v["rel"] for v in ok]); dd = np.array([abs(v["drift"]) for v in ok])
print("clips with a pupil response (dark area -15 %% or more): %d; periphery light/rest-1 median %+.2f %%, IQR %+.2f..%+.2f %%, max |.| %.2f %%; |post/pre drift| median %.2f %%" % (len(ok), 100 * np.median(r), 100 * np.percentile(r, 25), 100 * np.percentile(r, 75), 100 * np.abs(r).max(), 100 * np.median(dd)))
