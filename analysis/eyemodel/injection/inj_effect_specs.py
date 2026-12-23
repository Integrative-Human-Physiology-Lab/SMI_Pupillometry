"""INJECTION step 3: specs for the effect-level runs. Condition L Pupil (record onset effect ~0 in both eyes), every
subject-eye with the block on video. Timing per subject from the RECORD (FINALFIX gradient_gated): t0 = the pupil's own
response onset exactly as the onset model finds it (s66/s82 trial(): 3 samples beyond max(3 SD, 1 %) of rest, searched
on-3..on+8 s); fallback on + 0.5 s if no response is detected (flagged).
Configs (all re-encoded with x264 at the source's settings; window = [start, end, ramp] in LabChart s, raised-cosine ramps):
  E_zero                          nothing injected (the re-encode null)
  On_sec90_{0p5,1,2,4,8}          0.5 / 1 / 2 (/ 4 / 8: to calibrate the RMS-type onset measure) px sector pull, centre 90 deg (image-down), FWHM 45 deg, t0 .. t0+2 s, ramp 0.2 s
  Sh_sec90_2                      the same 2 px pull at a SHUFFLED time (random, >= 3 s before t0 or >= 5 s after it)
  St_sec135_{0p5,1,2}             sustained sector pull at 135 deg during the stimulus window on .. on+7 s, ramp 0.3 s
  St_scale_2, St_trans0_2         negative controls in the stimulus window
usage: python inj_effect_specs.py"""
import os, json, glob, numpy as np
I = "D:/Komisaruk_Lab/Iris Study/INJECTION"; FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX"; COND = "L Pupil"
def t0_of(v):
    x, R, Cc = v['x'], v['R'], v['C']; b = v['block']; on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
    ok = (np.isfinite(R).sum(1) > 90) & np.isfinite(Cc[:, 0]); x = x[ok]; R = R[ok]
    if len(x) < 40: return None, on
    r = np.nanmean(R, 1); rest = (x >= on - 15) & (x < on - 4)
    if rest.sum() < 20: return None, on
    mu, sd = r[rest].mean(), r[rest].std(); band = max(3 * sd, 0.01 * mu); late = (x >= on + 2) & (x < on + 12)
    sgn = np.sign(np.nanmean(r[late]) - mu) if late.any() else 0
    if sgn == 0: return None, on
    out = (sgn * (r - mu) > band)
    for i in np.where((x >= on - 3) & (x < on + 8))[0]:
        if i + 2 < len(x) and out[i] and out[i + 1] and out[i + 2]: return x[i], on
    return None, on
os.makedirs(I + "/specs", exist_ok=True); summary = []
for eye in ("LEFT", "RIGHT"):
    for f in sorted(glob.glob(FF + "/FINALFIX_%s/gradient_gated/*_windows.npy" % eye)):
        sub = os.path.basename(f).split("_windows")[0]; W = np.load(f, allow_pickle=True).item()
        if COND not in W: continue
        v = W[COND]; t0, on = t0_of(v); flag = t0 is None
        if flag: t0 = on + 0.5
        rng = np.random.default_rng(abs(hash(sub + eye)) % 2 ** 32 if False else (sum(map(ord, sub + eye)) * 7919))
        x = v['x']; cand = np.arange(x[0] + 2, x[-1] - 3, 0.1); cand = cand[(cand <= t0 - 3) | (cand >= t0 + 5)]
        ts = float(rng.choice(cand))
        W_on = {COND: [float(t0), float(t0) + 2.0, 0.2]}; W_sh = {COND: [ts, ts + 2.0, 0.2]}; W_st = {COND: [float(on), float(on) + 7.0, 0.3]}
        cf = [{"name": "E_zero", "mode": "zero", "A": 0, "reenc": True}]
        cf += [{"name": "On_sec90_%s" % n, "mode": "sec90", "A": A, "reenc": True, "window": W_on} for A, n in ((2, "2"), (1, "1"), (0.5, "0p5"), (4, "4"), (8, "8"))]
        cf += [{"name": "Sh_sec90_2", "mode": "sec90", "A": 2, "reenc": True, "window": W_sh}]
        cf += [{"name": "St_sec135_%s" % n, "mode": "sec135", "A": A, "reenc": True, "window": W_st} for A, n in ((2, "2"), (1, "1"), (0.5, "0p5"))]
        cf += [{"name": "St_scale_2", "mode": "scale", "A": 2, "reenc": True, "window": W_st}, {"name": "St_trans0_2", "mode": "trans0", "A": 2, "reenc": True, "window": W_st}]
        spec = {"sub": sub, "eye": eye, "blocks": [COND], "cut_off_rel_on": None, "out": I + "/effect/%s_%s" % (sub, eye),
                "clipdir": I + "/clips/effect_%s_%s" % (sub, eye), "scripts": ["s90", "s91"], "keep_clips": [], "configs": cf,
                "timing": dict(on=float(on), t0=float(t0), t0_fallback=flag, shuffled=ts)}
        json.dump(spec, open(I + "/specs/effect_%s_%s.json" % (sub, eye), "w"), indent=0)
        summary.append("%s %s on %.2f t0 %.2f (t0-on %+.2f)%s shuffled %.2f (ts-t0 %+.1f)" % (sub, eye, on, t0, t0 - on, " FALLBACK" if flag else "", ts, ts - t0))
open(I + "/specs/effect_timing.txt", "w").write("\n".join(summary) + "\n"); print("\n".join(summary))
