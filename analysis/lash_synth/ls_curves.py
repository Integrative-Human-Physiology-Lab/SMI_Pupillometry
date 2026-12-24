"""lash_synth/ls_curves.py -- training curves from LASH_SYNTH/logs/train.log (all chunks), rolling medians."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/"
R = {}
for line in open(OUT + "logs/train.log"):
    try: r = json.loads(line)
    except Exception: continue
    R[r["step"]] = r                                     # later runs overwrite restarted steps
st = np.array(sorted(R)); get = lambda k: np.array([R[s][k] for s in st])
def rm(v, n=9): return np.array([np.median(v[max(0, i - n):i + n + 1]) for i in range(len(v))])
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
ax[0].plot(st, rm(get("alpha")), label="alpha loss"); ax[0].plot(st, rm(get("orient")), label="orientation loss (chance ~1.27)"); ax[0].plot(st, rm(get("sh")), label="shadow loss")
ax[1].plot(st, rm(get("in_mae_under")), label="input frame vs truth, under lashes"); ax[1].plot(st, rm(get("lf_mae_under")), label="LashFree vs truth, under lashes"); ax[1].set_ylabel("grey MAE")
ax[2].plot(st, rm(get("s_per_step")), label="s / step (bs 4)"); ax[2].plot(st, rm(get("render_frac")), label="render fraction")
for a_ in ax: a_.axvline(6000, color="k", lw=0.5, ls=":"); a_.legend(fontsize=8); a_.set_xlabel("step (4 synthetic 3-frame sequences each)")
fig.suptitle("lash_synth training (online synthetic, local RTX 3060 Ti); dotted: phase 2 (sensor fixed pattern + pupil windows) starts", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "validation/training_curves.png", dpi=70); print(len(st), "records, last step", st[-1])
