"""INJECTION step 3 figure: onset-excess increment and power vs injected onset-locked pull (L Pupil runs), and the rest
measures' response to the stimulus-window pull and to the negative controls. usage: python inj_effect_fig.py"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
I = "D:/Komisaruk_Lab/Iris Study/INJECTION"; d = pd.read_csv(I + "/effect_results.csv")
AM = [0.5, 1, 2, 4, 8]; nm = lambda A: ("%g" % A).replace(".", "p")
fig, axs = plt.subplots(1, 4, figsize=(19, 4.3))
for eye, ls in (("LEFT", "-"), ("RIGHT", "--")):
    for meth, col in (("gradient", "C0"), ("intensity", "C1"), ("loggrad", "C2")):
        z = [d[(d.eye == eye) & (d.method == meth) & (d.measure == "onset") & (d.variant == "orig") & (d.config == "On_sec90_" + nm(A))] for A in AM]
        m = [r.inc_mean.iloc[0] for r in z]; se = [r.inc_sd.iloc[0] / np.sqrt(r.inc_n.iloc[0]) for r in z]; pw = [r.power.iloc[0] for r in z]
        axs[0].errorbar(AM, m, se, ls=ls, color=col, marker="o", ms=3, label="%s %s" % (eye[0], meth))
        axs[1].plot(AM, pw, ls=ls, color=col, marker="o", ms=3)
        for k, (meas, cfgs) in enumerate((("LRasym", ["St_sec135_0p5", "St_sec135_1", "St_sec135_2", "St_scale_2", "St_trans0_2"]), ("localRMS", ["St_sec135_0p5", "St_sec135_1", "St_sec135_2", "St_scale_2", "St_trans0_2"]))):
            for v, mk in (("orig", "o"), ("proposed", "x")):
                y = [d[(d.eye == eye) & (d.method == meth) & (d.measure == meas) & (d.variant == v) & (d.config == c)].inc_mean.iloc[0] for c in cfgs]
                axs[2 + k].plot(np.arange(5) + (0.1 if v == "proposed" else 0) + (0.03 if eye == "RIGHT" else 0), y, mk, color=col, ms=5 if v == "orig" else 6)
axs[0].axhline(0, color="k", lw=.5); axs[0].set_xscale("log", base=2); axs[0].set_xlabel("injected 45-deg pull at response onset, px"); axs[0].set_ylabel("increment of onset excess, px (mean +- SE)")
axs[0].set_title("onset model: response to an onset-locked pull", fontsize=9); axs[0].legend(fontsize=7)
axs[1].axhline(0.05, color="k", lw=.5, ls=":"); axs[1].axhline(0.8, color="k", lw=.5, ls=":"); axs[1].set_xscale("log", base=2); axs[1].set_ylim(0, 1)
axs[1].set_xlabel("injected pull, px"); axs[1].set_title("power at the actual n (subject resampling), L Pupil", fontsize=9)
for k, meas in enumerate(("LRasym", "localRMS")):
    a = axs[2 + k]; a.axhline(0, color="k", lw=.5); a.set_xticks(range(5)); a.set_xticklabels(["pull 0.5", "pull 1", "pull 2", "size 2", "transl 2"], fontsize=8)
    a.set_title("rest %s STIM-NULL increment (o record, x proposed)" % meas, fontsize=9); a.set_ylabel("px")
plt.tight_layout(); plt.savefig(I + "/fig_effect_level.png", dpi=80); print("ok")
