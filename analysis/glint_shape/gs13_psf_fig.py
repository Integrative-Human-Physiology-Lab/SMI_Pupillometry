"""GLINT_SHAPE figure: edge profiles of the saturated T and N glints (still-frame stacks, BN_070622 LEFT, after lens removal) vs the
unsaturated medium glint M, in grey and in linear light (gamma 0.30 / 0.40 / 0.45, black 14). The T and N edges coincide in px
although their source magnifications differ ~3x: the soft edge is an image-space PSF wing, not the LED's edge."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/_scratch/"
T = np.load(S + "T_stack_grey.npy"); N = np.load(S + "N_stack_grey.npy"); M = np.load(S + "M_stack_grey.npy")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
def edge(acc, h, d):
    prof = {"right": acc[h, h:], "left": acc[h, :h + 1][::-1], "down": acc[h:, h], "up": acc[:h + 1, h][::-1]}[d]
    e = int(np.argmax(prof < 250)); return np.arange(-3, 14), prof[e - 3:e + 14]
for nm, acc, h, col in (("T (temporal, 8.5 / 11.2 px per mm of LED)", T, 48, "C0"), ("N (nasal, 2.8 / 3.4 px per mm of LED)", N, 40, "C3")):
    for d, ls in ((("right", "-"),) if nm.startswith("T") else (("right", "-"), ("left", "--"), ("up", ":"), ("down", "-."))):
        x, y = edge(acc, h, d); ax[0].plot(x, y, ls, color=col, label=nm if d == "right" else None)
        for g, a in ((0.40, ax[1]),):
            Y = np.clip((y - 14) / 241, 1e-4, None) ** (1 / g); a.semilogy(x, Y, ls, color=col, label=(nm.split(" ")[0] + " " + d))
c = 19; y = M[c, c:c + 14]; x = np.arange(len(y)); ax[0].plot(x, y, "k-", lw=2, label="M (unsaturated) from its peak")
Y = np.clip((y - 14) / 241, 1e-4, None) ** (1 / 0.4); ax[1].semilogy(x, Y / Y[0], "k-", lw=2, label="M, peak-normalised")
xx = np.linspace(0, 13, 100); ax[1].semilogy(xx, np.exp(-xx ** 2 / (2 * 1.28 ** 2)), "k:", label="Gaussian sigma 1.28 px (M core)")
ax[0].set_xlabel("px from the first unsaturated pixel (T, N) / from the peak (M)"); ax[0].set_ylabel("grey"); ax[0].legend(fontsize=7); ax[0].set_title("edge profiles, grey (BN still-frame stacks)")
ax[1].set_xlabel("px"); ax[1].set_ylabel("linear light (gamma 0.40), saturation = 1"); ax[1].set_ylim(1e-3, 2); ax[1].legend(fontsize=6); ax[1].set_title("linear: T (toward the dark pupil) and N edges coincide;\nboth far wider than M's core", fontsize=10)
for g, ls in ((0.30, ":"), (0.40, "-"), (0.45, "--")):
    x, y = edge(T, 48, "right"); Y = np.clip((y - 14) / 241, 1e-5, None) ** (1 / g); ax[2].semilogy(x, Y, ls, color="C0", label="T right, gamma %.2f" % g)
    x, y = edge(N, 40, "right"); Y = np.clip((y - 14) / 241, 1e-5, None) ** (1 / g); ax[2].semilogy(x, Y, ls, color="C3", label="N right, gamma %.2f" % g)
ax[2].set_ylim(1e-3, 2); ax[2].legend(fontsize=7); ax[2].set_title("gamma does not change the T = N coincidence"); ax[2].set_xlabel("px")
plt.tight_layout(); plt.savefig("D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/FIG_EDGE_PSF.png", dpi=110)
