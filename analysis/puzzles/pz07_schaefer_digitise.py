"""Digitise Schaefer et al. 2025 (J Physiol 603:1607-1625, doi 10.1113/JP287205, PMC11908488) Figure 1B: normalised pupil size
(z) vs breathing phase, 18 bins of 20 deg, 0 = inhalation onset, 90 = peak inhalation (flow), 180 = exhalation onset, 270 = peak
exhalation; one curve per experiment (n = 47, 51, 107, 53, 34). Points were read by hand on a 2x enlargement of the published
figure (Europe PMC supplementary package, TJP-603-1607-g005.jpg, 563 x 974 px) in enlarged-panel pixels and converted with the
axis calibration (y = 0 at 241 px, 0.05 z per 97 px; x = 0 deg at 127 px, 360 deg at 1093 px). The overlay
(P7_PHASE/schaefer_fig1B_digitised.png) is the by-eye check: every point must sit on its marker.
usage: python -I pz07_schaefer_digitise.py -> P7_PHASE/schaefer_fig1B.json, schaefer_fig1B_digitised.png"""
import json, numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SRC = "D:/Komisaruk_Lab/Iris Study/PUZZLES/refs/dl_schaefer/supp/TJP-603-1607-g005.jpg"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/P7_PHASE/"
CROP = (0, 330, 563, 640); Y0, PXZ, X0, X360 = 241.0, 97.0 / 0.05, 127.0, 1093.0
PH = np.arange(10, 360, 20)
PX = {  # enlarged-panel y pixel of each marker centre, bins 10..350 deg
    'Exp1': [353, 358, 368, 363, 333, 274, 251, 245, 207, 223, 190, 165, 152, 145, 135, 168, 262, 313],
    'Exp2': [357, 365, 372, 382, 326, 270, 243, 250, 225, 211, 198, 177, 191, 155, 133, 159, 270, 318],
    'Exp3': [363, 370, 369, 358, 342, 306, 290, 270, 232, 131, 85, 68, 74, 85, 146, 246, 320, 366],
    'Exp4': [422, 373, 369, 339, 264, 273, 284, 229, 152, 71, 19, 5, 20, -11, 94, 299, 462, 491],
    'Exp5': [339, 383, 408, 408, 357, 324, 254, 175, 106, 52, 32, 39, 50, 69, 106, 171, 246, 302]}
N = dict(Exp1=47, Exp2=51, Exp3=107, Exp4=53, Exp5=34)
COL = dict(Exp1='#9ad9c4', Exp2='#2aa87f', Exp3='#2b7bba', Exp4='#f39c12', Exp5='#6a4c9c')
def main():
    Z = {k: ((Y0 - np.array(v, float)) / PXZ).tolist() for k, v in PX.items()}
    w = np.array([N[k] for k in Z]); M = np.array([Z[k] for k in Z]); mean = (w[:, None] * M).sum(0) / w.sum()
    th = np.radians(PH); A = np.mean(mean * np.exp(1j * th)); amp = 2 * abs(A)
    out = dict(source="Schaefer et al. 2025 J Physiol 603:1607, Fig. 1B (digitised by hand, see pz07_schaefer_digitise.py)", phase_deg=PH.tolist(), z=Z,
               n=N, weighted_mean=mean.tolist(), first_harmonic=dict(amp_z=float(amp), phase_of_max_deg=float(np.degrees(np.angle(A)) % 360)),
               min_bin_deg=int(PH[np.argmin(mean)]), max_bin_deg=int(PH[np.argmax(mean)]), range_z=float(mean.max() - mean.min()),
               per_exp_first_harmonic={k: dict(amp_z=float(2 * abs(np.mean(np.array(v) * np.exp(1j * th)))), phase_of_max_deg=float(np.degrees(np.angle(np.mean(np.array(v) * np.exp(1j * th)))) % 360)) for k, v in Z.items()},
               mm_per_z_exp4=dict(normal=0.11 / 0.20, slow=0.23 / 0.35, fast=0.18 / 0.31, mean_diam_mm=4.6))
    json.dump(out, open(OUT + "schaefer_fig1B.json", "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k not in ('z',)}, indent=1))
    im = Image.open(SRC).crop(CROP); im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
    fig, ax = plt.subplots(1, 2, figsize=(20, 6.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax[0].imshow(im); xs = X0 + PH / 360 * (X360 - X0)
    for k, v in PX.items(): ax[0].plot(xs, v, 'x', color='k', ms=9, mew=2); ax[0].plot(xs, v, '+', color='r', ms=5, mew=1)
    ax[0].set_title("check: digitised points (black x / red +) on the published Fig. 1B (2x enlarged)"); ax[0].axis('off')
    for k, v in Z.items(): ax[1].plot(PH, v, 'o-', color=COL[k], label="%s (n %d)" % (k, N[k]))
    ax[1].plot(PH, mean, 'k-', lw=3, label='n-weighted mean'); ax[1].axhline(0, color='k', lw=0.5)
    ax[1].plot(PH, out['first_harmonic']['amp_z'] * np.cos(th - np.angle(A)), 'k--', label='first harmonic of the mean (max %.0f deg)' % out['first_harmonic']['phase_of_max_deg'])
    for x, s in ((0, 'inh onset'), (90, 'peak inh'), (180, 'exh onset'), (270, 'peak exh')): ax[1].axvline(x, color='0.7', lw=0.8); ax[1].text(x + 2, 0.13, s, fontsize=8)
    ax[1].set_xlim(0, 360); ax[1].set_xlabel("breathing phase (deg; Schaefer: 0 = inhalation onset)"); ax[1].set_ylabel("normalised pupil size (z)"); ax[1].legend(fontsize=8)
    ax[1].set_title("re-plotted from the digitised values")
    fig.tight_layout(); fig.savefig(OUT + "schaefer_fig1B_digitised.png", dpi=80)
if __name__ == "__main__": main()
