"""TWO_EYES Unity check figure: BN f531 real picture (mirrored to the Unity view) vs Unity before / two_eyes on / crossshadow on:
full frames and crops around the nasal glint N and the cross glint N2 (cyan o = predicted N2 from the two-eye rig at the f531 pose,
yellow + = the real N2 position). Detected bright spots (> 250) in each crop are listed. Writes TWO_EYES/fig/UNITY_TWO_EYES.png"""
import json, numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
U = "D:/Komisaruk_Lab/Iris Study/TWO_EYES/unity/"; P = json.load(open("D:/Komisaruk_Lab/Iris Study/TWO_EYES/parts/f531_two_eyes.json"))
real = np.asarray(Image.open("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/target_BN_f531_picture.png").convert("L"))[:, ::-1]
ims = [("real BN f531 (mirrored)", real)] + [(t, np.asarray(Image.open(U + f).convert("L"))) for t, f in (("Unity before (look_fix N2 stand-in)", "left_before.png"), ("Unity two_eyes on", "left_two_eyes_on.png"), ("two_eyes on + crossshadow on", "left_crossshadow_on.png"))]
pN2, rN2, N = P["unity_px"]["N2"], P["N2_real_unity_px"], P["observed_unity_px"]["N"]
fig, axs = plt.subplots(3, 4, figsize=(18, 12)); out = {}
for k, (t, a) in enumerate(ims):
    axs[0, k].imshow(a, cmap="gray", vmin=0, vmax=255); axs[0, k].set_title(t, fontsize=9); axs[0, k].axis("off")
    x0, y0 = int(N[0]) - 110, int(N[1]) - 45; sub = a[y0:y0 + 90, x0:x0 + 150].astype(float)
    axs[1, k].imshow(sub, cmap="gray", vmin=0, vmax=255); axs[1, k].plot(pN2[0] - x0, pN2[1] - y0, "o", ms=16, mfc="none", mec="cyan"); axs[1, k].plot(rN2[0] - x0, rN2[1] - y0, "+", ms=10, color="yellow")
    axs[1, k].set_title("crop at N (linear); cyan = predicted N2, yellow = real N2", fontsize=8); axs[1, k].axis("off")
    axs[2, k].imshow(np.log1p(sub), cmap="gray"); axs[2, k].axis("off"); axs[2, k].set_title("log stretch", fontsize=8)
    lab, n = ndimage.label(sub > 250); spots = [(float(c[1] + x0), float(c[0] + y0), int((lab == i + 1).sum())) for i, c in enumerate(ndimage.center_of_mass(sub > 250, lab, range(1, n + 1)))]
    near = [s for s in spots if abs(s[0] - rN2[0]) < 25 and abs(s[1] - rN2[1]) < 15]
    out[t] = dict(saturated_spots=spots, N2_like=near, peak_near_N2=float(a[int(rN2[1]) - 8:int(rN2[1]) + 8, int(rN2[0]) - 15:int(rN2[0]) + 15].max()))
fig.tight_layout(); fig.savefig("D:/Komisaruk_Lab/Iris Study/TWO_EYES/fig/UNITY_TWO_EYES.png", dpi=90)
json.dump(out, open("D:/Komisaruk_Lab/Iris Study/TWO_EYES/parts/unity_check.json", "w"), indent=1); print(json.dumps(out, indent=1))
