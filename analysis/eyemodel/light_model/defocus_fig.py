"""DEFOCUS_PROFILES.png: raw steady-frame crops of measured streaks (cross-profile line drawn) + the measured linear-light profile vs
predictions: (a) lash seen directly at its motion depth (opaque lash area, thin-lens sigma, focus 70); (b) cast shadow on the sclera
with the source supplying f = 0.01 (cornea bound) and f = 1 of the irradiance. Repo .venv."""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/code")
import penumbra as PN
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/"; D = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec"
J = json.load(open(OUT + "defocus.json")); W = J["calibration"]["lash_width_px"]; S = [s for s in J["streaks"] if s["sigma_direct_70"] is not None]
S = sorted(S, key=lambda s: -s["snr"]); pick = S[::max(1, len(S) // 8)][:8]
fig, ax = plt.subplots(4, 4, figsize=(22, 20))
for n, s in enumerate(pick):
    img = np.load(f"{D}/windows/{s['rid']}.npy", mmap_mode="r")[-1]; Lg = PN.lin(img); x, y = s["x"] - 235, s["y"]; nrm, _ = PN.orient(Lg, x, y); p = PN.profile(Lg, x, y, nrm)
    a = ax[(n // 4) * 2, n % 4]; h = 70; xi, yi = int(x), int(y); y0, x0 = max(yi - h, 0), max(xi - h, 0)
    a.imshow(np.asarray(img)[y0:yi + h, x0:xi + h], cmap="gray", vmin=0, vmax=255); a.plot([x - 24 * nrm[0] - x0, x + 24 * nrm[0] - x0], [y - 24 * nrm[1] - y0, y + 24 * nrm[1] - y0], color="lime", lw=1.5)
    a.set_title("%s track %d  (x %.0f, y %.0f)\n%s third; nearest detector strand %s" % (s["rid"], s["j"], s["x"], s["y"], s["third"], "%.0f px (%s)" % (s["detector"]["dist_px"], s["detector"]["kind"][0]) if s["detector"] else "n/a"), fontsize=9); a.axis("off")
    b = ax[(n // 4) * 2 + 1, n % 4]; U = PN.U; B = np.median(np.r_[p[:8], p[-8:]])
    b.plot(U, p / B, "k", lw=2, label="measured (sigma %.1f, area %.1f px)" % (s["sigma"], s["area"]))
    g = lambda sig, ar: 1 - ar / (sig * np.sqrt(2 * np.pi)) * np.exp(-(U - mu) ** 2 / (2 * sig ** 2))
    mu = PN.fit_dip(p)["mu"]
    b.plot(U, g(s["sigma_direct_70"], W), "m--", label="(a) direct lash, motion depth %.1f mm: sigma %.1f" % (s["delta_motion_mm"], s["sigma_direct_70"]))
    m = s["m_shadow"] if s["m_shadow"] and np.isfinite(s["m_shadow"]) else 1.0
    b.plot(U, g(s["sigma_shadow_70"], 0.01 * m * W), "c-", label="(b) shadow, f = 0.01 (cornea bound)")
    b.plot(U, g(s["sigma_shadow_70"], 1.0 * m * W), "c:", label="(b) shadow, f = 1: sigma %.1f" % s["sigma_shadow_70"])
    b.set_ylim(0.2, 1.15); b.set_xlabel("px across the streak"); b.legend(fontsize=7, loc="lower left")
fig.suptitle("Measured streak profiles (linear light, centred on the fitted dip position approx.) vs predictions; predictions centred on the fitted dip", fontsize=13)
fig.tight_layout(); fig.savefig(OUT + "DEFOCUS_PROFILES.png", dpi=70); print("done")
