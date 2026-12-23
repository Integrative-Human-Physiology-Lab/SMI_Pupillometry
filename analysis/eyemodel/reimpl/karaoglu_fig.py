"""Picture for the Karaoglu re-implementation: one held-out frame (LS85 steady), sclera segments; real linear intensity vs the
Eq. (3) reconstruction (per-segment albedo, Eq. 2) under the Karaoglu light and under the shadow-BA light; |residual| maps.
Writes karaoglu/KARAOGLU_LS85.png. (repo .venv; my code only)"""
import os, sys, json, pickle, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import karaoglu as KG
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = pickle.load(open(f"{KG.OUT}/prep.pkl", "rb")); R = json.load(open(f"{KG.OUT}/karaoglu_result.json"))
d = [x for x in D if x["rid"] == "LS85"][-1]
Lk = np.array(R["train reopenings (for the fair held-out test) | unweighted f = 1 (Boom et al. [7])"]["L_goggle_mm"]); Lb = KG.REFS["BA L Scratch (-1.0, +8.5, 364)"]
Wn = np.load(f"{KG.FR}/windows/LS85.npy", mmap_mode="r"); z = np.load(f"{KG.FR}/classified/LS85.npz", allow_pickle=True); g = np.array(Wn[list(z["frames"]).index(d["frame"])])
def recon(L):
    A = np.full(g.shape, np.nan, np.float32); B = A.copy()
    for s in d["segs"]:
        v = L[None] - s["P"]; l = v / np.linalg.norm(v, axis=1, keepdims=True); c = (s["n"] * l).sum(1); ok = c > 0.05
        rho = np.median(s["I"][ok] / c[ok]) if ok.sum() >= 10 else 0.0; Ir = rho * np.maximum(c, 0); x, y = s["px"][:, 0].astype(int), s["px"][:, 1].astype(int)
        A[y, x] = Ir; B[y, x] = s["I"]
    return A, B
Ak, B = recon(Lk); Ab, _ = recon(Lb)
def blow(M): return cv2.dilate(np.nan_to_num(M, nan=0), np.ones((2, 2), np.uint8))   # pixels were sampled every 2 px
fig, ax = plt.subplots(2, 3, figsize=(18, 9)); vm = np.nanpercentile(B, 99)
ax[0, 0].imshow(g, cmap="gray"); ax[0, 0].set_title(f"LS85 f{d['frame']} (held-out), picture px");
ax[0, 1].imshow(blow(B), cmap="magma", vmin=0, vmax=vm); ax[0, 1].set_title("real linear intensity, sclera px used")
ax[0, 2].imshow(blow(Ak), cmap="magma", vmin=0, vmax=vm); a, e, r = KG.az_el(Lk); ax[0, 2].set_title(f"Eq. (3) reconstruction, Karaoglu train light az {a:+.0f} el {e:+.0f}")
ax[1, 0].imshow(blow(Ab), cmap="magma", vmin=0, vmax=vm); ax[1, 0].set_title("Eq. (3) reconstruction, shadow-BA light az -1 el +8.5 (364 mm)")
ax[1, 1].imshow(blow(np.abs(B - Ak)), cmap="viridis", vmin=0, vmax=vm * 0.4); ax[1, 1].set_title("|real - recon|, Karaoglu light")
ax[1, 2].imshow(blow(np.abs(B - Ab)), cmap="viridis", vmin=0, vmax=vm * 0.4); ax[1, 2].set_title("|real - recon|, shadow-BA light")
for a_ in ax.ravel(): a_.set_xticks([]); a_.set_yticks([])
plt.tight_layout(); plt.savefig(f"{KG.OUT}/KARAOGLU_LS85.png", dpi=70); print("ok")
