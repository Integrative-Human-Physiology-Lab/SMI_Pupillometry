"""lash_synth/ls_popeye.py -- PopEYE_2022 (Gibertoni 2022, CC BY 4.0, doi 10.5281/zenodo.18430187; NIR eye images, class labels only).
  bank : real NIR dark-floor textures from pupil interiors (darkest blob, central square, high-passed 8 px, glints removed, zero mean)
         -> LASH_SYNTH/external/popeye_floor_tex.npz (N, 64, 64) float16, grey units; used as an additive fixed-pattern texture in
         synthetic frames (ls_scene.FLOOR_TEX);
  val  : a DISJOINT set of PopEYE frames (open eyes) for the real-NIR checks (ls_popeye_check in ls_real / ls_eval)
         -> LASH_SYNTH/external/popeye_val/*.png.
Members are read straight from the zip (no full extraction)."""
import os, zipfile, numpy as np, cv2, json
ZIP = "D:/Komisaruk_Lab/Iris Study/EXTERNAL_DATA/PopEYE/PopEYE_2022_images.zip"; OUT = "D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/external/"
os.makedirs(OUT + "popeye_val", exist_ok=True)
z = zipfile.ZipFile(ZIP); names = sorted(n for n in z.namelist() if n.lower().endswith(".png"))
print(len(names), "png members; e.g.", names[:2])
rng = np.random.default_rng(0); idx = rng.permutation(len(names)); bank_src = [names[i] for i in idx[:900]]
val_src = [n for n in (names[i] for i in idx[900:]) if "/correct/" in "/" + n or n.startswith("correct/") or "correct" in n.split("/")[-2:-1]][:80]
def read(n): return cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_GRAYSCALE)
def pupil(img):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 3); thr = np.percentile(g, 1.5) + 10
    n, lab, st, cen = cv2.connectedComponentsWithStats((g < thr).astype(np.uint8))
    if n < 2: return None
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); r = np.sqrt(st[k, cv2.CC_STAT_AREA] / np.pi)
    return (cen[k], r) if r > 25 else None
bank, used = [], []
# the pupil interiors carry PopEYE's 8-LED glint ring and the pupil edge (checked by eye: not a clean floor); the BLACK vignette corners
# outside the circular field are pure sensor dark floor (fixed pattern + read noise + codec), so the bank is taken from those
for n in bank_src:
    img = read(n).astype(np.float32); Hh, Ww = img.shape
    for (y, x) in ((4, 4), (4, Ww - 68), (Hh - 68, 4), (Hh - 68, Ww - 68)):
        P = img[y:y + 64, x:x + 64]
        if P.mean() > 25 or P.max() > 45: continue
        lp = cv2.GaussianBlur(P, (0, 0), 8)
        if lp.max() - lp.min() > 3: continue                                                 # touches the lit field: not a floor
        hp = P - lp; sd = hp.std()
        if sd < 0.3: continue
        hp = np.clip(hp, -4 * sd, 4 * sd); hp -= hp.mean(); hp /= hp.std()
        bank.append(hp.astype(np.float16)); used.append(f"{n}@{y},{x}")
    if len(bank) >= 400: break
bank = np.stack(bank); np.savez_compressed(OUT + "popeye_floor_tex.npz", tex=bank)
for n in val_src: cv2.imwrite(OUT + "popeye_val/" + n.replace("/", "__"), read(n))
json.dump(dict(source="PopEYE_2022, Gibertoni 2022, CC BY 4.0, doi 10.5281/zenodo.18430187", bank_members=used, val_members=val_src,
               bank_sd_grey=float(bank.astype(np.float32).std())), open(OUT + "popeye_manifest.json", "w"), indent=1)
print("bank", bank.shape, "sd %.2f grey" % bank.astype(np.float32).std(), "| val", len(val_src))
