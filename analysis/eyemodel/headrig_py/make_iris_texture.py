"""IR iris texture from a target picture (generalises make_nir_textures.py's iris part): annulus between pupil and
limbus, rows above lid_y + 0.25 R_limbus masked (lid, lashes, the shadow band), glints/specks masked, masked samples
filled from the same radius; planar disc texture with the limbus at 1/1.2 of the half-size, sclera grey outside.
usage: make_iris_texture.py <picture.png> <out.png> pcx pcy pR lcx lcy lR lidY [albedo_mean=0.40] [pupilFrac_render]
pupilFrac_render: the physical pupil/iris radius the renderer uses (its pupil hole); the texture's pupil edge is put
THERE (2026-12-21 fix: before, the texture's pupil edge sat at the picture ratio pR/lR, e.g. 0.64 for BN vs 0.57 in the
render, so a ring of smeared pupil-edge samples (dark streaks) showed around the rendered pupil)."""
import sys, cv2, numpy as np
pic = cv2.imread(sys.argv[1], 0).astype(np.float32); out = sys.argv[2]
pcx, pcy, pR, lcx, lcy, lR, lidY = map(float, sys.argv[3:10]); target = float(sys.argv[10]) if len(sys.argv) > 10 else 0.40
pfR = float(sys.argv[11]) if len(sys.argv) > 11 else None
NA, NR = 720, 160; ang = np.linspace(0, 2 * np.pi, NA, endpoint=False); fr = np.linspace(0, 1, NR)
# radial coordinate interpolates between the pupil circle and the limbus circle along each angle (decentred pupil)
Px = pcx + pR * np.cos(ang)[:, None]; Py = pcy + pR * np.sin(ang)[:, None]
Lx = lcx + lR * np.cos(ang)[:, None]; Ly = lcy + lR * np.sin(ang)[:, None]
X = Px + (Lx - Px) * (0.03 + 0.94 * fr[None]); Y = Py + (Ly - Py) * (0.03 + 0.94 * fr[None])
polar = cv2.remap(pic, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR)
valid = (Y > lidY + 0.25 * lR) & (polar < 200)
med = np.median(polar, axis=0, keepdims=True); valid &= np.abs(polar - med) < 3.5 * np.median(np.abs(polar - med), axis=0, keepdims=True) + 6
# masked samples: circular linear interpolation over angle at the same radius (2026-12-21; random same-radius samples
# made a speckled patch with a hard edge)
for j in range(NR):
    good = np.where(valid[:, j])[0]
    if len(good) < 2 or len(good) == NA: continue
    xs = np.r_[good - NA, good, good + NA]; ys = np.r_[polar[good, j], polar[good, j], polar[good, j]]
    bad = np.where(~valid[:, j])[0]; polar[bad, j] = np.interp(bad, xs, ys)
# DETAIL-ONLY albedo (2026-12-21): the picture's iris brightness contains the real LIGHTING (LED fan, lid shadow); used
# as albedo that lighting is counted twice. Divide out a heavily smoothed version (angle sigma 25 of 720 bins, radius
# sigma 12 of 160) so only the relief (crypts, collarette, furrows) remains; the mean albedo is then set by `target`.
import os
if os.environ.get("IRIS_TEX_DETAIL", "1") == "1":
    from scipy.ndimage import gaussian_filter
    lin_p = (polar / 255.0) ** 2.2; low = gaussian_filter(lin_p, (25, 12), mode=("wrap", "nearest"))
    # keep the RADIAL albedo profile (limbal ring, collarette: eye-fixed, symmetric) = the angular mean of the low-pass at
    # each radius; remove only the ANGULAR low-frequency part (the lighting fan / lid shadow, goggle-fixed)
    radial = low.mean(axis=0, keepdims=True) if os.environ.get("IRIS_TEX_RADIAL", "1") == "1" else np.mean(lin_p)
    polar = (np.clip(lin_p / np.maximum(low, 1e-6), 0, 4) * radial) ** (1 / 2.2) * 255.0
N = 1024; yy, xx = np.mgrid[0:N, 0:N]; u = (xx + 0.5) / N * 2 - 1; v = (yy + 0.5) / N * 2 - 1
r = np.hypot(u, v) * 1.2; a = np.mod(np.arctan2(v, -u), 2 * np.pi)          # r = 1 at the limbus; -u un-mirrors
pf = pR / lR if pfR is None else pfR; ri = np.clip((r - pf) / (1 - pf) * (NR - 1), 0, NR - 1); ai = a / (2 * np.pi) * NA
tex = cv2.remap(polar, ri.astype(np.float32), ai.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
lin = (tex / 255.0) ** 2.2; inside = (r < 1) & (r > pf); gain = target / lin[inside].mean()
lo = np.clip(lin * gain, 0, 1); lo[r >= 1] = np.median(lo[(r > 0.9) & (r < 1)])   # beyond the limbus: the outer iris level (was 0.65 = a white ring wherever the disc shows past the limbus)
# no vertical flip (2026-12-21 fix): Unity puts the PNG's top row at v = 1 = up, and the texture rows already run
# picture-top -> bottom; the old [::-1] put the lid-masked top of the iris at the bottom (seam below the pupil)
cv2.imwrite(out, (np.clip(lo ** (1 / 2.2), 0, 1) * 255).astype(np.uint8))
print(f"{out}: gain {gain:.3f}, masked {1 - valid.mean():.2f}")
