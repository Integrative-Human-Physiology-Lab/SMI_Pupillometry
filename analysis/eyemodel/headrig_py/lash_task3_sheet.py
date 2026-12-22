"""Task-3 sheet per frame (2026-12-22): REAL | model full | model no-lash | lash mask | shadow ratio full/nolash | corneal
reflection map | REAL with the model's predicted LASH SHADOWS ON THE EYE drawn on it (red = ratio < 0.85 on pixels that are not
lash (mask < 0.1) and lie below the measured border, i.e. on sclera / cornea; green = measured border). All model images
render size -> 1451x1080, flipped to picture orientation (the real frames are mirrored: image-left = subject's left).
Shadow ratio uses the PT .f32 linear luminance when present (full and nolash both path-traced), else the 8-bit PNGs.
Prints per frame: shadow pixels on the eye (count), their share right/left of the pupil, mean ratio inside them.
usage: lash_task3_sheet.py job_dir input.json out_prefix"""
import sys, os, json, numpy as np, cv2
jd, ji, outp = sys.argv[1:4]; J = json.load(open(ji)); W, H = J["width"], J["height"]
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"
def real(f):
    if f == 531: return cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0)
    z = np.load(f"{B}/frames/f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.uint8); x0, y0 = z["crop"][:2]
    full = np.zeros((1080, 1451), np.uint8); full[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]; return full
def pic(a, interp=cv2.INTER_CUBIC): return cv2.flip(cv2.resize(a, (1451, 1080), interpolation=interp), 1)
def png(f, s, flag=0): p = f"{jd}/seed00/f{f:05d}_{s}.png"; return cv2.imread(p, flag) if os.path.exists(p) else None
def lin(f, s):
    p = f"{jd}/seed00/f{f:05d}_{s}.f32"
    return pic(np.fromfile(p, np.float32).reshape(H, W)[::-1].copy()) if os.path.exists(p) else None   # f32 rows bottom-up (screen)
rows, stats = [], {}
for fr in J["frames"]:
    f = fr["frame"]; xs, ys = np.array(fr["lidX"]), np.array(fr["lidY"]); cx = fr["pupilX"]
    full, nol, mask = png(f, "full"), png(f, "nolash"), png(f, "mask")
    lf, ln = lin(f, "full"), lin(f, "nolash")
    if lf is not None and ln is not None: ratio = np.clip(cv2.GaussianBlur(lf, (0, 0), 2) / np.maximum(cv2.GaussianBlur(ln, (0, 0), 2), 1e-6), 0, 1.5); rsrc = "PT f32"
    else: ratio = np.clip(cv2.GaussianBlur(pic(full).astype(np.float32), (0, 0), 2) / np.maximum(cv2.GaussianBlur(pic(nol).astype(np.float32), (0, 0), 2), 1), 0, 1.5); rsrc = "png"
    m = pic(mask).astype(np.float32) / 255
    yy, xx = np.mgrid[0:1080, 0:1451]; below = yy > np.interp(xx, xs, ys) + 4
    # eye region: below the upper border, above the lower lid (lowerLidY), within the fissure
    eye = below & (yy < J.get("lowerLidY", 900)) & (xx > xs.min()) & (xx < xs.max())
    lum = ln if ln is not None else pic(nol).astype(np.float32); bright = lum > 0.25 * np.median(lum[eye])   # the pupil (both shots ~0): the ratio is noise there
    shad = eye & bright & (m < 0.1) & (ratio < 0.85)
    n = int(shad.sum()); right = int((shad & (xx > cx)).sum())
    stats[f] = dict(ratio_src=rsrc, eye_shadow_px=n, share_image_right=(right / n if n else None), mean_ratio_in_shadow=(float(ratio[shad].mean()) if n else None),
                    lash_mask_px=int((m > 0.5).sum()))
    R = real(f); rc = cv2.cvtColor(R, cv2.COLOR_GRAY2BGR); rc[shad] = (0.5 * rc[shad] + [0, 0, 127]).astype(np.uint8)
    cnt, _ = cv2.findContours(shad.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rc, cnt, -1, (0, 0, 255), 1)
    cv2.polylines(rc, [np.stack([xs, ys], 1).astype(np.int32)], False, (0, 255, 0), 1)
    lc, _ = cv2.findContours((m > 0.35).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(rc, lc, -1, (255, 255, 0), 1)   # model lashes (mask outline, cyan)
    refl = png(f, "refl", 1)
    panels = [("real", cv2.cvtColor(R, cv2.COLOR_GRAY2BGR)), ("full", cv2.cvtColor(pic(full), cv2.COLOR_GRAY2BGR)), ("no-lash", cv2.cvtColor(pic(nol), cv2.COLOR_GRAY2BGR)),
              ("lash mask", cv2.cvtColor(pic(mask), cv2.COLOR_GRAY2BGR)), (f"shadow ratio ({rsrc})", cv2.applyColorMap(np.clip(ratio * 170, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)),
              ("corneal refl (R lash, G lid)", pic(refl, cv2.INTER_NEAREST) if refl is not None else np.zeros((1080, 1451, 3), np.uint8)), ("real + model lashes (cyan) + eye shadows (red)", rc)]
    y0 = int(max(0, np.interp(cx, xs, ys) - 260)); x0 = int(max(0, cx - 520)); out = []
    for nm, a in panels:
        c = cv2.resize(a[y0:y0 + 620, x0:x0 + 1040], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).copy()
        cv2.putText(c, f"f{f} {nm}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1); out.append(c)
    rows.append(np.hstack(out))
    # full-size real + shadows for close inspection
    cv2.imwrite(f"{outp}_f{f}_real_shadows.png", rc[y0:y0 + 620, x0:x0 + 1040])
cv2.imwrite(outp + "_sheet.png", np.vstack(rows)); json.dump(stats, open(outp + "_stats.json", "w"), indent=1)
for f, s in stats.items(): print(f, s)
