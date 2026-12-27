"""cache of cropped raw frames for the fifth test. usage: px_local_cache.py TAG -> local_cache_TAG.npy (uint8) + _g.npy ; dev = g % 45 == 0 (first 40 %), test = g % 45 == 22"""
from px_local_all import *
def go(tag):
    s, eye = [e for e in EYES if e[0].split("_")[0] + e[1][0] == tag][0]; n, f, c = files(s, eye); z = np.load(c); bl = z["blink"]; mir = eye == "RIGHT"; fp = z["pix_mean_dev"].astype(np.float32); hot = np.zeros(fp.shape, np.uint8)
    for y, x in np.r_[z["hot"].reshape(-1, 2), z["dead"].reshape(-1, 2)].astype(int): hot[y, x] = 1
    hot = cv2.dilate(hot, np.ones((3, 3), np.uint8)) > 0; dev = tag in ("CLR", "NSR", "WTR", "LUR"); G = [g for g in range(n) if not bl[g] and (g % 45 == 22 or (dev and g % 45 == 0 and g < .4 * n))]; S = set(G); A = np.lib.format.open_memmap(DAT + f"local_cache_{tag}.npy", "w+", np.uint8, (len(G), H, WW)); cap = cv2.VideoCapture(f); i = 0; x0 = None; t0 = time.time()
    for g in range(n):
        if not cap.grab(): break
        if g not in S: continue
        im = cap.retrieve()[1][:, :, 1].astype(np.float32) - fp; m = cv2.medianBlur(np.clip(im, 0, 255).astype(np.uint8), 5).astype(np.float32); im[hot] = m[hot]; im = np.clip(im, 0, 255); im = im[:, ::-1] if mir else im
        if x0 is None: p = R2.LT.pupil(u8(np.round(im[:, 235:235 + WW]))); x0 = 235 if p is None else int(np.clip(235 + p[0] - 725, 0, im.shape[1] - WW))
        A[i] = np.round(im[:, x0:x0 + WW]); i += 1
    A.flush(); np.save(DAT + f"local_cache_{tag}_g.npy", np.array(G[:i])); print(tag, i, "frames, x0", x0, "%.0fs" % (time.time() - t0), flush=True)
if __name__ == "__main__": go(sys.argv[1])
