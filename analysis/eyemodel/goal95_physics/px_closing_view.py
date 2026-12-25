"""x3 crops of the partly closed frames (3-frame means), nasal lashes and what lies on the sclera beside them. usage: out x y w h z g1 g2 ..."""
import sys, numpy as np, cv2; O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/physics/"; A = np.load(O + "data/closing.npy", mmap_mode="r"); G = np.load(O + "data/closing_g.npy")
def crop(g, x, y, w, h, z, lab=True, half=1):
    k = np.abs(G - g) <= half; im = A[k].astype(float).mean(0); x, y = max(x, 0), max(y, 0); c = im[y:y + h, x:x + w]; lo, hi = np.percentile(c, [3, 96]); c = np.clip((c - lo) / (hi - lo) * 235 + 5, 0, 255).astype(np.uint8); c = cv2.cvtColor(cv2.resize(c, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    if lab:
        for X in range(x - x % 50 + 50, x + w, 50): cv2.putText(c, str(X), ((X - x) * z, 12), 0, .42, (0, 255, 255), 1); cv2.line(c, ((X - x) * z, 14), ((X - x) * z, 20), (0, 255, 255), 1)
        for Y in range(y - y % 50 + 50, y + h, 50): cv2.putText(c, str(Y), (2, (Y - y) * z + 4), 0, .42, (0, 255, 255), 1)
        cv2.putText(c, str(g), (60, 34), 0, .7, (0, 255, 0), 2)
    return c
if __name__ == "__main__":
    a = sys.argv; x, y, w, h, z = map(int, a[2:7]); P = [crop(int(g), x, y, w, h, z) for g in a[7:]]; n = min(4, max(2, len(P) // 2)) if len(P) > 1 else 1; P += [np.zeros_like(P[0])] * (-len(P) % n); cv2.imwrite(O + "REVIEW/" + a[1], np.concatenate([np.concatenate(P[i:i + n], 1) for i in range(0, len(P), n)]))
