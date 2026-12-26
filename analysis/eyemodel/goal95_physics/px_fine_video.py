"""D: shadow-only video. log light of a frame minus log light of the SAME eye with the lid open (mean of open frames up to ~3 s away, registered on the eye), broad brightness (sd 60 px) removed.
grey = unchanged, dark = darker than with the open lid. No lid map or shadow model is used. -> shadow_only/<clip>.mp4 + .npz (raw px offsets)"""
import px_holes as HO; from px_holes import *; from mc2_grab import PARTS
from px_fine import sm, nconv
SO = OUT + "shadow_only/"; os.makedirs(SO, exist_ok=True)
CLIPS = {"clip1_49996-50049": (49920, 49996, 50049), "clip2_42520-42650": (42480, 42520, 42650), "clip3_42943-43002": (42800, 42943, 43002)}
def grab(a, b):
    f = DAT + f"vid_{a}_{b}.npz"
    if os.path.exists(f): z = np.load(f); return z["A"], z["g"]
    k = 0 if b < 49380 else 1; base = 0 if k == 0 else 49380; cap = cv2.VideoCapture(PARTS[k]); q = base; A, g = [], []
    while q <= b:
        if not cap.grab(): break
        if q >= a: im = cap.retrieve()[1][:, DA.OFF:DA.OFF + W, 1]; A.append(np.clip(DA.clean(im, q)[0], 0, 255).astype(np.uint8)); g.append(q)
        q += 1
    A, g = np.array(A), np.array(g); np.savez(f, A=A, g=g); return A, g
if __name__ == "__main__":
    for n, (a, s, b) in CLIPS.items():
        A, g = grab(a, b + 12); o = [text(cv2.cvtColor(cv2.resize(A[i], None, fx=.2, fy=.2, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR), str(g[i])) for i in range(0, len(g), 6)]; o = o[:len(o) // 6 * 6]; cv2.imwrite(OUT + f"tmp/vid_{n[:5]}.png", vst([hst(o[i:i + 6]) for i in range(0, len(o), 6)])); print(n, len(g), g[0], g[-1], flush=True)
