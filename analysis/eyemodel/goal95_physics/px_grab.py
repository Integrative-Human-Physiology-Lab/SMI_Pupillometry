"""Whole-hour sample set for the physics layer (Valentin: "use all the frames"). ONE sequential read of the RAW video (read-only, no
seeking). Every 12th global frame that is valid and not closed is a SAMPLE; the open frames within +-6 of it join its mean when they are
steady with it (mean |diff| of 8 x 8 block means < 2.0 grey (steady f531 neighbours: 1.1-1.6), |lid phi difference| < 0.35 deg (phi is quantised at 0.3)): the mean raises the contrast of faint
shadows without mixing lid poses. Fixed pattern removed / hot pixels filled as mc2_data.clean.
-> data/hour.dat (uint16 = grey x 128, n x 1080 x 1451), data/hour_meta.npz (g, phi, n_mean, block = g // 9000)."""
import os, sys, json, time, numpy as np, cv2
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo_v2"))
import mc2_data as DA
from mc2_grab import PARTS, N0
OUT = DA.LM + "goal95/physics/data/"; STEP, HALF = 12, 6
def q8(x): return cv2.resize(x, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)[2:-2, 2:-2]
def main(limit=None):
    phi = np.load(DA.LM + "closure/lid_phi.npy"); o = np.load(DA.LM + "closure/lid_over_pupil.npz"); ok = o["valid"] & ~o["closed"] & np.isfinite(phi)
    S = np.array([g for g in range(0, len(phi), STEP) if ok[g]]); S = S[:limit] if limit else S
    mm = np.memmap(OUT + "hour.dat", np.uint16, "w+", shape=(len(S), DA.H, DA.W)); nm = np.zeros(len(S), int); t0 = time.time()
    idx = {int(g): i for i, g in enumerate(S)}; buf = {}; f = 0; last = S[-1] + HALF
    def finish(i):
        g0 = int(S[i]); ref = buf.get(g0)
        if ref is None: return
        rq = q8(ref); acc = ref.copy(); n = 1
        for g, x in buf.items():
            if g == g0 or abs(g - g0) > HALF or not ok[g] or abs(phi[g] - phi[g0]) > 0.35: continue
            if np.abs(q8(x) - rq).mean() < 2.0: acc += x; n += 1
        mm[i] = np.clip(acc / n * 128, 0, 65535).astype(np.uint16); nm[i] = n
    pend = 0
    for part, p in enumerate(PARTS):
        cap = cv2.VideoCapture(p)
        while f <= last:
            if not cap.grab(): break
            near = round(f / STEP) * STEP
            if near in idx and ok[min(f, len(ok) - 1)]:
                r, im = cap.retrieve(); im = im[:, :, 1] if im.ndim == 3 else im; buf[f] = DA.clean(im[:, DA.OFF:DA.OFF + DA.W], f)[0]
            f += 1
            while pend < len(S) and f > S[pend] + HALF:
                finish(pend); pend += 1; lo = S[pend] - HALF if pend < len(S) else 1 << 30
                for g in [g for g in buf if g < lo]: del buf[g]
                if pend % 200 == 0: print(f"{pend}/{len(S)} g {f} {time.time() - t0:.0f}s mean n {nm[:pend].mean():.1f}", flush=True)
        cap.release()
        if part == 0 and f < N0 and f <= last: print("part 0 ended at", f, "expected", N0, flush=True)
    while pend < len(S): finish(pend); pend += 1
    mm.flush(); np.savez(OUT + "hour_meta.npz", g=S, phi=phi[S], n_mean=nm, block=S // 9000); print("frames used", nm.sum(), "samples", len(S), "%.0fs" % (time.time() - t0))
if __name__ == "__main__": main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
