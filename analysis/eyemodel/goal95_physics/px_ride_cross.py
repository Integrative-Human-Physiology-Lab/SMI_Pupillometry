"""second test of PREREG_ride_diameter.md: lid-riding shadow learned from OTHER people, scored on the pupil diameter. usage: px_ride_cross.py"""
import json, warnings; warnings.filterwarnings("ignore"); import px_ride_fit as F; from px_ride_fit import *
REC_ = ("port", "BN_071622L", "DBL", "LUL", "NSL"); NAME = {"port": "BN_070622"}
def data(r):
    z = np.load(DAT + f"ride_prep_{r}.npz"); Z = {k: z[k] for k in z.files}; k = Z["gap"] >= 15; return {n: v[k] for n, v in Z.items()}
def tables(r):
    Z = data(r); st = stretches(Z["i"], Z["g"], Z["P"], Z["R"]); st = [s for s in st if np.ptp(np.percentile(Z["a"][s], [10, 90])) >= 1.5]; T = [stats(Z, s) for s in st]; return (sum(t[0] for t in T), sum(t[1] for t in T), len(T)) if T else None
def picture(r, i): return np.asarray(np.memmap(DAT + ("hour.dat" if r == "port" else f"ride_hour_{r}.dat"), np.uint16, "r").reshape(-1, H, W)[i]).astype(np.float32) / 128
_Z = {}
def one(j):
    r, k, b = j; Z = _Z.setdefault(r, data(r)); im = picture(r, Z["i"][k]); fl = float(np.mean(Z["inner"][k])); S = smap(Z, k, b); St = smap(Z, k, b, (k + len(Z["g"]) // 2) % len(Z["g"])); M = cv2.warpAffine(S, np.float32([[1, 0, 0], [0, -1, 2 * Z["c"][k][1]]]), (W, H), borderMode=cv2.BORDER_REPLICATE); a = (tuple(Z["c"][k]), tuple(Z["ab"][k]), float(Z["ang"][k])); o = {}
    for n, P in dict(raw=im, corr=correct(im, S, fl), shift=correct(im, St, fl), upside=correct(im, M, fl)).items():
        d = detect(u8(np.round(P)), *a)
        for x in d: o[f"{n}|{x}"] = d[x]
    return dict(k=int(k), **o)
if __name__ == "__main__":
    with Pool(3) as p:
        T = dict(zip(REC_, p.map(tables, REC_, chunksize=1))); print("stretches", {r: (t[2] if t else 0) for r, t in T.items()}, flush=True)
        for r in REC_:
            Z = data(r); sc = float(np.median(Z["LR"])) / 386; g = Z["gap"] / sc; lo, op = np.flatnonzero(g < 60), np.flatnonzero(g > 80); print("==", NAME.get(r, r), "low", len(lo), "open", len(op), flush=True)
            if min(len(lo), len(op)) < 10: print("   no data"); continue
            q = [t for n, t in T.items() if n != r and t]; b = solve(sum(t[0] for t in q), sum(t[1] for t in q), 3, .3); th = lambda v: v[np.unique(np.linspace(0, len(v) - 1, 200).astype(int))]; K = np.sort(np.r_[th(lo), th(op)]); R = p.map(one, [(r, int(k), b) for k in K], chunksize=8); np.savez(DAT + f"ride_real_cross_{r}.npz", R=np.array(R, object)); np.savez(DAT + f"ride_prep_cross_{r}.npz", gap=Z["gap"], g=Z["g"], LR=Z["LR"])
