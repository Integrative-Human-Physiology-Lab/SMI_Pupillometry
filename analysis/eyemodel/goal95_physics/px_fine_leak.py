"""eye-motion leak check of the OPEN fine map, rigid law, 10 shifted + 10 shuffled lids"""
import px_fine_check as K; from px_fine_check import *
def job(j):
    tag, seed = j; c = ctx(); Z, G = c["Z"], c["G"]
    if "VL" not in c: c["VL"] = deleak(Z)
    ch = None if seed is None else chmap(Z, seed); F = np.array([hp(*fit(*system(Z, G, S, (0, 0), ch, c["VL"])[:3])) for S in parts(c["blk"])]); return tag, stats_(F), F.astype(np.float32)
if __name__ == "__main__":
    J = [("real", None)] + [(f"shift{k}", 500 + k) for k in range(10)] + [(f"perm{k}", 1500 + k) for k in range(10)]; R = {}
    with Pool(2) as p:
        for t, s, F in p.imap(job, J):
            R[t] = s
            if t == "real": np.savez(DAT + "fine_map_real_leakfree.npz", F=F)
    o = {k: dict(real=round(R["real"][k], 3), mirror=round(R["real"].get(k + "|mirror", np.nan), 3), shift_max=round(max(R[f"shift{q}"][k] for q in range(10)), 3), perm_max=round(max(R[f"perm{q}"][k] for q in range(10)), 3)) for k in SEL}; json.dump(o, open(OUT + "fine_leak_open.json", "w"), indent=1); print(json.dumps(o))
