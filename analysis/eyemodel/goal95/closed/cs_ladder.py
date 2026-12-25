"""Final scoring of a saved strand model on the 17 standard frames, creep, tiles, layers. usage: cs_ladder.py TAG [sets: std,z,tile,parts,creep]"""
from cs_eval import *
TAG = sys.argv[1]; W_ = (sys.argv[2] if len(sys.argv) > 2 else "std,z,tile,parts,creep").split(","); M = load_model(TAG); res = {}
if "std" in W_: res["std"] = evaluate(M, TAG + "_L", ("std",))["std"]
if "z" in W_: res["std+z"] = evaluate(M, TAG + "_L", ("std+z",))["std+z"]
if "tile" in W_: res["tile"] = evaluate(M, TAG + "_L", ("tile",))["tile"]
if "parts" in W_:
    u, l = M.up, M.lo
    for nm, a, b in (("upper_only", u, None), ("lower_only", None, l), ("same_bg_lashes_removed", None, None)): M.up, M.lo = a, b; res[nm] = evaluate(M, TAG + "_" + nm, ("std",), save=False)["std"]
    M.up, M.lo = u, l
if "creep" in W_:
    zc = np.load(OUT95 + "frames_creep.npz"); F = M.fields(); R = []
    import cs_core as C
    for k, g in enumerate(zc["g"]):
        g = int(g); C.obsT[g] = T32(zc["I"][k]); C.mskT[g] = T32(zc["M"][k]); C.ix[g] = 0; I0, M0 = C.IA[0].copy(), C.MA[0].copy(); C.IA[0] = zc["I"][k]; C.MA[0] = zc["M"][k]; p0, zz = INITF(M, g)
        R.append(C.std_fit(lambda dp, bb, _: M.render(*compose(p0, dp), zz, bb, F), g)[0]); C.IA[0] = I0; C.MA[0] = M0
    res["creep"] = summ(R); print("creep", res["creep"], flush=True)
res["n"] = [0 if S is None else len(S.c) for S in (M.up, M.lo)]; json.dump(res, open(OUT95 + f"ladder_{TAG}.json", "w"), indent=1); print(json.dumps({k: (v["hp_r"] if isinstance(v, dict) else v) for k, v in res.items()}))
