"""which train-only prediction of the start pose / latent codes is best? (chosen on DEV frames)"""
import sys, os; os.environ["DEV"] = os.environ.get("DEV", "1"); TAG = sys.argv[1]; K = sys.argv[2]; sys.argv = ["cs_initdev", TAG, K]
import cs_template as T; from cs_core import *
z = np.load(OUT95 + f"tmpl_{TAG}.npz")
for k in ("U", "B", "PU", "PB"): setattr(T, k, T32(z[k]))
FU, FB = T.fields(); zt, pt = T32(z["z"]), T32(z["p"])
for nm, pi in ((("interp", lambda g: interp_lat(g, pt, TR)),) if os.environ.get("ONLYGP") != "1" else ()) + (("own", lambda g: init_pose(g, pt)),):
    for zn, zi in ((("zinterp", lambda g: interp_lat(g, zt, TR)),) if os.environ.get("ONLYGP") != "1" else ()) + (("zgp", lambda g: gp_lat(g, zt)),):
        print(nm, zn, summ([std_fit(lambda dp, b, _: T.model(*compose(pi(g), dp), zi(g), b, FU, FB), g)[0] for g in HE]), flush=True)
