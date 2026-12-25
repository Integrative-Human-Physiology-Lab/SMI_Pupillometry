"""positive control of the hole test: the shadow box is replaced by share x (hole map cast by a known light and height) + rest (the real box of the moment); same search and nulls."""
import sys, warnings; warnings.filterwarnings("ignore"); src = open("px_holes.py").read(); sh = float(sys.argv[1]); LN_, HS_ = sys.argv[2], eval(sys.argv[3]); sys.argv = ["px_holes.py", "holes"]
hook = '''        zs = lambda v: (v - v.mean()) / v.std(); cov = {}
        for m in MS: f = F0[m]; Y, ok = material(m, f, P_[f][0], LG["%s"], %r, BOX + tipof(m, f)); q, inb = view(m, f, P_[f][0], Y); v = samp(D[m], q); v[~(ok & inb)] = v[ok & inb].mean(); cov[m] = (ok & inb).mean().round(2); SH[m] = %f * zs(v) + np.sqrt(1 - %f ** 2) * zs(SH[m][::-1])
        print("PLANTED %s %r share %.2f", cov)
''' % (LN_, HS_, sh, sh, LN_, HS_, sh)
k = src.index('        print("likeness between moments'); src = src[:k] + hook + src[k:]; src = src.replace('"holes.npz"', '"holes_plant.npz"').replace('"holes_test.json"', '"holes_plant_test.json"').replace('"holes_predicted_top.json"', '"holes_plant_top.json"'); exec(compile(src, "px_holes_plant", "exec"))
