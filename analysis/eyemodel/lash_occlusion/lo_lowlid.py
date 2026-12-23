"""spec for the 'lowest lid' check: per subject-eye, the analysis frame with the LOWEST lid border (s90border open_px, smallest)
among frames with >= 180 valid gradient angles, no blink flag; crop centred on the top of the pupil (270 deg).
Lashes hang lowest over the pupil there. usage: python lo_lowlid.py TAG out_spec.json"""
import sys, json, numpy as np; sys.path.insert(0, "."); import lo_common as L
X = np.load(L.OUT + "/crossings_%s.npy" % sys.argv[1], allow_pickle=True).item(); spec = []
for sub in L.SUBS:
    for eye in ("LEFT", "RIGHT"):
        try: D = L.load_record(sub, eye); B = np.load("%s/%s_%s.npy" % (L.BORDER, sub, eye), allow_pickle=True).item()
        except FileNotFoundError: continue
        best = None
        for c, d in D.items():
            b = B[c]; ci = {k: i for i, k in enumerate(b['cols'])}; op = b['M'][:, ci['open_px']]; bl = np.nan_to_num(b['M'][:, ci['blink']])
            okf = (np.isfinite(d['RG']).sum(1) >= 180) & np.isfinite(op) & (bl < 1)
            for i in np.where(okf)[0]:
                if best is None or op[i] < best[0]: best = (op[i], c, int(i))
        if best is None: continue
        op, c, i = best; Xc = X.get("%s|%s|%s" % (sub, eye, c))
        spec.append(dict(sub=sub, eye=eye, cond=c, i=i, k=270, crossed=[int(q) for q in np.where(Xc['any'][i])[0]] if Xc is not None else [],
                         title="%s %s %s f%d lid %.0f px above centre" % (sub[:2] + sub[3:5], eye[0], c, i, op)))
json.dump(spec, open(sys.argv[2], "w")); print(len(spec))
