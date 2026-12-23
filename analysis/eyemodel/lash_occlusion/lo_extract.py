"""LASH_OCCLUSION step 2a: data-driven thin-dark-band scores in the +-15 px annulus around the fitted pupil boundary, on
every analysis-of-record frame (s90 frame selection; FINALFIX profiles/centre; s90border lid). Per frame and angle:
vout (best non-tangential valley score over d = +3..+15 px outside the boundary), vin (-12..-3), vext (+16..+35, same
orientation/scale), ori, scale, rin (bright line on the pupil side, grey), rori, pup/iris grey levels, lid (angle in the lid region: edge or +15 px point above border + 45 px), rfit.
usage: python lo_extract.py <subject> <LEFT|RIGHT>  -> LASH_OCCLUSION/bands/<subject>_<eye>.npy"""
import sys, os, time, numpy as np, cv2
cv2.setNumThreads(1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lo_common as L
sub, eye = sys.argv[1], sys.argv[2]; os.makedirs(L.OUT + "/bands", exist_ok=True)
D = L.load_record(sub, eye); res = {}; t0 = time.time()
for c, i, x, g in L.frames(sub, eye):
    d = D[c]; n = len(d['x'])
    if c not in res:
        res[c] = dict(x=d['x'], **{k: np.full((n, 360), np.nan, np.float16) for k in ('vout', 'vin', 'vext', 'ori', 'scale', 'rin', 'rori', 'pup', 'iris')},
                      lid=np.zeros((n, 360), bool), glint=np.zeros((n, 360), bool), rfit=np.full((n, 360), np.nan, np.float32), xok=np.zeros(n, bool), has_border=np.zeros(n, bool))
    r = res[c]
    if i >= n: continue
    r['xok'][i] = abs(x - d['x'][i]) < 1e-6
    cx, cy = d['C'][i, :2]
    if not np.isfinite(cx): continue
    rf = L.fit_boundary(d['RG'][i], d['RI'][i])
    if rf is None: continue
    o = L.valley_annulus(g, cx, cy, rf)
    for k in ('vout', 'vin', 'vext', 'ori', 'scale', 'rin', 'rori', 'pup', 'iris'): r[k][i] = o[k]
    bd = d['border'][i] if d['border'] is not None else None
    r['has_border'][i] = bd is not None and np.all(np.isfinite(bd))
    r['lid'][i] = L.lid_region(cx, cy, rf, bd); r['rfit'][i] = rf; r['glint'][i] = o['glint']
for c, r in res.items():
    print(sub, eye, c, "frames", len(r['x']), "x identical", bool(r['xok'].all()), "measured %.3f" % np.isfinite(r['vout'][:, 0]).mean(), flush=True)
np.save("%s/bands/%s_%s.npy" % (L.OUT, sub, eye), res, allow_pickle=True)
print("done %.0f s" % (time.time() - t0))
