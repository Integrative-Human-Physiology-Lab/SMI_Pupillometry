"""RIGHT_EYE_FIX step 5: re-derive the v1 (round(t*fps) blink index) result from a v2 run's diagnostic file, and check it.
For LOWER=off runs (all RIGHT-eye runs) v1 and v2 differ ONLY in which frames the blink mask blanks (detector state, carried
ellipse and every measurement are computed on every frame regardless of the flag). So
   v2 output  == diag masked with isb_v2      (sanity: must be bit-identical)
   v1 output  == diag masked with isb_v1      (checked against the real v1 run FINALFIX2_RIGHT_v1index where both exist)
usage: python rf05_derive_v1.py <v2 dir> <prim method> <alt method> <out dir for derived v1> [real v1 dir to compare]
e.g.   FINALFIX2_RIGHT gradient intensity FINALFIX2_RIGHT_v1derived FINALFIX2_RIGHT_v1index"""
import sys, os, glob, numpy as np
V2, PRIM, ALT, OUTD = sys.argv[1:5]; REAL = sys.argv[5] if len(sys.argv) > 5 else None
eq = lambda a, b: a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
for fd in sorted(glob.glob(V2 + "/_diag/*_diag.npy")):
    sub = os.path.basename(fd)[:-9]; D = np.load(fd, allow_pickle=True).item()
    W2 = {m: np.load("%s/%s/%s_windows.npy" % (V2, m, sub), allow_pickle=True).item() for m in (PRIM, ALT)}
    out = {PRIM: {}, ALT: {}}; ok2 = ok1 = 0; nb = 0; msg = []
    for c, d in D.items():
        for m, key in ((PRIM, 'Rp'), (ALT, 'Ra')):
            R2 = np.where(d['isb_v2'][:, None], np.nan, d[key]); C2 = np.where(d['isb_v2'][:, None], [np.nan, np.nan, 0.0], d['C'])
            ok2 += eq(R2, W2[m][c]['R']) and eq(C2, W2[m][c]['C'])
            R1 = np.where(d['isb_v1'][:, None], np.nan, d[key]); C1 = np.where(d['isb_v1'][:, None], [np.nan, np.nan, 0.0], d['C'])
            out[m][c] = dict(x=W2[m][c]['x'], R=R1, C=C1, block=W2[m][c]['block'])
        nb += 1
    for m in out:
        os.makedirs("%s/%s" % (OUTD, m), exist_ok=True); np.save("%s/%s/%s_windows.npy" % (OUTD, m, sub), out[m], allow_pickle=True)
    line = "%s: blocks %d | v2 output == diag masked by isb_v2: %d/%d" % (sub, nb, ok2, 2 * nb)
    if REAL and os.path.exists("%s/%s/%s_windows.npy" % (REAL, PRIM, sub)):
        for m in out:
            Wr = np.load("%s/%s/%s_windows.npy" % (REAL, m, sub), allow_pickle=True).item()
            ok1 += sum(eq(out[m][c]['R'], Wr[c]['R']) and eq(out[m][c]['C'], Wr[c]['C']) and eq(out[m][c]['x'], Wr[c]['x']) for c in out[m] if c in Wr)
        line += " | derived v1 == real v1 run: %d/%d" % (ok1, 2 * nb)
    print(line, flush=True)
