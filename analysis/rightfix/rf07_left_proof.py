"""RIGHT_EYE_FIX step 7: LEFT eye, v2 (decoded index) vs v1 (round index), same corrected GUI: which blocks are bit-identical,
and are the differing blocks exactly the windows rf02 predicted (half-frame seek: blink flag and/or SAM lower-lid lookup moved
by one frame)? Per differing block: frames whose profile changed, blink-mask changes, median |dR| on changed angles.
usage: python rf07_left_proof.py <v1 dir> <v2 dir> <prim> <alt> [subjects...] -> printed (and appended to left_proof.txt)"""
import sys, os, glob, json, numpy as np
V1, V2, PRIM, ALT = sys.argv[1:5]; SUBS = sys.argv[5:]
X = "D:/Komisaruk_Lab/Iris Study/FINALFIX/RIGHT_EYE_FIX"; SV = json.load(open(X + "/survey.json"))
pred = {}
for r in SV:
    if r['eye'] == 'LEFT': pred.setdefault((r['sub'], r['block']), []).append(r)
eq = lambda a, b: a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
L = ["== %s vs %s (%s, %s)" % (os.path.basename(V1), os.path.basename(V2), PRIM, ALT)]; tot = dict(blocks=0, identical=0, pred_change=0, diff_pred=0, diff_unpred=0)
for f2 in sorted(glob.glob(V2 + "/" + PRIM + "/*_windows.npy")):
    sub = os.path.basename(f2)[:-12]
    if SUBS and sub not in SUBS: continue
    W1 = {m: np.load("%s/%s/%s_windows.npy" % (V1, m, sub), allow_pickle=True).item() for m in (PRIM, ALT)}
    W2 = {m: np.load("%s/%s/%s_windows.npy" % (V2, m, sub), allow_pickle=True).item() for m in (PRIM, ALT)}
    for c in W2[PRIM]:
        tot['blocks'] += 1
        same = all(eq(W1[m][c]['R'], W2[m][c]['R']) and eq(W1[m][c]['C'], W2[m][c]['C']) and eq(W1[m][c]['x'], W2[m][c]['x']) for m in (PRIM, ALT))
        # the block s90 kept (duplicate names: the last one) -> the survey row with the same window length
        pr = [r for r in pred.get((sub, c), []) if r['offset_first'] or r['offset_last'] or r.get('sam_diff', 0) or r.get('kept', 0) or r.get('dropped', 0)]
        p_change = bool(pr); tot['pred_change'] += p_change
        if same: tot['identical'] += 1; L.append("%-12s %-11s bit-identical (predicted change: %s)" % (sub, c, p_change)); continue
        tot['diff_pred' if p_change else 'diff_unpred'] += 1
        R1, R2 = W1[PRIM][c]['R'], W2[PRIM][c]['R']; m1, m2 = np.isfinite(R1).any(1), np.isfinite(R2).any(1)
        d = np.abs(R2 - R1); ch = (np.nan_to_num(d) > 0).any(1) | (m1 != m2)
        L.append("%-12s %-11s DIFFERS (predicted: %s; %s) | frames changed %d/%d | valid->blank %d, blank->valid %d | median |dR| on changed angles %.3f px" % (
            sub, c, p_change, "; ".join("sam_diff %s kept %s dropped %s off %d" % (r.get('sam_diff'), r.get('kept'), r.get('dropped'), r['offset_first']) for r in pr),
            ch.sum(), len(ch), (m1 & ~m2).sum(), (~m1 & m2).sum(), np.nanmedian(d[np.nan_to_num(d) > 0]) if (np.nan_to_num(d) > 0).any() else 0))
L.append("TOTAL %s" % tot); print("\n".join(L)); open(X + "/left_proof.txt", "a").write("\n".join(L) + "\n")
