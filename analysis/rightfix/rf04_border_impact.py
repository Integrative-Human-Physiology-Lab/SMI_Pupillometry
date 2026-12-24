"""RIGHT_EYE_FIX step 4 (flag_stored = s90lid's blink column as stored; flag_v1_now = v1 index on the CURRENT calib cache): what the v1 blink index did to the lid covariate (LID_COVARIATE/s90border, built on s90lid's v1 blink
column). s90border uses the blink flag only in its temporal-consistency pass: frames within +-2 samples of a flagged blink
are not checked and not used as neighbours; a checked frame > 30 px from its open neighbours' median is re-searched
('relocated'). Here, per subject-eye: the v2 (decoded-index) blink flags of the same frames (no decoding: index from the
PTS list, as rf02), and how many frames' eligibility changes, how many relocated frames would not have been eligible /
had a v2-blink neighbour, and how many v2-valid frames (not v2-blink) carry a relocated border.
-> FINALFIX/RIGHT_EYE_FIX/border_impact.txt"""
import sys, os, json, glob, numpy as np
A = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis"; sys.path.insert(0, A)
import frametime as ft
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
B = "D:/Komisaruk_Lab/Iris Study/LID_COVARIATE/s90border"; OUT = "D:/Komisaruk_Lab/Iris Study/FINALFIX/RIGHT_EYE_FIX"
san = lambda s: "".join(c if c.isalnum() else "_" for c in s); L = []; TOT = {}
T0 = dict(frames=0, flag_stored=0, flag_v1_now=0, stored_vs_v1now=0, v1now_vs_v2=0, flag_v1=0, flag_v2=0, elig_changed=0, relocated=0, reloc_inelig_v2=0, reloc_nb_v2blink=0, v2valid_reloc_suspect=0)
for fb in sorted(glob.glob(B + "/*_*.npy")):
    sub, eye = os.path.basename(fb)[:-4].rsplit("_", 1); D = np.load(fb, allow_pickle=True).item(); M = json.load(open(MAN + "/" + sub + ".json"))
    for R in [r for r in M['recordings'] if r['eye'] == eye and r['blocks']]:
        fps = R['fps']; STEP = int(round(fps / 5))
        for b in R['blocks']:
            if b['name'] not in D: continue
            v = D[b['name']]; Mt = v['M']; ci = {k: i for i, k in enumerate(v['cols'])}
            on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
            x = v['x']; t = b['label_frame'] / fps + (x - b['label_s'])          # joined nominal time of each sample
            f2 = np.zeros(len(x), bool); f1c = np.zeros(len(x), bool)
            for p in R['parts']:
                m = (t >= p['first_frame'] / fps - 1e-9) & (t < (p['first_frame'] + p['frames']) / fps)
                if not m.any(): continue
                cc = glob.glob(A + "/_cache/calib_" + san(p['file']) + "_*.npz")
                if not cc: continue
                bl = np.load(cc[0])['blink']; pts = ft.pts_list(os.path.join(RAW, sub, p['file']), p['frames'])
                j = np.where(m)[0]; a = t[j[0]]; i0 = ft.first_index_at(pts, float("%.6f" % (a - p['first_frame'] / fps)))
                idx = i0 + (j - j[0]) * STEP; ok = idx < len(bl); f2[j[ok]] = bl[idx[ok]] >= 1
                fr1 = np.round((t[j] - p['first_frame'] / fps) * fps).astype(int); ok1 = fr1 < len(bl); f1c[j[ok1]] = bl[fr1[ok1]] >= 1   # v1 index, current cache
            f1 = np.nan_to_num(Mt[:, ci['blink']]) >= 1
            nb1 = np.convolve(f1.astype(int), np.ones(5, int), "same") > 0; nb2 = np.convolve(f2.astype(int), np.ones(5, int), "same") > 0
            fin = np.isfinite(Mt[:, ci['ba']]); e1, e2 = fin & ~nb1, fin & ~nb2
            rel = np.nan_to_num(Mt[:, ci['relocated']]) == 1
            nbr_bl = np.array([f2[max(k - 3, 0):k + 4].any() for k in range(len(x))])
            r = dict(frames=len(x), flag_stored=int(f1.sum()), flag_v1_now=int(f1c.sum()), stored_vs_v1now=int((f1 != f1c).sum()), v1now_vs_v2=int((f1c != f2).sum()), flag_v1=int(f1.sum()), flag_v2=int(f2.sum()), elig_changed=int((e1 != e2).sum()), relocated=int(rel.sum()),
                     reloc_inelig_v2=int((rel & ~e2).sum()), reloc_nb_v2blink=int((rel & nbr_bl & e2).sum()), v2valid_reloc_suspect=int((rel & ~f2 & (~e2 | nbr_bl)).sum()))
            tot = TOT.setdefault(eye, dict(T0))
            for k_ in tot: tot[k_] += r[k_]
            L.append("%-12s %-5s %-11s %s" % (sub, eye, b['name'], r))
for eye in TOT: L.append("TOTAL %s %s" % (eye, TOT[eye]))
open(OUT + "/border_impact.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L[-20:]))
