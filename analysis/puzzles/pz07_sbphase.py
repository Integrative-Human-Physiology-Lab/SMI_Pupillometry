"""Puzzle 7(d): respiratory phase inside the SLOW BREATHING blocks (PHYSIO's phiall blanks them) and in Start Baseline,
built exactly like p08: the session's own reference (PHYSIO/breathing/<sub>.json 'ref': EDR, or PP for KC/ML) on a 10-Hz
LabChart grid, oriented with p08's polarity sign, band-passed (Butterworth 2, filtfilt per finite run >= 30 s), Hilbert phase,
samples with envelope < 0.3 x median dropped. Slow Breathing: 0.05-0.16 Hz (paced 0.1 Hz); Start Baseline: p08's own band.
Also an RSA-referenced phase (band-passed HR, same bands; inspiration = HR rising) for the sensitivity check.
usage: python -I pz07_sbphase.py -> PUZZLES/p7/sbphase_<sub>.npz (grid_<rec>, phi_<rec>, phiHR_<rec>, block masks)"""
import sys, os, json, numpy as np
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/physio")
from p03_trials import load, gap_interp
from p08_breathing import runs_filter, runs_hilbert, FS
from common import baseline_blocks
PH = "D:/Komisaruk_Lab/Iris Study/PHYSIO/breathing/"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p7/"
SUBS = ["BN_070622", "BN_071622", "CL_06012022", "DB_070922", "KC_070222", "LU_070622", "ML_070222", "NS_071322", "WT_05182022"]
for sub in SUBS:
    J = json.load(open(PH + sub + ".json")); ref = J['ref']; sgn = -1.0 if J['polarity']['flipped'] else 1.0; band0 = J['band']; out = {}
    for b in baseline_blocks(sub):
        rec = b['record']; D = load(sub, rec)
        if D is None: continue
        g = np.arange(max(0, b['start'] - 30), b['end'] + 30, 1 / FS)
        x = gap_interp(D['edr_t'], D['edr'], g) if ref == 'EDR' else gap_interp(D['bp_t'], D['sbp'] - D['dbp'], g, maxgap=5.0)
        hr = gap_interp(D['rr_t'], D['hr'], g)
        lo, hi = (0.05, 0.16) if b['name'] == 'Slow Breathing' else tuple(band0)
        p, e = runs_hilbert(sgn * runs_filter(x, lo, hi)); p[e < 0.3 * np.nanmedian(e)] = np.nan
        ph, eh = runs_hilbert(runs_filter(hr, lo, hi)); ph[eh < 0.3 * np.nanmedian(eh)] = np.nan
        k = "%s_%d_%.0f" % (b['name'].replace(' ', ''), rec, b['start'])
        out["grid_" + k] = g; out["phi_" + k] = p; out["phiHR_" + k] = ph; out["blk_" + k] = np.array([rec, b['start'], b['end']])
    np.savez_compressed(OUT + "sbphase_%s.npz" % sub, **out); print(sub, ref, sorted(k for k in out if k.startswith('blk_')), flush=True)
