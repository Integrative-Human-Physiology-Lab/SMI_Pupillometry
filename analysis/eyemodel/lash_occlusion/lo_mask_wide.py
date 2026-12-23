"""variant ANY5: crossed angles (ANY) dilated by +-W deg (default 5; the record boundary steps over several degrees around a
lash, e.g. WT left) -> masked copies for the models. usage: python lo_mask_wide.py TAG [W]"""
import sys, os, glob, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lo_common as L
TAG = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 5
X = np.load("%s/crossings_%s.npy" % (L.OUT, TAG), allow_pickle=True).item(); base = "%s/masked_ANY%d_%s" % (L.OUT, W, TAG); nm = []
def dil(M, w):
    out = M.copy()
    for s in range(1, w + 1): out |= np.roll(M, s, 1) | np.roll(M, -s, 1)
    return out
for eye in ("LEFT", "RIGHT"):
    for pre, meth in (("FINALFIX", "gradient"), ("FINALFIX", "intensity"), ("LOGGRADFIX", "loggrad")):
        for wf in glob.glob("%s/%s_%s/%s_gated/*_windows.npy" % (L.FFX, pre, eye, meth)):
            sub = os.path.basename(wf).split("_windows")[0]; Wd = np.load(wf, allow_pickle=True).item()
            for c, v in Wd.items():
                Xc = X.get("%s|%s|%s" % (sub, eye, c))
                if Xc is None: continue
                b = np.isfinite(v['R']).sum(); v['R'] = np.where(dil(Xc['any'], W), np.nan, v['R']); nm.append((b - np.isfinite(v['R']).sum()) / max(b, 1))
            od = "%s/%s_%s/%s_gated" % (base, pre, eye, meth); os.makedirs(od, exist_ok=True); np.save("%s/%s_windows.npy" % (od, sub), Wd, allow_pickle=True)
print("masked ANY +-%d deg: %.3f %% of valid record points (mean over blocks; max %.2f %%) -> %s" % (W, 100 * np.mean(nm), 100 * np.max(nm), base))
