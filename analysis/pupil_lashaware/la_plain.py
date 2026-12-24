"""the PLAIN posterior (pupil_posterior's pp_run, unchanged code) on the new injection configs of la_data, written under
PUPIL_LASHAWARE/runs/<window>/plain/ (the plain orig run's ref.json / ref_rho0.npy are copied there, so every config shares
its C*, band placement, tau and hyperparameters, exactly as in PUPIL_POSTERIOR). usage: python la_plain.py <window> <cfg>"""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import os, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import la_data as LD, pp_data as D, pp_run as RN
key, cfg = sys.argv[1], sys.argv[2]
RN.RUNS = "D:/Komisaruk_Lab/Iris Study/PUPIL_LASHAWARE/runs_plain"; od = "%s/%s" % (RN.RUNS, key); os.makedirs(od, exist_ok=True)
for f in ("ref.json", "ref_rho0.npy"): shutil.copy("%s/runs/%s/%s" % (D.OUT, key, f), od)
D.frames = LD.frames
RN.run(key, cfg)
