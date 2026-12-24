"""GLINT_SHAPE step 11 (exploratory, PRESPEC_TEARFILM.md): blink rate and inter-blink glint-quality slope, rest vs stim, per trial.
Trial windows from PHYSIO/trials.csv (rest = on-15..on-1, stim = on..off, LabChart record time); video frame of LabChart time x =
label_frame + (x - label_s) * fps, from FINALFIX_LEFT/gradient_gated/<subject>_windows.npy (LEFT video).
Usage: imported by the report (gs12_report.py)."""
import numpy as np, json, csv
FIN = "D:/Komisaruk_Lab/Iris Study/FINALFIX/FINALFIX_LEFT/gradient_gated/"
TR = "D:/Komisaruk_Lab/Iris Study/PHYSIO/trials.csv"

def windows(subject, fps):
    d = np.load(FIN + subject + "_windows.npy", allow_pickle=True).item(); out = []
    f = lambda x: float(x) if x not in ("", None) else np.nan
    for r in csv.DictReader(open(TR)):
        if r["subject"] != subject: continue
        b = d.get(r["cond"], {}).get("block")
        if b is None or b.get("label_frame") is None: continue
        fr = lambda x: int(round(b["label_frame"] + (x - b["label_s"]) * fps))
        on, off = f(r["on"]), f(r["off"])
        out.append(dict(cond=r["cond"], rest=(fr(on - 15), fr(on - 1)), stim=(fr(on), fr(off)), d_hr=f(r["d_hr"]), d_map=f(r["d_map"]), d_rmssd=f(r["d_rmssd"])))
    return out

def per_window(events, ibis, slope, w):
    a, b = w; dur = (b - a) / 30.0
    nb = sum(1 for e in events if e["kind"] in ("full", "partial") and a <= e["start_f"] < b)
    sl = [s for (s0, e0), s in zip(ibis, slope) if a <= s0 < b and np.isfinite(s)]
    return nb / dur * 60, (np.mean(sl) if sl else np.nan), len(sl)
