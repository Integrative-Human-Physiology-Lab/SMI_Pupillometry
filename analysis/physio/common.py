"""Shared paths and LabChart access for the physiology analysis (Iris study).
RAW is read-only: files are opened for reading through adi-reader only."""
import json, os, glob
import numpy as np

RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"
OUT = "D:/Komisaruk_Lab/Iris Study/PHYSIO"
FINALFIX = "D:/Komisaruk_Lab/Iris Study/FINALFIX"
SUBJECTS = ["BN_070622", "BN_071622", "CL_06012022", "DB_070922", "KC_070222", "LU_070622",
            "ML_070222", "NS_071322", "ON_071622_noeyes", "WT_05182022"]
LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']


def manifest(sub):
    return json.load(open(os.path.join(MAN, sub + ".json")))


def adicht_path(sub):
    return os.path.join(RAW, sub, manifest(sub)['labchart']['file'])


def open_adi(sub):
    import adi
    return adi.read_file(adicht_path(sub))


def chan(f, name):
    for c in f.channels:
        if c.name.strip().lower() == name.lower():
            return c
    return None


def get(f, name, rec):
    """(signal, fs) for channel `name`, record index `rec` (0-based, as in the manifests)."""
    c = chan(f, name)
    if c is None or c.n_samples[rec] == 0:
        return None, None
    return np.asarray(c.get_data(rec + 1), float), float(c.fs[rec])


def _block_rule(b):
    on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
    off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on + 20)
    return dict(record=b['record'], label=b['label_s'], on=on, off=off,
                on_imputed=b['stim_on_s'] is None, off_imputed=b['stim_off_s'] is None)


def trial_windows(sub):
    """Stimulus trials EXACTLY as the analysis of record used them: the block dicts stored in
    FINALFIX_LEFT/gradient_gated/<sub>_windows.npy, with s90_final.py's rule
    on = stim_on_s, else label_s+3; off = stim_off_s, else end_s, else on+20 (LabChart record time, s).
    Rest = on-15..on-1 (s57). For a session without video (ON_071622_noeyes) the same rule is applied to the
    LabChart comments, the same way recording_manifest.py builds blocks (last block of a name wins, as in s90)."""
    fp = os.path.join(FINALFIX, "FINALFIX_LEFT", "gradient_gated", sub + "_windows.npy")
    if os.path.exists(fp):
        d = np.load(fp, allow_pickle=True).item()
        return {k: _block_rule(v['block']) for k, v in d.items() if k in LABELS}
    M = manifest(sub); T = {}
    for r in M['labchart']['records']:
        cms = r['comments']
        for i, (t, x) in enumerate(cms):
            if x not in LABELS: continue
            nxt = cms[i + 1:i + 10]
            end = next((t2 for t2, x2 in nxt if 'End Task' in x2), None)
            if end is not None: nxt = [(t2, x2) for t2, x2 in nxt if t2 <= end]
            if end is None: end = t + 60
            on = next((t2 for t2, x2 in nxt if 'Start Stim' in x2 or 'Stimulus Start' in x2), None)
            off = next((t2 for t2, x2 in nxt if 'Stop Stim' in x2 or 'Stimulus End' in x2), None)
            T[x] = _block_rule(dict(record=r['record'], label_s=t, end_s=end, stim_on_s=on, stim_off_s=off))
    return T


def baseline_blocks(sub):
    """Start Baseline / Slow Breathing blocks (label .. End Task) from the LabChart comments (all occurrences)."""
    M = manifest(sub); out = []
    for r in M['labchart']['records']:
        cms = r['comments']
        for i, (t, x) in enumerate(cms):
            if x not in ('Start Baseline', 'Slow Breathing'): continue
            end = next((t2 for t2, x2 in cms[i + 1:i + 6] if 'End Task' in x2), None)
            if end is None: end = t + (360 if 'Slow' in x else 300)
            out.append(dict(name=x, record=r['record'], start=t, end=end))
    return out
