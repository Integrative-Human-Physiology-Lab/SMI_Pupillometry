"""p01: inventory of every LabChart channel / record per subject (all .adicht files in RAW, authoritative one flagged).
usage: python -I p01_inventory.py <outdir>"""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, adi
from common import RAW, SUBJECTS, manifest
out = sys.argv[1]; rows = []
for sub in SUBJECTS:
    auth = manifest(sub)['labchart']['file']
    for fp in sorted(glob.glob(os.path.join(RAW, sub, "*.adicht"))):
        f = adi.read_file(fp); fn = os.path.basename(fp)
        for r in range(f.n_records):
            for c in f.channels:
                n = c.n_samples[r]
                row = dict(subject=sub, file=fn, authoritative=fn == auth, record=r, channel=c.name, units=c.units[r],
                           fs=float(c.fs[r]), n=int(n), dur_s=float(n / c.fs[r]) if n else 0.0)
                if n and fn == auth:
                    x = np.asarray(c.get_data(r + 1), float)
                    fin = np.isfinite(x)
                    row.update(nan_pct=100 * (1 - fin.mean()), p1=float(np.nanpercentile(x, 1)), p50=float(np.nanmedian(x)),
                               p99=float(np.nanpercentile(x, 99)), flat_pct=100 * float(np.mean(np.diff(x[fin]) == 0)) if fin.sum() > 1 else np.nan)
                rows.append(row)
        print(sub, fn, f.n_records, "records", [c.name for c in f.channels], flush=True)
import pandas as pd
pd.DataFrame(rows).to_csv(os.path.join(out, "inventory_channels.csv"), index=False)
