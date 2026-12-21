"""Physiological sanity check of measured pupil-margin profiles (.prf) before they may drive the iris morph.
Same rules as IrisProfileSeries.Check() in IrisMorph.cs (keep in sync):
 1 WITHIN IRIS: every r in [0.5 mm, limbus - 0.5 mm] (limbus 5.85 mm).
 2 SMOOTH IN ANGLE: per frame, residual of r(phi) after a Fourier fit up to k = 8: RMS <= 2 % and max <= 5 % of the mean r.
   A frame fails otherwise; the series fails if > 5 % of frames fail.
 3 NO JUMPS: noise floor = median over frames of the frame-to-frame RMS change of the SHAPE (r minus its mean);
   a jump = shape change > 5 x noise floor, or a mean-radius change faster than 3 mm/s (physiological maximum pupil-radius
   velocity ~2-3 mm/s at light reflex) AND > 5 x its own noise floor. The series fails if any jump occurs.
   Noise floors exclude HELD frames (exactly unchanged = filled by profiles_to_prf.py where no measurement existed).
 4 MEASURED: held frames <= 20 % of the series.
usage: prf_check.py <prf dir> [out.md]"""
import sys, glob, os, struct, numpy as np
LIMB = 5.85; RMIN = 0.5; KMAX = 8; SM_RMS, SM_MAX, SM_FRAC = 0.02, 0.05, 0.05; JUMP_K, VMAX = 5.0, 3.0
def load(p):
    b = open(p, "rb").read(); assert b[:4] == b"PRF1"; nF, nA = struct.unpack("<2i", b[4:12]); off = struct.unpack("<f", b[12:16])[0]
    t = np.frombuffer(b, "<f4", nF, 16); R = np.frombuffer(b, "<f4", nF * nA, 16 + 4 * nF).reshape(nF, nA); return t.astype(float), R.astype(float), off
def check(t, R):
    m = R.mean(1); res = []
    bad_in = (~np.isfinite(R)).any() or R.min() < RMIN or R.max() > LIMB - RMIN
    F = np.fft.rfft(R, axis=1); F[:, KMAX + 1:] = 0; fit = np.fft.irfft(F, R.shape[1], axis=1); e = R - fit
    erms = np.sqrt((e ** 2).mean(1)) / m; emax = np.abs(e).max(1) / m; fs = (erms > SM_RMS) | (emax > SM_MAX); bad_sm = fs.mean() > SM_FRAC
    S = R - m[:, None]; ds = np.sqrt((np.diff(S, axis=0) ** 2).mean(1)); held = ds < 1e-6; nf = np.median(ds[~held]) if (~held).any() else 0; dt = np.diff(t); dm = np.abs(np.diff(m)); nfm = np.median(dm[~held]) if (~held).any() else 0
    js = ds > JUMP_K * nf; jm = (dm / np.maximum(dt, 1e-3) > VMAX) & (dm > JUMP_K * nfm); jumps = np.where(js | jm)[0]
    return dict(within=not bad_in, rmin=R.min(), rmax=R.max(), smooth=not bad_sm, smooth_fail_frac=fs.mean(), erms_med=np.median(erms),
                jumps=len(jumps), jump_t=[round(float(t[j + 1]), 2) for j in jumps[:5]], noise_floor=nf, held=held.mean(), ok=(not bad_in) and (not bad_sm) and len(jumps) == 0 and held.mean() <= 0.2)
d = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else None
rows = ["| profile | frames | r min..max (mm) | within iris | angle residual RMS (median, % r) | frames rough | smooth | held frames | shape noise floor (mm) | jumps (first t, s) | PASS |", "|---|---|---|---|---|---|---|---|---|---|---|"]
npass = 0; fails = []
for p in sorted(glob.glob(os.path.join(d, "*.prf"))):
    t, R, off = load(p); c = check(t, R); n = os.path.basename(p)[:-4]; npass += c["ok"]
    if not c["ok"]: fails.append(n)
    rows.append(f"| {n} | {len(t)} | {c['rmin']:.2f}..{c['rmax']:.2f} | {'ok' if c['within'] else 'FAIL'} | {100 * c['erms_med']:.2f} | {100 * c['smooth_fail_frac']:.0f} % | {'ok' if c['smooth'] else 'FAIL'} | {100 * c['held']:.0f} %{' FAIL' if c['held'] > 0.2 else ''} | {c['noise_floor']:.4f} | {c['jumps']} {c['jump_t'] if c['jumps'] else ''} | {'PASS' if c['ok'] else 'FAIL'} |")
s = "\n".join(rows) + f"\n\n{npass} of {len(rows) - 2} profiles pass. Failing: {', '.join(fails) if fails else 'none'}\n"
print(s)
if out: open(out, "w").write(s)
