"""camera_design/cd_power.py -- TASK 3: minimum detectable breathing-locked ellipticity change (80 % power, alpha 0.05) over a 10-min
recording at 12 breaths/min (0.2 Hz), per configuration, from the task-2 noise model of that configuration (synthetic only).

Per-frame measurement y(t) = A sin(2 pi 0.2 t + phi) + leak . nuisance(t) + sigma_w eps(t), with
  sigma_w, leak (yaw, pitch, yaw^2, pitch^2, tx, ty): the corrected-residual decomposition from task 2 (white part + gaze / slip leakage);
  gaze(t): fixational Ornstein-Uhlenbeck per axis (sd 0.4 deg, tau 1 s) + microsaccade steps (1.5/s, 0.3 deg), clipped to +-1 deg;
  slip(t): goggle slip, OU (sd = slip level, tau 60 s); optional breathing-locked slip (B_mm sin 0.2 Hz) = a confound AT the signal frequency;
  frames lost: blinks 15/min x 0.4 s + task-2 dropped frames.
Test: spectral F test, |X(f0)|^2 / mean |X(f_k)|^2 over 20 neighbouring control frequencies (F(2, 40)), robust to coloured noise.
Monte Carlo power vs A; MDE by interpolation at 80 %."""
import sys, os, json, math, glob, numpy as np
from scipy.stats import f as Fdist

def series_noise(fps, T, rng, slip_mm, breath_slip_mm=0.0, breath_gaze_deg=0.0):
    n = int(fps * T); t = np.arange(n) / fps; dt = 1 / fps
    def ou(sd, tau):
        a = math.exp(-dt / tau); e = rng.standard_normal(n) * sd * math.sqrt(1 - a * a); x = np.empty(n); x[0] = rng.normal(0, sd)
        from scipy.signal import lfilter
        return lfilter([1.0], [1.0, -a], e, zi=[x[0] * a])[0]
    g = []
    for _ in range(2):
        x = ou(0.4, 1.0); k = rng.random(n) < 1.5 * dt                       # drift + microsaccade steps (high-passed, 1 s)
        steps = np.cumsum(np.where(k, rng.normal(0, 0.3, n), 0.0)); steps -= np.convolve(steps, np.ones(int(fps)) / int(fps), "same")
        g.append(np.clip(x + steps, -1, 1))
    yaw, pitch = g
    pitch = pitch + breath_gaze_deg * np.sin(2 * np.pi * 0.2 * t)
    tx = ou(slip_mm, 60.0) if slip_mm > 0 else np.zeros(n); ty = (ou(slip_mm, 60.0) if slip_mm > 0 else np.zeros(n)) + breath_slip_mm * np.sin(2 * np.pi * 0.2 * t)
    return t, np.stack([np.ones(n), yaw, pitch, yaw ** 2, pitch ** 2, tx, ty], 1)

def mde(white, leak, fps, drop=0.0, slip_mm=0.0, breath_slip_mm=0.0, breath_gaze_deg=0.0, T=600.0, reps=120, seed=0):
    rng = np.random.default_rng(seed); f0 = 0.2; df = 3.0 / T
    fk = f0 + df * np.r_[-10:0, 1:11]; K = len(fk); thr = Fdist.ppf(0.95, 2, 2 * K)
    L = np.array([leak[k] for k in ("c", "yaw", "pitch", "yaw2", "pitch2", "tx", "ty")]); L[0] = 0.0
    amps = np.array([0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0])   # um
    hits = np.zeros(len(amps)); fa_bias = []
    for r in range(reps):
        t, Z = series_noise(fps, T, rng, slip_mm, breath_slip_mm, breath_gaze_deg)
        n = len(t); keep = np.ones(n, bool)
        for b0 in rng.uniform(0, T, int(T / 4)): keep &= ~((t >= b0) & (t < b0 + 0.4))
        keep &= rng.random(n) >= drop
        base = Z @ L + white * rng.standard_normal(n)
        tt = t[keep]; C0, S0 = np.cos(2 * np.pi * f0 * tt), np.sin(2 * np.pi * f0 * tt)
        Ck = np.cos(2 * np.pi * fk[:, None] * tt[None]); Sk = np.sin(2 * np.pi * fk[:, None] * tt[None])
        nk = keep.sum(); y0 = base[keep] - base[keep].mean()
        ctrl = ((Ck @ y0) ** 2 + (Sk @ y0) ** 2).mean()
        ph = rng.uniform(0, 2 * np.pi); sig = np.sin(2 * np.pi * f0 * tt + ph)
        for i, A in enumerate(amps):
            y = y0 + A * sig
            F = ((C0 @ y) ** 2 + (S0 @ y) ** 2) / ctrl
            hits[i] += F > thr
        fa_bias.append(2 * math.hypot(C0 @ y0, S0 @ y0) / nk)          # amplitude found at 0.2 Hz with no signal (um)
    pw = hits / reps
    j = np.argmax(pw >= 0.8) if (pw >= 0.8).any() else None
    if j is None: m = float("inf")
    elif j == 0: m = 0.0
    else: m = float(np.exp(np.interp(0.8, [pw[j - 1], pw[j]], [np.log(max(amps[j - 1], 1e-4)), np.log(amps[j])])))
    return dict(mde_um=m, alpha_at0=float(pw[0]), power=dict(zip(amps.tolist(), pw.tolist())), null_amp_um_median=float(np.median(fa_bias)))

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]; R = {}
    for fn in sorted(glob.glob(os.path.join(src, "t2__*.json"))):
        d = json.load(open(fn))["res"]; cfg = d["cfg"]; jid = os.path.basename(fn)[:-5]
        slip = float(jid.split("slip")[-1]) if "slip" in jid and "breath" not in jid else 0.0
        bs = 0.02 if "breathslip" in jid else 0.0
        R[jid] = {}
        for meth, mm in d["methods"].items():
            k2 = mm["k2"]; w = k2["white_um"]
            if not np.isfinite(w): continue
            r = mde(w, k2["leak"], cfg["fps"], drop=d["drop_frac"], slip_mm=slip / 2, breath_slip_mm=bs, reps=100)
            R[jid][meth] = dict(fps=cfg["fps"], white_um=w, **r); print(jid, meth, round(r["mde_um"], 4), "um", flush=True)
    json.dump(R, open(out, "w"), indent=1)
