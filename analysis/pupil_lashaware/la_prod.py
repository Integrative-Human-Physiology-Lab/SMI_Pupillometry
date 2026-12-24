"""PUPIL_LASHAWARE production: the lash-aware pupil-boundary posterior on every analysis frame of the corrected record.

usage: python la_prod.py <subject> <LEFT|RIGHT> [--plain-block "L Scratch"]
Corrected record = FINALFIX2v2_LEFT (left) / FINALFIX2_RIGHT (right) (FINALFIX/RIGHT_EYE_FIX.md). Frames: every analysis
frame of every block window (on - 16 s .. off + 1 s at 5 Hz), decoded with EXACTLY s90_final_v2's command (ffmpeg -ss/-t on each
part, select every STEP-th, gray) so analysis frame i is the record's row i (asserted: same row count as the record). Blink flags:
the calibration cache at the DECODED index (analysis/frametime.py: first frame with PTS >= ss, + k*STEP), as s90_final_v2.
No condition effects or statistics are computed here (the pre-specified re-analysis is awaiting Valentin and Barry).

Per block: dark-blob locator -> C* (block median) and band placement; lid border = s90border rows; per frame the data-driven
strands (neighbours = the adjacent analysis frames, 200 ms) and the lash-aware tables; tau from the subject-eye's REST frames of
all blocks (temporal calibration at lag 1 analysis frame, k <= 2 removed); hyperparameters: all groups by marginal likelihood on
the L Scratch block, then size (sd0, tc0) refitted per block (the light blocks change size fast); MCMC per frame as pupil_posterior but 450 steps (150 burn-in) instead of 700 / 200 (cost).
--plain-block: the plain posterior on that block too (same frames, same C* / placement / tau procedure), for the comparison."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import os, sys, json, glob, time, subprocess, warnings, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
import torch; torch.set_num_threads(4)
warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import la_model as LM, la_strands as LS, la_render as LR
import pp_data as D, pp_model as PM, pp_occluders as OC, pp_run as RN
import frametime as FT

OUT = "D:/Komisaruk_Lab/Iris Study/PUPIL_LASHAWARE/prod"
REC = {"LEFT": "D:/Komisaruk_Lab/Iris Study/FINALFIX/FINALFIX2v2_LEFT", "RIGHT": "D:/Komisaruk_Lab/Iris Study/FINALFIX/FINALFIX2_RIGHT"}
REPO = os.path.dirname(os.path.dirname(HERE))

def san(s): return "".join(c if c.isalnum() else "_" for c in s)

def blinks(fname):
    c = glob.glob(REPO + "/analysis/_cache/calib_" + san(fname) + "_*.npz")
    return np.load(c[0])['blink'] if c else None

def decode_block(sub, eye, bname, label_s=None):
    """analysis frames of one block, as s90_final_v2 decodes them -> (frames uint8 (n, 1080, W), blink flags, x).
    label_s: the record's own block label (a manifest can list a block name twice, e.g. ML_070222 Deep Breath; s90 keeps the LAST)"""
    M = json.load(open(os.path.join(D.MAN, sub + ".json")))
    for R in M['recordings']:
        if R['eye'] != eye or not R['blocks']: continue
        for b in R['blocks']:
            if b['name'] != bname or not b['on_video']: continue
            if label_s is not None and abs(b['label_s'] - label_s) > 1e-6: continue
            fps = R['fps']; STEP = int(round(fps / 5))
            on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
            off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on + 20)
            v0, v1 = b['label_frame'] / fps + (on - 16 - b['label_s']), b['label_frame'] / fps + (off + 1 - b['label_s'])
            Fs, BL, T = [], [], []
            for p in R['parts']:
                a, e = max(v0, p['first_frame'] / fps), min(v1, (p['first_frame'] + p['frames']) / fps)
                if e <= a: continue
                f = os.path.join(D.RAW, sub, p['file']); bl = blinks(p['file'])
                W = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", f],
                                       capture_output=True, text=True).stdout.split()[0])
                pr = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-ss", "%.6f" % (a - p['first_frame'] / fps), "-t", "%.6f" % (e - a), "-i", f,
                                       "-vf", "select=not(mod(n\\,%d))" % STEP, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
                pts = FT.pts_list(f, p['frames']); i0 = FT.first_index_at(pts, float("%.6f" % (a - p['first_frame'] / fps))); k = 0
                while True:
                    buf = pr.stdout.read(W * 1080)
                    if len(buf) < W * 1080: break
                    Fs.append(np.frombuffer(buf, np.uint8).reshape(1080, W)); fr = i0 + k * STEP
                    BL.append(bool(bl is not None and 0 <= fr < len(bl) and bl[fr] >= 1)); T.append(a + k * STEP / fps); k += 1
                pr.wait()
            x = b['label_s'] + (np.array(T) - b['label_frame'] / fps)
            return np.stack(Fs), np.array(BL), x, dict(fps=fps, STEP=STEP, on=on, off=off)
    raise KeyError((sub, eye, bname))

def run_block(sub, eye, bname, Wrec, Lb, variant_plain=False):
    G_, BL, x, info = decode_block(sub, eye, bname, Wrec['block']['label_s'])
    assert len(G_) == len(Wrec['x']) and np.allclose(x, Wrec['x'], atol=1e-6), ("frame mismatch", sub, eye, bname, len(G_), len(Wrec['x']))
    C = Wrec['C']; R = Wrec['R']; cx, cy = np.nanmedian(C[:, 0]), np.nanmedian(C[:, 1]); rmax = np.nanpercentile(R, 99) if np.isfinite(R).any() else 150
    sx = np.nanmax(np.abs(C[:, 0] - cx)); sy = np.nanmax(np.abs(C[:, 1] - cy)); h = rmax + 110; Wd = G_.shape[2]
    x0 = int(max(0, np.floor((cx - h - sx) / 16) * 16)); x1 = int(min(Wd, np.ceil((cx + h + sx) / 16) * 16))
    y0 = int(max(0, np.floor((cy - h - sy) / 16) * 16)); y1 = int(min(1080, np.ceil((cy + h + sy) / 16) * 16))
    F = np.ascontiguousarray(G_[:, y0:y1, x0:x1]); del G_
    cols = Lb['cols']; bpf = Lb['M'][:, [cols.index('ba'), cols.index('bb'), cols.index('bc')]]
    w = dict(n=len(F), blink=BL, eye=eye, key="%s_%s_%s" % (sub, eye, bname))
    cst, rho0s, E = RN.references(w, F, bpf, x0, y0)
    rref = float(np.nanmedian(rho0s)); n = len(F)
    T = []; Tp = []; meta = []; t0 = time.time()
    for k in range(n):
        g = F[k]; bd = bpf[k] if np.all(np.isfinite(bpf[k])) else None
        pi, S, parts = OC.occlusion(g, x0, y0, bd, cst, rref, eye)
        pst = np.maximum.reduce([parts['lid'], parts['glint'], parts['family']])
        st = []
        if not BL[k]:
            st = LS.detect(g, cst, rho0s[k], pst, speck=parts['speck'], border=bd, x0=x0, y0=y0)
            nb = [F[j] for j in (k - 1, k + 1) if 0 <= j < n]
            for s in st: s['p'], s['motion'] = LS.presence(s, g, nb, cst, rho0s[k], bd, x0, y0)
        spk = parts['speck']
        if st: spk = np.where(LR.render_map(st, *g.shape)[1] > 0.3, 0, spk)
        T.append(LM.frame_tables_la(g, np.maximum.reduce([pst, spk]).astype(np.float32), S, cst, rho0s[k], st))
        if variant_plain: Tp.append(PM.frame_tables(g, pi, S, cst, rho0s[k]))
        meta.append(dict(n_str=len(st), p=[s['p'] for s in st], Tc=[s['Tc'] for s in st], kappa0=[s['kappa0'] for s in st],
                         rays=(T[-1]['mix']['rays'].tolist() if T[-1]['mix'] is not None else []),
                         P=[np.round(np.asarray(s['P']) + [x0, y0], 1).tolist() for s in st]))
    print("  %s tables %d frames %.0fs; strands in %d frames" % (w['key'], n, time.time() - t0, sum(m['n_str'] > 0 for m in meta)), flush=True)
    return dict(T=T, Tp=Tp, meta=meta, cst=cst, rho0=rho0s, rref=rref, blink=BL, x=x, on=info['on'], x0=x0, y0=y0, Crec=C, Rrec=R)

def calibrate(blocks, key='T'):
    pk, pv, use = [], [], []
    for B in blocks.values():
        rest = (B['x'] < B['on']) & ~B['blink']
        for t, u in zip(B[key], rest):
            a, b = PM.peak_stats(t); pk.append(a); pv.append(b); use.append(u)
        for _ in range(3): pk.append(np.full(360, np.nan)); pv.append(np.full(360, np.nan)); use.append(False)
    cal = PM.temporal_calibration(np.array(pk), np.array(pv), np.array(use), lags=(1,))
    return cal[1]['tau_ray'], cal[1]['tau_theta'], cal

def infer_block(T, use, rho0, rref, hp, keys, maxiter):
    mu0, P0inv = RN.weak_prior(rref); n = len(T); sites = [None] * n; smap = np.full((n, PM.NP), np.nan)
    for k in np.where(use)[0]:
        s0 = PM.robust_init(T[k], rho0[k], P0inv, mu0); s, Lam, hv = PM.frame_map(T[k], s0, P0inv, mu0); sites[k] = (Lam, hv); smap[k] = s
    mu = mu0.copy(); mu[0] = np.nanmedian(smap[:, 0])
    if keys: hp, _ = PM.fit_hyper(sites, mu, hp, keys=keys, maxiter=maxiter)
    for it in range(2):
        ms, Ps, ll = PM.smoother(sites, mu, hp)
        if it == 1: break
        for k in np.where(use)[0]:
            mc, Jc = RN.cavity(ms[k], Ps[k], sites[k]); s, Lam, hv = PM.frame_map(T[k], mc.copy(), Jc, mc); sites[k] = (Lam, hv); smap[k] = s
    rng = np.random.default_rng(12345); NS = 200; samp = np.zeros((n, NS, PM.NP), np.float32); acc = np.full((n, 2), np.nan)
    for k in range(n):
        if sites[k] is None:
            Lc = np.linalg.cholesky(Ps[k] + 1e-9 * np.eye(PM.NP)); samp[k] = ms[k] + rng.standard_normal((NS, PM.NP)) @ Lc.T; continue
        mc, Jc = RN.cavity(ms[k], Ps[k], sites[k]); X, a = PM.mcmc_frame(T[k], mc, Jc, ms[k], Ps[k], rng, nstep=450, burn=150)
        samp[k] = X[rng.choice(len(X), NS, replace=False)]; acc[k] = a
    return samp, acc, hp, np.array([s is not None for s in sites])

def save(path, B, samp, acc, ok, tau, hp, meta=None):
    R = samp.astype(np.float64) @ PM.B.T
    # about the RECORD's own centre per frame too (the record's convention), where the record has a centre
    mrec = np.full((len(R), 360), np.nan); srec = np.full_like(mrec, np.nan)
    for k in range(len(R)):
        c = B['Crec'][k]
        if np.all(np.isfinite(c[:2])):
            Rr = PM.radii_about(samp[k].astype(float), B['cst'], np.asarray(c[:2]) - [B['x0'], B['y0']]); mrec[k] = Rr.mean(0); srec[k] = Rr.std(0)
    np.savez_compressed(path, samples=samp.astype(np.float16), rmean=R.mean(1).astype(np.float32), rsd=R.std(1).astype(np.float32),
                        rmean_reccentre=mrec.astype(np.float32), rsd_reccentre=srec.astype(np.float32), cstar_full=B['cst'] + [B['x0'], B['y0']],
                        x=B['x'], blink=B['blink'], site_ok=ok, acc=acc, tau=tau, rec_R=B['Rrec'].astype(np.float32), rec_C=B['Crec'],
                        strand_rays=np.array([np.isin(np.arange(360), m['rays']) for m in B['meta']]) if meta else np.zeros((len(R), 360), bool))
    if meta is not None: json.dump(dict(hp={k: float(v) for k, v in hp.items()}, strands=meta), open(path.replace(".npz", "_strands.json"), "w"))

def main(sub, eye, plain_block="L Scratch"):
    od = "%s/%s_%s" % (OUT, sub, eye); os.makedirs(od, exist_ok=True)
    W = np.load("%s/gradient_gated/%s_windows.npy" % (REC[eye], sub), allow_pickle=True).item()
    Lall = np.load("%s/%s_%s.npy" % (D.LIDB, sub, eye), allow_pickle=True).item()
    order = [plain_block] + [b for b in W if b != plain_block] if plain_block in W else list(W)
    todo = [b for b in order if not os.path.exists("%s/%s.npz" % (od, san(b)))]
    if not todo: print("all done", sub, eye); return
    mk = od + "/RUNNING"
    if os.path.exists(mk): print("in progress elsewhere", sub, eye); return
    open(mk, "w").write(str(os.getpid()))
    t0 = time.time(); blocks = {}
    for b in order:
        blocks[b] = run_block(sub, eye, b, W[b], Lall[b], variant_plain=(b == plain_block))
    tr, tt, cal = calibrate(blocks); tau = tr * tt
    for B in blocks.values():
        for t in B['T']: t['L'] = LM.finalize(t, tau)
    hp = dict(RN.HP0); json.dump(dict(tau_ray=tr, tau_theta=tt, cal={str(k): v for k, v in cal.items()}), open(od + "/calibration.json", "w"), indent=1)
    for i, b in enumerate(order):
        B = blocks[b]; use = ~B['blink']
        keys = ("sd0", "tc0", "sd1", "tc1", "sds", "tcs", "sdb", "tcb") if i == 0 else ("sd0", "tc0"); mi = 300 if i == 0 else 80
        samp, acc, hpb, ok = infer_block(B['T'], use, B['rho0'], B['rref'], hp, keys, mi)
        if i == 0: hp = hpb
        save("%s/%s.npz" % (od, san(b)), B, samp, acc, ok, tau, hpb, B['meta'])
        if B['Tp']:
            trp, ttp, _ = calibrate({b: B}, key='Tp'); taup = trp * ttp
            for t in B['Tp']: t['L'] = PM.robust_floor(t['L'] / taup)
            sp, ap, hpp, okp = infer_block(B['Tp'], use, B['rho0'], B['rref'], dict(RN.HP0), keys, mi)
            save("%s/%s_plain.npz" % (od, san(b)), B, sp, ap, okp, taup, hpp)
        print("  %s %s %s done %.0fs" % (sub, eye, b, time.time() - t0), flush=True)
        B['T'] = None; B['Tp'] = None
    os.remove(mk); print("DONE %s %s %.0fs" % (sub, eye, time.time() - t0), flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
