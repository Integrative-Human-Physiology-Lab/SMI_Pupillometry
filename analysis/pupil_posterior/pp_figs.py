"""PUPIL_POSTERIOR pictures for checking by eye: raw frames with the posterior band.

usage: python pp_figs.py band <window> [frame ...]     full crop + 4x zooms at the lid (270), glint side, lash angle (295)
       python pp_figs.py disagree <window>             the record-vs-posterior disagreements, raw pixels at 6x
Colours: raw pixels in grey; posterior mean (green), mean +- 2 SD (yellow, the band); record gradient edge (cyan dots);
occluder mask outline (magenta: lid / glint / lash pixels with pi > 0.5)."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU-only worker (GPU rules 2026-12-23)
import os, sys, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pp_data as D, pp_model as PM, pp_occluders as OC
PIC = D.OUT + "/pictures"

def load(key, cfg="orig"):
    return dict(np.load("%s/runs/%s/%s.npz" % (D.OUT, key, cfg)))

def curve(cst, r, th=PM.TH):
    return np.stack([cst[0] + r * np.cos(th), cst[1] + r * np.sin(th)], 1)

def draw(img, pts, col, sc, ox, oy, thick=1, dots=False):
    p = ((pts - [ox, oy]) * sc + sc / 2).astype(np.int32)
    if dots:
        for q in p: cv2.circle(img, tuple(int(v) for v in q), max(1, sc // 3), col, -1)
    else:
        cv2.polylines(img, [p.reshape(-1, 1, 2)], True, col, thick, cv2.LINE_AA)

def zoom(gray, Z, rec_pts, pim, cx, cy, half, sc):
    x0, y0 = int(cx - half), int(cy - half); H, W = gray.shape
    P = np.zeros((2 * half, 2 * half), np.uint8); xa, ya = max(x0, 0), max(y0, 0); xb, yb = min(x0 + 2 * half, W), min(y0 + 2 * half, H)
    P[ya - y0:yb - y0, xa - x0:xb - x0] = gray[ya:yb, xa:xb]
    # contrast stretch for viewing (same mapping in every tile of a sheet)
    img = cv2.cvtColor(cv2.resize(P, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    if pim is not None:
        M = np.zeros((2 * half, 2 * half), np.uint8); M[ya - y0:yb - y0, xa - x0:xb - x0] = (pim[ya:yb, xa:xb] > 0.5)
        Mz = cv2.resize(M, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(Mz, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, (255, 0, 255), 1)
    for pts, col, dots in Z: draw(img, pts, col, sc, x0, y0, 1, dots)
    if rec_pts is not None: draw(img, rec_pts, (255, 255, 0), sc, x0, y0, 1, True)
    return img

def band_sheet(key, frames_, cfg="orig", out=None):
    w = D.window_info(key); F = D.frames(w, cfg); Rz = load(key, cfg); rec = D.record(w); bpf = D.border_per_frame(w, rec)
    x0, y0, _, _ = D.roi(w); cst = Rz['cstar']; rows = []
    glint_ang = 0.0 if w['eye'] == "LEFT" else 180.0
    for k in frames_:
        g = np.asarray(F[k]); m, sd = Rz['rmean'][k].astype(float), Rz['rsd'][k].astype(float)
        Z = [(curve(cst, m - 2 * sd), (0, 255, 255), False), (curve(cst, m + 2 * sd), (0, 255, 255), False), (curve(cst, m), (0, 255, 0), False)]
        rp = None; i = np.where(w['rec_wf'] == k)[0]
        if len(i):
            Rr = rec['gradient']['R'][i[0]]; C = rec['gradient']['C'][i[0]]; ok = np.isfinite(Rr)
            if ok.any(): rp = np.stack([C[0] - x0 + Rr[ok] * np.cos(PM.TH[ok]), C[1] - y0 + Rr[ok] * np.sin(PM.TH[ok])], 1)
        bd = bpf[k] if np.all(np.isfinite(bpf[k])) else None
        pim, S, parts = OC.occlusion(g, x0, y0, bd, cst, float(np.median(Rz['rho0'])), w['eye'])
        full = zoom(g, [(z[0], z[1], z[2]) for z in Z[2:]], None, None, g.shape[1] / 2, g.shape[0] / 2, int(max(g.shape) / 2), 1)
        full = cv2.resize(full, (480, 480))
        tiles = [full]
        for a in (270.0, glint_ang, 295.0, 90.0):
            j = int(a) % 360; p = curve(cst, m)[j]
            t = zoom(g, Z, rp, pim, p[0], p[1], 30, 8)
            cv2.putText(t, "%d deg  SD %.2f px" % (a, sd[j]), (6, 18), 0, 0.5, (0, 0, 255), 1); tiles.append(t)
        row = np.hstack(tiles); cv2.putText(row, "%s %s frame %d  N_eff %.1f" % (key, cfg, k, Rz['neff'][k]), (6, 470), 0, 0.6, (0, 0, 255), 2)
        rows.append(row)
    out = out or "%s/BAND_%s_%s.png" % (PIC, key, cfg); cv2.imwrite(out, np.vstack(rows)); return out

def profile_inset(g, cst, ang_deg, r_rec, r_post, sd_post, W=240, H=240):
    """intensity along the ray at ang_deg from cst (crop coords), +-25 px around r_post; cyan = record, green = posterior,
    yellow = +-2 SD"""
    th = np.radians(ang_deg); rr = np.arange(r_post - 25, r_post + 25, 0.25)
    xs = (cst[0] + rr * np.cos(th)).astype(np.float32); ys = (cst[1] + rr * np.sin(th)).astype(np.float32)
    v = cv2.remap(g.astype(np.float32), xs[None], ys[None], cv2.INTER_LINEAR)[0]
    img = np.full((H, W, 3), 255, np.uint8); lo, hi = np.nanmin(v) - 5, np.nanmax(v) + 5
    X = lambda r: int((r - rr[0]) / (rr[-1] - rr[0]) * (W - 1)); Yv = lambda q: int(H - 1 - (q - lo) / (hi - lo) * (H - 1))
    for r0, col in ((r_post - 2 * sd_post, (0, 200, 255)), (r_post + 2 * sd_post, (0, 200, 255)), (r_post, (0, 160, 0))):
        cv2.line(img, (X(r0), 0), (X(r0), H - 1), col, 1)
    if np.isfinite(r_rec): cv2.line(img, (X(r_rec), 0), (X(r_rec), H - 1), (255, 160, 0), 2)
    pts = np.array([[X(r), Yv(q)] for r, q in zip(rr, v) if np.isfinite(q)], np.int32)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "ray %d deg" % ang_deg, (4, 14), 0, 0.45, (0, 0, 0), 1); return img

def disagree_sheet(key, nmax=12, moderate=False):
    """the largest record-vs-posterior disagreements (one per frame and 30-deg sector), raw pixels at 6x + the ray profile"""
    import json
    w = D.window_info(key); F = D.frames(w); Rz = load(key); rec = D.record(w); x0, y0, _, _ = D.roi(w); cst = Rz['cstar']
    J = json.load(open("%s/validation/record_%s.json" % (D.OUT, key))); picks = []; seen = set()
    L_ = J['disagree_list']
    if moderate:   # a random draw among the 1.5-4 px disagreements (the bulk), all angles
        L_ = [d for d in L_ if 1.5 < abs(d['d']) < 4]; L_ = [L_[i] for i in np.random.default_rng(1).permutation(len(L_))]
    for d in L_:
        tag = (d['frame'], d['ang'] // 30)
        if tag in seen: continue
        seen.add(tag); picks.append(d)
        if len(picks) >= nmax: break
    rows = []
    for d in picks:
        k = d['frame']; i = d['rec_row']; a = d['ang']; g = np.asarray(F[k])
        C = rec['gradient']['C'][i][:2] - [x0, y0]
        Rr = rec['gradient']['R'][i]; ok = np.isfinite(Rr)
        rp = np.stack([C[0] + Rr[ok] * np.cos(PM.TH[ok]), C[1] + Rr[ok] * np.sin(PM.TH[ok])], 1)
        m = Rz['rmean'][k].astype(float); sd = Rz['rsd'][k].astype(float)
        Z = [(curve(cst, m - 2 * sd), (0, 255, 255), False), (curve(cst, m + 2 * sd), (0, 255, 255), False), (curve(cst, m), (0, 255, 0), False)]
        p = C + Rr[a] * np.array([np.cos(PM.TH[a]), np.sin(PM.TH[a])])
        t = zoom(g, Z, rp, None, p[0], p[1], 20, 12)
        # the same ray about the record centre: posterior radius about C from the samples
        Rs = PM.radii_about(Rz['samples'][k].astype(float), cst, C)[:, a]
        prof = profile_inset(g, C, a + 0.5, Rr[a], Rs.mean(), Rs.std(), 240, t.shape[0])
        cv2.putText(t, "%s f%d %d deg  post-rec %+.2f px (SD %.2f)" % (key, k, a, d['d'], d['sd']), (6, 18), 0, 0.5, (0, 0, 255), 1)
        rows.append(np.hstack([t, prof]))
    out = "%s/DISAGREE_%s%s.png" % (PIC, key, "_moderate" if moderate else "")
    pairs = [np.hstack(rows[i:i + 2]) if i + 1 < len(rows) else np.hstack([rows[i], np.zeros_like(rows[i])]) for i in range(0, len(rows), 2)]
    cv2.imwrite(out, np.vstack(pairs)); return out

def inj_sheet(key, frames_=None):
    """per injection config: 8x raw INJECTED pixels at the pulled angle with the zero run's posterior mean (blue), the
    injected run's posterior band (green mean, yellow +-2 SD) and the truth = zero-run mean + delta (red), all about C*"""
    w = D.window_info(key); Z = load(key, "re_zero"); rows = []; cst = Z['cstar']
    frames_ = frames_ or [int(w['rec_wf'][len(w['rec_wf']) // 3]), int(w['rec_wf'][2 * len(w['rec_wf']) // 3])]
    for cfg in ("sec0_1", "sec180_1", "sec270_1", "sec295_1", "sec90_1"):
        R = load(key, cfg); F = D.frames(w, cfg); a = int(cfg[3:].split("_")[0]); tiles = []
        dl, Cw = D.truth_delta(w, cfg); x0, y0, _, _ = D.roi(w)
        for k in frames_:
            if not np.all(np.isfinite(Cw[k])): continue
            # truth about C*: move the zero-run outline by delta(theta) along rays from the warp centre (exact for small delta)
            Cc = Cw[k] - [x0, y0]; mz = Z['rmean'][k].astype(float); P = curve(cst, mz)
            ang = (np.degrees(np.arctan2(P[:, 1] - Cc[1], P[:, 0] - Cc[0]))) % 360; dd = np.interp(ang, np.arange(360), dl[k], period=360)
            u = (P - Cc) / np.linalg.norm(P - Cc, axis=1)[:, None]; Pt = P + dd[:, None] * u
            m, sd = R['rmean'][k].astype(float), R['rsd'][k].astype(float)
            Zc = [(P, (255, 80, 0), False), (curve(cst, m - 2 * sd), (0, 255, 255), False), (curve(cst, m + 2 * sd), (0, 255, 255), False),
                  (curve(cst, m), (0, 255, 0), False), (Pt, (0, 0, 255), False)]
            j = a % 360; c = curve(cst, m)[j]
            t = zoom(np.asarray(F[k]), Zc, None, None, c[0], c[1], 20, 12)
            cv2.putText(t, "%s %s f%d" % (key, cfg, k), (6, 18), 0, 0.5, (0, 0, 255), 1); tiles.append(t)
        if tiles: rows.append(np.hstack(tiles))
    out = "%s/INJ_%s.png" % (PIC, key); cv2.imwrite(out, np.vstack(rows)); return out

if __name__ == "__main__":
    what, key = sys.argv[1], sys.argv[2]
    if what == "band":
        fr = [int(v) for v in sys.argv[3:]] or [60, 150, 240]
        print(band_sheet(key, fr))
    elif what == "inj":
        print(inj_sheet(key))
    elif what == "disagree":
        print(disagree_sheet(key)); print(disagree_sheet(key, moderate=True))
