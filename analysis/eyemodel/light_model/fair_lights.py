"""Score light/appearance hypotheses on the FROZEN fair held-out point set (fullrec/fair_pointset.pkl: 2185 point-frames, 454 held-out
shadow tracks), with exactly fullrec's protocol (repo .venv, CPU; fullrec code imported READ-ONLY):
  each held-out shadow track is anchored ONLY by its steady-frame position: the (emitter, caster = one of the reopening's own
  lid-borne lash tracks, depth offset -4..+4 mm) whose predicted steady shadow is nearest, if <= 15 px; every other used frame is
  then predicted from that reopening's lid pose, eye translation and globe pose. Baselines (globe-fixed, lid-rigid) are the frozen
  values on the same point-frames.
Hypotheses:
  BA_*   : the pin-motion bundle lights. 'BA fit-set' = the other agent's fit (fullrec/distance_fit.json, train + L Scratch) with the
           leave-one-reopening-out light for the L Scratch reopenings (they are in the frozen set) -> no leak.
  H1_*   : the rig LEDs (light_model/PROPOSED_RIG_LEDS.json refit from glints; and the shared rig's old positions). An emitter list:
           the anchor may pick either LED per track.
  H2_*   : an extended source = a uniform disc of directions (angular radius alpha) at 1 m; the predicted track is the centroid of
           the sample shadows (the penumbra centre). Centred on the BA direction (best case) or on the goggle axis.
  H3_mirror : the 'shadow' is the SPECULAR reflection of a lash point in the scleral tear film (camera -> sclera sphere -> lash),
           same anchor (caster + depth) as the shadows.
  H3_direct : the 'shadow' is a lash point seen DIRECTLY in front of the sclera (defocused lash), on its steady camera ray, delta mm
           in front of the sclera surface, moving with the lid (delta = 0 is the lid-rigid baseline). delta from a TRAIN prior: the
           median oracle delta of the train reopenings' shadow tracks in the same x bin (no held-out data used).
  capacity (NOT prediction): the best caster+depth (BA light) and the best delta (direct view) chosen on the track's own frames.
Writes ../fair_lights.json, ../fair_lights_pred.pkl (predictions for pictures)."""
import sys, json, pickle, time, numpy as np
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/code")
import fr_model as FM, motion as MO, geom_bn as G
from bundle import sdir, az_el
OFF = 235; OFFS = FM.DLAM[::2]; D = FM.D; OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/"
FS = pickle.load(open(f"{D}/fair_pointset.pkl", "rb")); KEYS = FS["keys"]; BASE = FS["errors"]["L Scratch fit (-1.0, +8.5)"]
DF = json.load(open(f"{D}/distance_fit.json")); LFULL = np.array(DF["light"]["xyz"]); LOO = {k: np.array(v["xyz"]) for k, v in DF["loo"].items()}
MR = json.load(open(f"{D}/model_result.json")); LTRAIN = np.array(MR["light"]["xyz_goggle"])
RIG = json.load(open(OUT + "PROPOSED_RIG_LEDS.json")); LED_T = np.array(RIG["LED_temporal"]["pos_mm"]); LED_N = np.array(RIG["LED_nasal"]["pos_mm"])
OLD_T = np.array(RIG["old_shared_rig"]["LED_temporal"]); OLD_N = np.array(RIG["old_shared_rig"]["LED_nasal"])
def disc(centre_dir, alpha, r=1000.0, n_ring=(1, 6, 12, 18)):
    """sample points of a uniform disc of directions (angular radius alpha deg) about a unit direction, at distance r"""
    c = centre_dir / np.linalg.norm(centre_dir); a = np.cross(c, [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(c, a); pts = []
    for i, n in enumerate(n_ring):
        rad = np.radians(alpha) * np.sqrt((i + 0.5) / len(n_ring)) if n > 1 else 0.0
        for k in range(n):
            ph = 2 * np.pi * k / n; d = np.cos(rad) * c + np.sin(rad) * (np.cos(ph) * a + np.sin(ph) * b); pts.append(r * d)
    return np.array(pts)
BADIR = sdir(*az_el(LFULL)[:2])
HYP = {"BA fit-set light (LOO for L Scratch), -9.0/+13.9": "BA",
       "BA clip light (-1.0, +8.5, 150) [leaks on L Scratch]": [[150 * sdir(-1.0, 8.5)]],
       "BA train-only light (fullrec, -5.6/+11.0)": [[LTRAIN]],
       "H1 refit LEDs, either": [[LED_T], [LED_N]], "H1 refit LED temporal": [[LED_T]], "H1 refit LED nasal": [[LED_N]],
       "H1 old rig LEDs, either": [[OLD_T], [OLD_N]],
       "H2 disc a=25 on BA dir": [list(disc(BADIR, 25))], "H2 disc a=10 on BA dir": [list(disc(BADIR, 10))],
       "H2 disc a=25 on goggle axis (0,0)": [list(disc(sdir(0, 0), 25))], "H2 disc a=40 upper field (0,+25)": [list(disc(sdir(0, 25), 40))],
       "H3 mirror (specular lash reflection)": "MIRROR"}
def mirror_of(R, Pt):
    """(T, n, 3) lash points -> image of their specular reflection on the sclera sphere (r 12 about gT[t]), full px"""
    out = np.full(Pt.shape[:2] + (2,), np.nan)
    for t in np.where(R.tvalid)[0]:
        P = Pt[t]; c = R.gT[t]; u = G.C - c; u = u / np.linalg.norm(u); v = P - c; v = v / np.linalg.norm(v, axis=-1, keepdims=True); n = u + v; n /= np.linalg.norm(n, axis=-1, keepdims=True)
        for _ in range(15):
            X = c + G.SCL_R * n; u = G.C - X; u /= np.linalg.norm(u, axis=-1, keepdims=True); v = P - X; v /= np.linalg.norm(v, axis=-1, keepdims=True); n = u + v; n /= np.linalg.norm(n, axis=-1, keepdims=True)
        X = c + G.SCL_R * n; vis = ((G.C - X) * n).sum(-1) > 0; vis &= ((P - X) * n).sum(-1) > 0; ok = vis & np.all(np.isfinite(X), 1)
        if ok.any(): out[t, ok] = G.proj(X[ok])[0] + [OFF, 0]
    return out
def predictions(R, emitters, P3):
    """(nE * nO, T, K, 2) predicted images for every emitter x depth offset x caster"""
    out = []
    for em in emitters:
        for P in P3:
            if em == "MIRROR": out.append(mirror_of(R, P)); continue
            S = np.stack([R.shadow_of(P, L) for L in em]); cnt = np.isfinite(S[..., 0]).sum(0)
            with np.errstate(all="ignore"): m = np.nanmean(S, 0)
            m[cnt < max(1, len(em) // 2)] = np.nan; out.append(m)
    return np.stack(out)
def anchor_predict(R, Pp, j):
    s0 = R.s[R.il]; dd = np.linalg.norm(Pp[:, R.il] - s0[j], axis=-1); dd = np.where(np.isfinite(dd) & R.cand[j][None], dd, np.inf); oi, kk = np.unravel_index(np.argmin(dd), dd.shape)
    if dd[oi, kk] > 15: return None, None
    return Pp[oi, :, kk] + (s0[j] - Pp[oi, R.il, kk]), (oi, kk)
DELTAS = np.arange(0.0, 15.01, 0.5)
def direct_track(R, j, delta):
    """lash point on the steady ray of track j, delta mm in front of the sclera, moved with the lid: (nD, T, 2)"""
    s0 = R.s[R.il, j]; d = G.ray(s0[0] - OFF, s0[1]); Pg, _ = G.globe_hit(s0[0] - OFF, s0[1]); lg = float((Pg - G.C) @ d)
    P = G.C + d[None] * (lg - np.asarray(delta))[:, None]; out = np.full((len(delta), R.T, 2), np.nan)
    for t in np.where(R.tvalid)[0]: out[:, t] = G.proj(R.lidpose(P, t, np.full(len(delta), s0[0])))[0] + [OFF, 0]
    return out
def oracle_delta(R, j, frames):
    p = direct_track(R, j, DELTAS); e = np.linalg.norm(p[:, frames] - R.s[frames, j][None], axis=-1); m = np.nanmedian(e, 1); i = int(np.nanargmin(m)); return DELTAS[i], p[i]
def main():
    t0 = time.time(); acc = set(json.load(open(f"{D}/borders_checked.json"))["accepted"])
    # ---- train prior for H3_direct: oracle delta of TRAIN shadow tracks, by x (full px) relative to the pupil
    prior = []
    for i in FM.REO:
        if i in acc and FM.REO[i]["split"] == "train":
            R = FM.Reo(i)
            if R.s.shape[1] == 0: continue
            R.set()
            for j in range(R.s.shape[1]):
                fr = np.where(R.sval[:, j])[0]; fr = fr[fr != R.il]
                if len(fr) < 3: continue
                dl, _ = oracle_delta(R, j, fr); prior.append((R.s[R.il, j, 0] - R.pupil_full[0], dl))
    prior = np.array(prior); bins = np.arange(-900, 901, 150); pb = {}
    for b0 in bins[:-1]:
        m = (prior[:, 0] >= b0) & (prior[:, 0] < b0 + 150)
        if m.sum() >= 5: pb[int(b0)] = float(np.median(prior[m, 1]))
    gmed = float(np.median(prior[:, 1])); print("train direct-view prior: n %d, median delta %.1f mm, by x bin %s (%.0f s)" % (len(prior), gmed, pb, time.time() - t0), flush=True)
    hk = {}
    for k in KEYS: hk.setdefault(k[0], []).append(k)
    E = {n: {} for n in list(HYP) + ["H3 direct view (train-prior depth)", "capacity: BA light, best caster+depth on own frames", "capacity: direct view, best depth on own frames"]}
    PRED = {}; INFO = {}
    for rid, ks in hk.items():
        R = FM.Reo(rid); R.set(); P3 = [R.caster3d(R.lam0 + o) for o in OFFS]; tracks = sorted({k[1] for k in ks})
        for name, em in HYP.items():
            if em == "BA": em = [[LOO.get(rid, LFULL)]]
            if em == "MIRROR": em = ["MIRROR"]
            Pp = predictions(R, em, P3)
            for j in tracks:
                po, sel = anchor_predict(R, Pp, j)
                if po is None: continue
                PRED[(name, rid, j)] = po
                if name.startswith("BA fit-set"): INFO[(rid, j)] = sel
                for (_, _, t) in [k for k in ks if k[1] == j]:
                    if np.all(np.isfinite(po[t])): E[name][(rid, j, t)] = float(np.linalg.norm(po[t] - R.s[t, j]))
            if name.startswith("BA fit-set"):   # capacity: best caster x depth on the track's own frames (fit, not prediction)
                for j in tracks:
                    fr = [k[2] for k in ks if k[1] == j]; e = np.linalg.norm(Pp[:, fr] - R.s[fr, j][None, :, None], axis=-1)
                    e = np.where(R.cand[j][None, None], e, np.nan)
                    with np.errstate(all="ignore"): md = np.nanmedian(e, 1)
                    if not np.isfinite(md).any(): continue
                    oi, kk = np.unravel_index(np.nanargmin(md), md.shape)
                    for t in fr:
                        if np.isfinite(Pp[oi, t, kk]).all(): E["capacity: BA light, best caster+depth on own frames"][(rid, j, t)] = float(np.linalg.norm(Pp[oi, t, kk] - R.s[t, j]))
        for j in tracks:
            fr = [k[2] for k in ks if k[1] == j]; xb = R.s[R.il, j, 0] - R.pupil_full[0]; b0 = int(bins[np.clip(np.searchsorted(bins, xb) - 1, 0, len(bins) - 2)])
            dl = pb.get(b0, gmed); p = direct_track(R, j, np.array([dl]))[0]; PRED[("H3 direct view (train-prior depth)", rid, j)] = p
            dlo, po = oracle_delta(R, j, np.array(fr)); INFO[("direct_oracle", rid, j)] = dlo
            for t in fr:
                if np.isfinite(p[t]).all(): E["H3 direct view (train-prior depth)"][(rid, j, t)] = float(np.linalg.norm(p[t] - R.s[t, j]))
                if np.isfinite(po[t]).all(): E["capacity: direct view, best depth on own frames"][(rid, j, t)] = float(np.linalg.norm(po[t] - R.s[t, j]))
        print(rid, "done %.0f s" % (time.time() - t0), {n[:22]: len(v) for n, v in E.items()}, flush=True)
    ba = E[list(HYP)[0]]; out = dict(n_keys=len(KEYS), n_tracks=len({k[:2] for k in KEYS}), direct_prior=dict(n=len(prior), median_delta_mm=gmed, by_xbin=pb), hyp={})
    for n, e in E.items():
        ks = [k for k in KEYS if k in e]
        if not ks: out["hyp"][n] = dict(coverage_pointframes=0.0, coverage_tracks=0.0); continue
        v = np.array([e[k] for k in ks]); mv = np.array([BASE[k][3] >= 15 for k in ks]); gb = np.array([BASE[k][1] for k in ks]); ld = np.array([BASE[k][2] for k in ks])
        both = [k for k in ks if k in ba]
        out["hyp"][n] = dict(coverage_pointframes=len(ks) / len(KEYS), coverage_tracks=len({k[:2] for k in ks}) / out["n_tracks"], n=len(ks), median=float(np.median(v)), p90=float(np.percentile(v, 90)),
                             moving15_median=float(np.median(v[mv])) if mv.any() else None, n_moving15=int(mv.sum()),
                             same_points_globe=dict(median=float(np.median(gb)), p90=float(np.percentile(gb, 90))), same_points_lid=dict(median=float(np.median(ld)), p90=float(np.percentile(ld, 90))),
                             same_points_BA=dict(n=len(both), BA_median=float(np.median([ba[k] for k in both])) if both else None, this_median=float(np.median([e[k] for k in both])) if both else None))
        h = out["hyp"][n]; print("%-55s cov %.2f  med %.2f  P90 %.1f  mov %s | globe %.2f lid %.2f | vs BA on %d: %s / %s" % (n, h["coverage_pointframes"], h["median"], h["p90"], None if h["moving15_median"] is None else round(h["moving15_median"], 2), h["same_points_globe"]["median"], h["same_points_lid"]["median"], len(both), h["same_points_BA"]["BA_median"], h["same_points_BA"]["this_median"]), flush=True)
    dlo = [v for k, v in INFO.items() if k[0] == "direct_oracle"]; out["direct_oracle_delta_mm"] = dict(median=float(np.median(dlo)), p10=float(np.percentile(dlo, 10)), p90=float(np.percentile(dlo, 90)))
    json.dump(out, open(OUT + "fair_lights.json", "w"), indent=1); pickle.dump(dict(pred=PRED, info=INFO), open(OUT + "fair_lights_pred.pkl", "wb")); print("done %.0f s" % (time.time() - t0), flush=True)
if __name__ == "__main__":
    main()
