"""v6 step 1 (sequence fit, blink reopening): per frame of a reopening sequence (default L Scratch 88..103, blink 85), PICTURE px:
pupil, lid border (border_fix guard), lid angle about the globe's horizontal axis (median over nasal columns cx+100..cx+450 of
the border back-projected on the globe), eye pose (pupil + glints, v5_epochs.pose_of), the high-passed log image, a dark-ridge
LASH map (Sato sigma 1-4 on the log image, 90th pct above the border), and a lid-borne SHADOW mask:
  candidates = dark soft ridges of the high-pass (grey - Gaussian 4) < -1.2 within 15..220 px under the border, x in
  [cx+120, cx+620], outside the limbus circle (r > 400 px) and glints; for every other frame u of the sequence with a pupil,
  E_lid += (HP_t - HP_u shifted back by the border displacement of its OWN column, b_u(x) - b_t(x))^2 and
  E_globe += (HP_t - HP_u shifted back by the pupil displacement)^2 (15 px box), over frames where the two shifts differ by
  > 3 px; lid-borne = candidate & log(E_globe / E_lid) > 0.3.
Writes v4/v6_<clip>_seq.npz (+ json) and a check sheet. usage: v6_seq_data.py [clip] [f0] [f1]"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py")
import geom_bn as G, border_fix as BF, v4_scan_streaks as S, v5_scan_clips as SC, v5_epochs as E5
from skimage.filters import sato
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4"
def frames(clip, f0, f1):
    if clip.endswith("06_L_Scratch"): M = np.load(f"{OUT}/_clip_LScratch_u8.npy", mmap_mode="r"); return {f: np.array(M[f]) for f in range(f0, f1 + 1)}
    cap = cv2.VideoCapture(f"{SC.CLIPDIR}/{clip}.mp4"); out = {}; i = 0
    while i <= f1:
        ok, im = cap.read()
        if not ok: break
        if i >= f0: out[i] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:, SC.X0:SC.X0 + 1451]
        i += 1
    return out
def build(clip="BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch", f0=88, f1=103, track_from=None, back=False):
    DEF = S.defects(); Fr = {f: S.fill(g, DEF) for f, g in frames(clip, f0, f1).items()}; info = {}; X = np.arange(1451.0); prev = None
    for f, g in sorted(Fr.items(), reverse=back):
        g8 = np.clip(g, 0, 255).astype(np.uint8); p = BF.LT.pupil(g8)
        if p is None: continue
        # border: lid_two_lines up to the trusted frame track_from (checked by eye), then TEMPORAL TRACKING (+-25 px of the
        # previous frame's border): on the slow late-opening frames two_lines and its guard both pick lines in the lash band.
        # back=True: frames processed from the last one down; two_lines from the end down to track_from, tracked before it
        after = (f < track_from) if back else (f > track_from)
        if track_from is not None and after and prev is not None: b, _ = BF.track(g8, prev, p, band=40 if back else 25); bi = dict(tracked=True)
        else: b = BF.LT.two_lines(g8, p)["border"]; bi = dict(tracked=False)
        if b is None: continue
        prev = b
        xs = np.linspace(p[0] + 100, p[0] + 450, 15); P_, _ = G.globe_hit(xs, b(xs)); th = float(np.nanmedian(G.lid_angle(P_)))
        gl = SC.glints(g, np.array(p[:2]), p[2]); gz, T = E5.pose_of(dict(pupil=list(p), glints=gl))
        info[f] = dict(pupil=[float(v) for v in p], border=b(X).astype(np.float32), theta=th, tracked=bi.get("tracked", False), glints=gl, gaze=gz, T=T)
    H = {f: S.hp(Fr[f]) for f in info}; yy, xx = np.mgrid[0:1080, 0:1451]; out = {}
    for t in info:
        cx, cy = info[t]["pupil"][:2]; bt = info[t]["border"]; bd = yy - bt[None, :]
        glm = cv2.dilate((Fr[t] > 200).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        cand = (H[t] < -1.2) & (bd > 15) & (bd < 220) & (xx > cx + 120) & (xx < min(cx + 620, 1440)) & (np.hypot(xx - cx, yy - cy) > 400) & ~glm
        El = np.zeros((1080, 1451), np.float32); Eg = El.copy(); used = 0
        for u in info:
            if u == t: continue
            dl = info[u]["border"] - bt; dg = np.array(info[u]["pupil"][:2]) - np.array([cx, cy])
            if np.median(np.abs(dl[int(cx + 120):int(min(cx + 620, 1440))] - dg[1])) < 3 or np.abs(dl).max() > 400: continue
            mapy = (yy + dl[None, :]).astype(np.float32); A = cv2.remap(H[u], xx.astype(np.float32), mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            B = S.shift(H[u], dg); El += cv2.blur((A - H[t]) ** 2, (15, 15)); Eg += cv2.blur((B - H[t]) ** 2, (15, 15)); used += 1
        sc = np.log((Eg + 1e-3) / (El + 1e-3)) if used else np.zeros_like(El)
        shadow = cand & (sc > 0.3) if used else np.zeros_like(cand)
        L = np.log(Fr[t].astype(np.float32) + 12.0); L = (L - L.min()) / (L.max() - L.min()); R = np.max([sato(L, sigmas=[s], black_ridges=True) for s in (1, 2, 3, 4)], 0)
        above = (bd < -5) & (bd > -450) & (xx > cx - 1.3 * 391) & (xx < min(cx + 1.9 * 391, 1440))
        lash = (R > np.percentile(R[above], 90)) & above & ~cv2.dilate(glm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        out[t] = dict(shadow=shadow, lash=lash, used=used); print(clip[38:], t, "theta %.2f" % info[t]["theta"], "shadow px", int(shadow.sum()), "of", int(cand.sum()), "frames used", used, "lash px", int(lash.sum()), flush=True)
    key = f"v6_{clip}_{f0}_{f1}"
    np.savez_compressed(f"{OUT}/{key}_seq.npz", frames=np.array(sorted(out)), shadow=np.array([out[t]["shadow"] for t in sorted(out)]), lash=np.array([out[t]["lash"] for t in sorted(out)]),
                        gray=np.array([np.clip(Fr[t], 0, 255).astype(np.uint8) for t in sorted(out)]), border=np.array([info[t]["border"] for t in sorted(out)]))
    json.dump({str(t): dict({k: v for k, v in info[t].items() if k != "border"}, shadow_px=int(out[t]["shadow"].sum()), used=out[t]["used"]) for t in sorted(out)}, open(f"{OUT}/{key}_seq.json", "w"))
    tiles = []
    for t in sorted(out):
        im = cv2.cvtColor(np.clip(Fr[t], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); im[out[t]["lash"]] = (0, 200, 0); im[out[t]["shadow"]] = (0, 0, 255)
        cv2.polylines(im, [np.c_[X, info[t]["border"]].astype(np.int32)], False, (0, 255, 255), 1); cx = int(info[t]["pupil"][0])
        c = im[0:600, max(cx + 50, 0):min(cx + 750, 1451)]; c = cv2.resize(c, (420, 360)); cv2.putText(c, f"f{t} th {info[t]['theta']:.1f}", (5, 20), 0, 0.6, (255, 255, 255), 2); tiles.append(c)
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(f"{OUT}/{key}_check.png", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])); return key
if __name__ == "__main__":
    a = sys.argv[1:]; build(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else None, len(a) > 4 and a[4] == "back") if a else build()
