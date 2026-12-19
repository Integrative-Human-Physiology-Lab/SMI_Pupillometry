"""
sam_pass.py -- SAM 2.1 video segmentation of every cropped block: the VISIBLE EYE (lids -> openness, blinks, lid
margins) and the PUPIL (robust locator), per frame.

Why SAM: the He lid fit always finds *some* edge (open = 0.55-0.98 on closed eyes, BN min 17) and the blink
detector took strong constrictions for blinks; SAM's visible-eye mask collapses to nothing on a closed eye and
tracks through gaze shifts (BN 16.8-17.8 min test, one click prompt). SAM is the locator/occluder; the sub-pixel
pupil edge for the shape measure stays our own gradient method on the raw pixels.

Per block clip (crops from crop_blocks.py):
  frames -> JPEG (longer side 1024) in CHUNKS of 300 (SAM keeps every frame at 1024x1024 in memory);
  chunk 1: automatic prompts on the most open frame (largest dark pupil): visible eye = + pupil centre, iris left/
  right, sclera left/right; - lid skin above/below; pupil = + centre, - iris. Propagated both ways.
  next chunks: the previous chunk's last NON-EMPTY mask of each object is the prompt (a blink empties the eye mask;
  carrying an empty mask would end tracking).
Saves <block>.sam.npz: per frame eye area, eye top/bottom at the pupil column (lid margins), eye height (max over
columns), pupil area/centroid, and both masks at 1/4 resolution (bit-packed); plus the prompts used.

Usage: python sam_pass.py <subject> [LEFT|RIGHT] [block-name substring ...]  (blocks read straight from RAW by time)
"""
import sys, os, json, glob, shutil, subprocess, tempfile, time
os.environ.setdefault("TQDM_DISABLE", "1")
import numpy as np, torch, cv2

CK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_models", "sam2.1_hiera_small.pt")
CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
CHUNK = 300
SEED_WIN = 100          # one seed mask per 100 frames (~3 s at 30 fps)
# quick mode (SAM_STRIDE=6, SAM_STIMWIN=1): only the stimulus window (onset-12 s .. onset+32 s), every 6th frame.
# Enough for pupil size/shape (seconds); NOT for blinks (100-300 ms). video_time stays exact (showinfo after select).
STRIDE = int(os.environ.get("SAM_STRIDE", "1")); STIMWIN = os.environ.get("SAM_STIMWIN") == "1"
SEL = ("select=not(mod(n\\,%d))," % STRIDE) if STRIDE > 1 else ""


def decode_raw(rec, blk, subject, d, cols, raw_root):
    """Frames of one block straight from the RAW parts, by TIME (ffmpeg input seek is exact; frame counting is not:
    the RIGHT recorder drops ~1 frame per 4-5 min). Picture area only, longer side 1024. Returns (jpeg files,
    video time of each frame in seconds of the joined recording, crop scale)."""
    import re
    os.makedirs(d, exist_ok=True); fps = rec['fps']; files, times = [], []
    w = cols[1]-cols[0]; sc = min(1.0, 1024/max(w, 1080))
    for v in rec['parts']:
        a = max(blk['first'], v['first_frame']); e = min(blk['last'], v['first_frame']+v['frames']-1)
        if e < a: continue
        t0 = (a-v['first_frame'])/fps; dur = (e-a+1)/fps; k0 = len(files)
        r = subprocess.run(["ffmpeg", "-hide_banner", "-ss", "%.6f" % t0, "-t", "%.6f" % dur, "-i", os.path.join(raw_root, subject, v['file']),
                            "-vf", "%scrop=%d:1080:%d:0,scale=iw*%g:ih*%g,showinfo" % (SEL, w, cols[0], sc, sc), "-vsync", "0", "-q:v", "2",
                            "-start_number", str(k0), os.path.join(d, "%06d.jpg")], capture_output=True, text=True)
        pts = [float(x) for x in re.findall(r"pts_time:([0-9.]+)", r.stderr)]
        n_new = len(sorted(glob.glob(os.path.join(d, "*.jpg"))))-k0
        times += [v['first_frame']/fps+t0+pt for pt in pts[:n_new]]
    return sorted(glob.glob(os.path.join(d, "*.jpg"))), np.array(times), sc


def decode(clip, d, scale):
    os.makedirs(d, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-vf", "scale=iw*%g:ih*%g" % (scale, scale), "-q:v", "2",
                    "-start_number", "0", os.path.join(d, "%06d.jpg")], check=True)
    return sorted(glob.glob(os.path.join(d, "*.jpg")))


def best_open(files, step=10):
    """frame with the largest dark (pupil) blob -> (index, cx, cy, r) in the JPEG's pixels."""
    best = None
    for i in range(0, len(files), step):
        g = cv2.imread(files[i], cv2.IMREAD_GRAYSCALE); m = (g < 40).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        if n < 2: continue
        k = 1+int(np.argmax(st[1:, cv2.CC_STAT_AREA])); a = st[k, cv2.CC_STAT_AREA]
        w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
        if min(w, h)/max(w, h) < 0.75: continue                # round = open, unoccluded
        if best is None or a > best[1]: best = (i, a, cen[k][0], cen[k][1], np.sqrt(a/np.pi))
    return None if best is None else (best[0], best[2], best[3], best[4])


def prompts(cx, cy, r, W, H, R=None):
    # R = LIMBUS radius, fixed per block (crop_blocks' estimate): from the pupil it shrank with constriction and the
    # 'sclera' points landed on the iris (BN R Pupil, light on: the eye object became the iris)
    R = R if R else 1.6*r; cl = lambda x, y: (float(np.clip(x, 2, W-3)), float(np.clip(y, 2, H-3)))
    # no click ON the pupil: the eye object then sometimes became the pupil (BN R Pupil, last chunk);
    # the pupil is added back by stats() (eye | pupil)
    eye_p = [cl(cx-0.78*R, cy), cl(cx+0.78*R, cy), cl(cx-1.12*R, cy+0.05*R), cl(cx+1.12*R, cy+0.05*R),
             cl(cx-1.3*R, cy+0.2*R), cl(cx+1.3*R, cy+0.2*R), cl(cx-1.2*R, cy-0.15*R), cl(cx+1.2*R, cy-0.15*R)]   # more sclera: whole eye, not iris
    eye_n = [cl(cx, cy-1.5*R), cl(cx-0.6*R, cy-1.35*R), cl(cx+0.6*R, cy-1.35*R), cl(cx, cy+1.45*R)]
    pup_p = [cl(cx, cy)]; pup_n = [cl(cx-1.35*r, cy), cl(cx+1.35*r, cy), cl(cx, cy+1.35*r)]
    return (np.array(eye_p+eye_n, np.float32), np.array([1]*len(eye_p)+[0]*len(eye_n), np.int32),
            np.array(pup_p+pup_n, np.float32), np.array([1]*len(pup_p)+[0]*len(pup_n), np.int32))


def stats(eye, pup):
    eye = eye | pup        # the pupil is part of the visible eye: SAM often leaves it as a hole in the eye object,
                           # and the lid gap through the pupil column then read 0.15 on an open eye (BN R Pupil -8 s)
    o = dict(eye_area=int(eye.sum()), pup_area=int(pup.sum()))
    if pup.any():
        ys, xs = np.nonzero(pup); o['pup_cx'] = float(xs.mean()); o['pup_cy'] = float(ys.mean())
    else: o['pup_cx'] = o['pup_cy'] = np.nan
    col = int(round(o['pup_cx'])) if np.isfinite(o['pup_cx']) else None
    if eye.any():
        hcol = eye.sum(0); o['eye_height'] = int(hcol.max())
        if col is None: col = int(np.argmax(hcol))
        c = np.nonzero(eye[:, col])[0]
        o['eye_top'], o['eye_bot'] = (float(c.min()), float(c.max())) if len(c) else (np.nan, np.nan)
    else: o['eye_height'] = 0; o['eye_top'] = o['eye_bot'] = np.nan
    return o


def seed_masks(ipred, img, P, r):
    """Best-scoring plausible mask per object from SAM's 3 candidates on the prompt frame. In video mode a many-point
    prompt yields SAM's single default mask, which was sometimes a poor one (BN R Pupil last chunk: an iris fragment,
    score 0.46, while 'visible eye' scored 0.83) - so the tracker is seeded with the chosen MASK instead."""
    ipred.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); out = []; pa = np.pi*r*r
    for pts, lab, ok in ((P[0], P[1], lambda a: a > 2.0*pa), (P[2], P[3], lambda a: 0.5*pa < a < 2.0*pa)):
        m, sc_, _ = ipred.predict(point_coords=pts, point_labels=lab, multimask_output=True)
        cand = [j for j in range(len(sc_)) if ok(m[j].sum())] or list(range(len(sc_)))
        j = max(cand, key=lambda j: sc_[j]); out.append((m[j] > 0, float(sc_[j])))
    return out


def run_block(pred, src, out_npz, R_limbus=None, ipred=None):
    """src = a clip path, or ('raw', rec, blk, subject, cols, raw_root) to read the block straight from RAW."""
    t0 = time.time(); tmp = tempfile.mkdtemp(prefix="sam_", dir=os.environ.get("SAM_TMP")); vtimes = None
    try:
        if isinstance(src, tuple):
            files, vtimes, sc = decode_raw(src[1], src[2], src[3], os.path.join(tmp, "all"), src[4], src[5]); W0, H0 = src[4][1]-src[4][0], 1080
        else:
            c = cv2.VideoCapture(src); W0, H0 = int(c.get(3)), int(c.get(4)); c.release(); sc = min(1.0, 1024/max(W0, H0))
            files = decode(src, os.path.join(tmp, "all"), sc)
        N = len(files); g0 = cv2.imread(files[0]); H, W = g0.shape[:2]
        bo = best_open(files)
        if bo is None: raise RuntimeError("no open-eye frame found")
        k0, cx, cy, r = bo; RL = R_limbus*sc if R_limbus else None; P = prompts(cx, cy, r, W, H, RL)
        keys = ['eye_area', 'pup_area', 'pup_cx', 'pup_cy', 'eye_height', 'eye_top', 'eye_bot']
        S = {k: np.full(N, np.nan, np.float32) for k in keys}
        q = 4; EM = np.zeros((N, (H//q)*(W//q)+7 >> 3), np.uint8); PM = np.zeros_like(EM)
        # every chunk is prompted on its OWN most-open frame (points from the dark pupil) and propagated both ways:
        # carrying masks between chunks failed after blinks (BN R Pupil: the 'eye' object turned into the iris).
        # A chunk without an open frame (long closure) falls back to the nearest prompted chunk's mask.
        # Chunks of CHUNK frames, each with an overlap of SEED_WIN frames beyond its end; a seed MASK (best of SAM's 3
        # candidates) at the most-open frame of every SEED_WIN window. TWO passes per chunk: forward from the first
        # seed (+ backward to the chunk start) and backward from the last seed. SAM 2 keeps predicting 'absent' after an
        # object vanished (blink) even right after a fresh seed (BN R Pupil: seed at 140, gone by 150), so each frame
        # takes the pass that still sees the eye; both empty = a real closure. Only [a, a+CHUNK) is written.
        latest = {}; pf = []; seedscore = []
        for a in range(0, N, CHUNK):
            b = min(N, a+CHUNK); d = os.path.join(tmp, "c%06d" % a); os.makedirs(d)
            for j, f in enumerate(files[a:b]): os.link(f, os.path.join(d, "%06d.jpg" % j))
            bos = [(w0, best_open(files[a+w0:min(b, a+w0+SEED_WIN)], step=5)) for w0 in range(0, b-a, SEED_WIN)]
            bos = [(w0+o[0], o[1], o[2], o[3]) for w0, o in bos if o is not None]
            res = {}                                          # frame -> list of (pass, eye mask, pupil mask)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = pred.init_state(video_path=d, offload_video_to_cpu=True, offload_state_to_cpu=True)
                if bos:
                    for kk, cx_, cy_, r_ in bos:
                        Pc = prompts(cx_, cy_, r_, W, H, RL)
                        (me, se_), (mp, sp_) = seed_masks(ipred, cv2.imread(files[a+kk]), Pc, r_)
                        if a+kk < a+CHUNK: seedscore.append((a+kk, se_, sp_)); pf.append(a+kk)
                        pred.add_new_mask(st, frame_idx=kk, obj_id=1, mask=me)
                        pred.add_new_mask(st, frame_idx=kk, obj_id=2, mask=mp)
                    k1 = bos[0][0]; passes = [("F", k1, False), ("F", k1, True)]
                elif latest:
                    for oid in (1, 2):
                        if oid in latest: pred.add_new_mask(st, frame_idx=0, obj_id=oid, mask=latest[oid][1])
                    passes = [("F", 0, False)]
                else: passes = []
                for tag, fi0, rev in passes:
                    for fi, ids, lg in pred.propagate_in_video(st, start_frame_idx=fi0, reverse=rev):
                        if a+fi >= a+CHUNK and tag == "F" and not rev: continue
                        ms = {oid: (lg[j, 0] > 0).cpu().numpy() for j, oid in enumerate(ids)}
                        res.setdefault(fi, []).append((tag, ms.get(1, np.zeros((H, W), bool)), ms.get(2, np.zeros((H, W), bool))))
                pred.reset_state(st)
            for fi in sorted(res):
                n = a+fi
                if n >= min(N, a+CHUNK): continue
                c = res[fi]
                def pick(k):                                   # non-empty first; else the pass whose seed is nearer
                    ne = [x for x in c if x[k].sum() > 50]
                    if not ne: return c[0][k]
                    if len(ne) == 1 or not bos: return ne[0][k]
                    near_b = abs(fi-bos[-1][0]) < abs(fi-bos[0][0])
                    return next((x[k] for x in ne if x[0] == ("B" if near_b else "F")), ne[0][k])
                e, p = pick(1), pick(2)
                for k, v in stats(e, p).items(): S[k][n] = v
                EM[n] = np.packbits(e[::q, ::q][:H//q, :W//q].ravel())[:EM.shape[1]]
                PM[n] = np.packbits(p[::q, ::q][:H//q, :W//q].ravel())[:PM.shape[1]]
                for oid, mk in ((1, e), (2, p)):
                    if mk.sum() > 50 and (oid not in latest or n >= latest[oid][0]): latest[oid] = (n, mk)
            del res; shutil.rmtree(d)
        # REPAIR: the eye object missing (or equal to the pupil) while the pupil is clearly visible = a tracking loss,
        # not a closure (SAM 2 keeps an object 'absent' after a blink even next to a fresh seed). Re-segment those
        # frames one by one with the image predictor, prompted from that frame's own pupil centre.
        pmed = np.nanmedian(S['pup_area']); rep = 0
        bad = np.where((S['pup_area'] > 0.4*pmed) & (S['eye_area'] < 1.5*S['pup_area']))[0]
        for n in bad:
            img = cv2.imread(files[n]); cx_, cy_ = S['pup_cx'][n], S['pup_cy'][n]; r_ = np.sqrt(S['pup_area'][n]/np.pi)
            if not np.isfinite(cx_): continue
            Pc = prompts(cx_, cy_, r_, W, H, RL); (me, se_), _ = seed_masks(ipred, img, Pc, r_)
            pm = np.unpackbits(PM[n])[:(H//q)*(W//q)].reshape(H//q, W//q).astype(bool)
            pfull = cv2.resize(pm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            if me.sum() > 1.5*pfull.sum():
                for k, v in stats(me, pfull).items(): S[k][n] = v
                EM[n] = np.packbits(me[::q, ::q][:H//q, :W//q].ravel())[:EM.shape[1]]; rep += 1
        np.savez_compressed(out_npz, video_time=(vtimes if vtimes is not None else np.arange(N)*np.nan), repaired_frames=rep, **S, eye_mask=EM, pup_mask=PM, mask_shape=np.array([H//q, W//q]), scale=sc*1.0/q,
                            prompts_eye=P[0]/sc, labels_eye=P[1], prompts_pup=P[2]/sc, labels_pup=P[3], prompt_frame=k0, prompt_frames=np.array(pf), seed_scores=np.array(seedscore),
                            src_shape=np.array([H0, W0]), seconds=time.time()-t0)
        return N, time.time()-t0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def restat(npz):
    """recompute the per-frame numbers from the stored 1/4-res masks (after a change to stats())."""
    Z = dict(np.load(npz)); h, w = Z['mask_shape']; q = 1.0/float(Z['scale'])
    for i in range(len(Z['eye_area'])):
        e = np.unpackbits(Z['eye_mask'][i])[:h*w].reshape(h, w).astype(bool); p = np.unpackbits(Z['pup_mask'][i])[:h*w].reshape(h, w).astype(bool)
        for k, v in stats(e, p).items(): Z[k][i] = v*(q if k in ('pup_cx', 'pup_cy', 'eye_height', 'eye_top', 'eye_bot') else q*q if 'area' in k else 1)
    Z['units'] = "pixels of the CROP (masks stored at 1/4 of the SAM frame)"; np.savez_compressed(npz, **Z)


if __name__ == "__main__":
    # usage: python sam_pass.py <subject> [LEFT|RIGHT] [block-name substring ...]   (reads RAW via the manifest)
    import crop_blocks as cb
    from sam2.build_sam import build_sam2_video_predictor, build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    sub = sys.argv[1]; eye = sys.argv[2] if len(sys.argv) > 2 else "LEFT"; want = sys.argv[3:]
    OUTR = os.environ.get("SAM_OUT", "D:/Komisaruk_Lab/Iris Study/SAM")
    pred = build_sam2_video_predictor(CFG, CK, device="cuda"); ipred = SAM2ImagePredictor(build_sam2(CFG, CK, device="cuda"))
    m = json.load(open(os.path.join(cb.MAN, sub+".json")))
    for R in [r for r in m['recordings'] if r['eye'] == eye and any(b['on_video'] for b in r['blocks'])]:
        R['_subject'] = sub; od = os.path.join(OUTR, sub, "%s_%s" % (eye, R['id'])); os.makedirs(od, exist_ok=True)
        cols = cb.picture_cols(os.path.join(cb.RAW, sub, R['parts'][0]['file']))
        for k, b in enumerate([b for b in R['blocks'] if b['on_video']]):
            name = "%02d_%s_f%06d-%06d" % (k+1, b['name'].replace(' ', '_'), b['first'], b['last'])
            if want and not any(w in name for w in want): continue
            if STIMWIN:
                on = b['stim_on_s'] if b['stim_on_s'] is not None else (b['stim_off_s']-20 if b['stim_off_s'] is not None else None)
                if on is None: continue
                b = dict(b); f0 = b['label_frame']+int(round((on-12-b['label_s'])*R['fps']))
                b['first'], b['last'] = max(b['first'], f0), min(b['last'], f0+int(44*R['fps']))
                name += "_stimwin_s%d" % STRIDE
            out = os.path.join(od, name+".sam.npz")
            if os.path.exists(out): print("skip", name); continue
            eb = cb.eye_box(R, b, cols=cols); RL = (eb[1]*min(1.0, 1024/max(cols[1]-cols[0], 1080))/min(1.0, 1024/max(cols[1]-cols[0], 1080))) if eb else None
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                n, sec = run_block(pred, ("raw", R, b, sub, cols, cb.RAW), out, RL, ipred)
            Z = dict(np.load(out)); Z.update(block=json.dumps(b), recording=R['id'], eye=eye, subject=sub, crop_x0=cols[0], fps=R['fps']); np.savez_compressed(out, **Z)
            print("%s %s: %d frames in %.0f s (%.1f fps), repaired %d" % (sub, name, n, sec, n/sec, int(Z['repaired_frames'])), flush=True)
