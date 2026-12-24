"""Review visualisations for Valentin (LASH_MATCH/montecarlo/REVIEW/), CPU only (CUDA_VISIBLE_DEVICES=-1).
Model shown: run B's posterior (runs/cpuB_s3, the only finished chain), rendered with the GLINT optics fixed (focus 73 mm, aperture
3.2 mm; GLINT_SHAPE), camera PSF 1.1 px. Everything at half resolution (the renderer's grid), zoom x3 by pixel replication, grey
values unchanged (raw and model share the same 0-255 display; differences: 128 + (a - b), i.e. mid-grey = 0, no gain).
usage: mc_review.py A | B | C | D"""
import os, sys, json, math, time, numpy as np, torch, cv2
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import mc_geom as MG, mc_render as MR, mc_views as MV, mc_rjmcmc as RJ, mc_eval as ME
MG.FOCUS, MG.APER = float(os.environ.get("RV_FOCUS", 73.0)), float(os.environ.get("RV_APER", 3.2))
OUT = MG.OUT + "REVIEW/" + os.environ.get("RV_SUB", ""); os.makedirs(OUT, exist_ok=True)
RUN = MG.OUT + "runs/cpuB_s3"; H2, W2, PAD = MR.H2, MR.W2, MR.PAD
A_ = MG.anchors(); RL = MG.RootLine(A_)
TR = json.load(open(RUN + "/trace.json")); SM = json.load(open(RUN + "/samples.json"))["samples"]; HO = json.load(open(RUN + "/heldout.json"))
FINAL = np.array(SM[-1]["marks"]); FINAL_AN = np.array(SM[-1]["anchor"])
ZOOM = 3; CW, CH = 150, 100                                                 # crop size, half px
GREY_FLAT = 150.0
u8 = lambda a: np.clip(np.round(a), 0, 255).astype(np.uint8)
def label(im, lines, color=(255, 255, 255)):
    """the label goes in a black strip ABOVE the image: the image itself stays unannotated"""
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im.copy(); lines = lines if isinstance(lines, list) else [lines]
    strip = np.zeros((10 + 20 * len(lines), im.shape[1], 3), np.uint8)
    for k, t in enumerate(lines): cv2.putText(strip, t, (6, 22 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return np.vstack([strip, im])
def pad_to(ims):
    h = max(i.shape[0] for i in ims); return [np.vstack([np.zeros((h - i.shape[0], i.shape[1], 3), np.uint8), i]) for i in ims]
def zoom(a): return cv2.resize(a, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)

def view_set(name, bg="measured", pose=None):
    v = MV.load_view(name); v = dict(v); v.setdefault("mask", np.ones((H2, W2), np.float32))
    if bg == "flat": v["bg"] = np.full_like(v["obs"], float(MG.dec(GREY_FLAT)))
    VS = MR.ViewSet([v])
    if pose is not None:                                                     # held-out test-time pose refit (angle offset, dy, dz)
        VS.rig[0] = VS.rig[0] + MG.T64([0.0, 0.0, pose[1], pose[2], 0.0, 0.0]); VS.prof[0, :, 0] += float(pose[0])
    return v, VS
def render(VS, marks=None, poly=None):
    with torch.no_grad():
        if marks is not None: VS.rebuild(RL, torch.as_tensor(np.asarray(marks), dtype=torch.float32))
        elif poly is not None: VS.rebuild_geom(VS.geom_poly(*poly))
        else: VS.S.zero_()
        return VS.predict(0)
def crop_box(VS, third, marks):
    """crop around the projected lashes rooted in that third (their vertex bbox centre)"""
    th = RL.third_of(marks[:, 0]); M = marks[th == third]
    if not len(M): M = marks
    with torch.no_grad(): q, _, _ = VS.transform(MG.lash_curves(RL, torch.as_tensor(M, dtype=torch.float32))[0]); q = q[:, 0, 0].reshape(-1, 2).numpy()
    ok = (q[:, 0] > 0) & (q[:, 0] < W2) & (q[:, 1] > 0) & (q[:, 1] < H2); q = q[ok] if ok.sum() > 10 else q
    cx, cy = np.median(q[:, 0]), np.median(q[:, 1]); x0 = int(np.clip(cx - CW / 2, 0, W2 - CW)); y0 = int(np.clip(cy - CH / 2, 0, H2 - CH)); return x0, y0
DET = MG.anchor_polylines(A_)[:3]

# ------------------------------------------------------------------------------------------------------------ A: triptychs
FRAMES = [("f531", "open eye, f531 (training view of every run)", None),
          ("R17_t06", "fast reopening frame R17 t06, 3.1 deg/frame (training view of run B)", None),
          ("C1_stack", "closed lid: the 7:21 closed stack (NOT a training view of run B)", None),
          ("R19_t10", "HELD-OUT frame R19 t10 (never used for fitting; pose refit at test time)", "R19_t10")]
def part_A():
    for name, title, ho in FRAMES:
        pose = np.array(HO[ho]["POST_pose"]) if ho else None; dpose = np.array(HO[ho]["DET_pose"]) if ho else None
        v, VS = view_set(name, pose=pose); obs = v["obs"]
        full = render(VS, FINAL)
        _, VSf = view_set(name, bg="flat", pose=pose); alone = render(VSf, FINAL)
        _, VSd = view_set(name, pose=dpose); det = render(VSd, poly=DET)
        rows = []
        for third, nm in ((2, "NASAL"), (1, "CENTRAL"), (0, "TEMPORAL")):
            x0, y0 = crop_box(VS, third, FINAL); sl = (slice(y0, y0 + CH), slice(x0, x0 + CW))
            pan = [label(zoom(u8(obs[sl])), ["RAW frame (nothing drawn on it)"]),
                   label(zoom(u8(alone[sl])), ["lashes alone on flat grey", "(model lashes, no background)"]),
                   label(zoom(u8(full[sl])), ["full model render", "background + lashes"]),
                   label(zoom(u8(128 + obs[sl] - full[sl])), ["difference raw - model", "mid-grey = 0; dark = real darker than model"]),
                   label(zoom(u8(128 + obs[sl] - det[sl])), ["difference raw - detector lashes only", "(baseline; same grey scale)"])]
            r_m = float(np.sqrt(np.mean((obs[sl] - full[sl]) ** 2))); r_d = float(np.sqrt(np.mean((obs[sl] - det[sl]) ** 2)))
            row = np.hstack(pad_to(pan)); bar = np.zeros((28, row.shape[1], 3), np.uint8)
            cv2.putText(bar, f"{nm} third: rms difference raw-model {r_m:.1f} grey, raw-detector baseline {r_d:.1f} grey   (crop x {x0}-{x0 + CW}, y {y0}-{y0 + CH} half-res px)", (6, 20), 0, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
            rows.append(np.vstack([bar, row]))
        head = np.zeros((40, rows[0].shape[1], 3), np.uint8); cv2.putText(head, title + "  |  model = run B posterior (last sample), focus 73 mm, aperture 3.2 mm; half-res pixels shown x3, grey unchanged", (6, 26), 0, 0.6, (255, 255, 255), 1)
        cv2.imwrite(OUT + f"A_triptych_{name}.png", np.vstack([head] + rows)); print("A", name, flush=True)

# ------------------------------------------------------------------------------------------------------------ D: evidence map
def match_prob(m, samples, tol_s=0.15):
    """existence probability: fraction of posterior samples with a lash whose root is within tol_s mm and whose tip direction is
    similar (the lash's 3D tip within 1.5 mm)"""
    with torch.no_grad(): P0, _ = MG.lash_curves(RL, torch.as_tensor(m[None], dtype=torch.float32)); tip = P0[0, -1].numpy()
    hit = 0
    for s in samples:
        M = np.array(s["marks"]); c = M[np.abs(M[:, 0] - m[0]) < tol_s]
        if len(c):
            with torch.no_grad(): P, _ = MG.lash_curves(RL, torch.as_tensor(c, dtype=torch.float32)); d = np.linalg.norm(P[:, -1].numpy() - tip, axis=1)
            hit += int((d < 1.5).any())
    return hit / len(samples)
def part_D():
    names = [n for n in json.load(open(RUN + "/trace.json"))["views"]]
    V = [MV.load_view(n) for n in names]; VS = MR.ViewSet(V, sigma_n=TR["sigma_n"], ll_scale=TR["ll_scale"])
    VS.rebuild(RL, torch.as_tensor(FINAL, dtype=torch.float32))
    gain = []
    for i, m in enumerate(FINAL):
        d, _ = VS.delta(VS.geom(RL, torch.as_tensor(m[None], dtype=torch.float32)), None); gain.append(-d)        # score drop when removed
        if i % 20 == 0: print("D removal", i, flush=True)
    gain = np.array(gain); pex = np.array([match_prob(m, SM[::2]) for m in FINAL])
    draw_D(gain, pex)
def draw_D(gain=None, pex=None):
    if gain is None:
        d = json.load(open(OUT + "D_evidence.json")); gain, pex = np.array(d["gain"]), np.array(d["existence"])
    v, VSf = view_set("f531"); obs = v["obs"]
    with torch.no_grad(): q, _, _ = VSf.transform(MG.lash_curves(RL, torch.as_tensor(FINAL, dtype=torch.float32))[0]); q = q[:, 0, 0].numpy()
    y0, y1 = 0, 300; base = cv2.cvtColor(u8(obs[y0:y1]), cv2.COLOR_GRAY2BGR); base = cv2.resize(base, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    hi = np.percentile(gain[gain > 0], 90) if (gain > 0).any() else 1.0
    def col(g):
        """negative support = RED (removing the lash would IMPROVE the score); 0 = yellow; strong support = green"""
        if g <= 0: return (0, 0, 255)
        t = float(np.clip(g / hi, 0, 1)); return (0, 255, int(255 * (1 - t)))
    order = np.argsort(gain); weakest = order[:15]
    im1 = base.copy(); im2 = base.copy()
    for i, p in enumerate(q):
        pts = np.round((p - [0, y0]) * 2).astype(np.int32); cv2.polylines(im1, [pts], False, col(gain[i]), 2 if FINAL_AN[i] else 1)
        cp = (0, int(255 * pex[i]), int(255 * (1 - pex[i]))); cv2.polylines(im2, [pts], False, cp, 2 if FINAL_AN[i] else 1)
    for rank, i in enumerate(weakest):
        p = np.round((q[i][-1] - [0, y0]) * 2).astype(int); cv2.putText(im1, str(rank + 1), tuple(int(x) for x in p), 0, 0.5, (255, 255, 255), 2); cv2.putText(im1, str(rank + 1), tuple(int(x) for x in p), 0, 0.5, (0, 0, 255), 1)
    raw = label(base.copy(), ["RAW f531 (unannotated), half-res x2"])
    im1 = label(im1, ["EVIDENCE: score lost if the lash is removed (all 13 run-B views)", f"RED = negative support (removing it would improve the score): {int((gain <= 0).sum())} of {len(gain)}; yellow = ~0; green = strong. Thick = detector anchor, thin = added", "numbers = the 15 weakest (list in REVIEW/D_weakest.txt)"])
    im2 = label(im2, ["EXISTENCE PROBABILITY across posterior samples (same root within 0.15 mm, tip within 1.5 mm)", "red = rarely present, green = in every sample"])
    cv2.imwrite(OUT + "D_evidence_map.png", np.vstack([raw, im1, im2]))
    with open(OUT + "D_weakest.txt", "w") as f:
        f.write("rank | lash index | anchor? | type | root s (mm) | third | score lost when removed (log-lik units, all views) | existence prob\n")
        for rank, i in enumerate(weakest):
            f.write(f"{rank + 1} | {i} | {'anchor' if FINAL_AN[i] else 'added'} | {RJ.TYPES[int(round(FINAL[i, 11]))]} | {FINAL[i, 0]:.2f} | {['temporal', 'central', 'nasal'][RL.third_of(FINAL[i, 0])]} | {gain[i]:.2f} | {pex[i]:.2f}\n")
    json.dump(dict(gain=gain.tolist(), existence=pex.tolist(), anchor=FINAL_AN.tolist(), types=FINAL[:, 11].tolist(), s=FINAL[:, 0].tolist()), open(OUT + "D_evidence.json", "w"))
    print("D: negative-support lashes", int((gain < 0).sum()), "of", len(gain), "; added lashes with existence < 0.3:", int(((pex < 0.3) & ~FINAL_AN).sum()), flush=True)

# ------------------------------------------------------------------------------------------------------------ C: score traces
def part_C():
    names = TR["views"]; V = [MV.load_view(n) for n in names]; VS = MR.ViewSet(V, sigma_n=TR["sigma_n"], ll_scale=TR["ll_scale"])
    vh, VSh = view_set("R19_t10", bg="flat", pose=np.array(HO["R19_t10"]["POST_pose"])); vf, VSf = view_set("LS784_t05", bg="flat", pose=np.array(HO["LS784_t05"]["POST_pose"]))
    zb = json.load(open(MG.OUT + "sweeps/sweep_B_tn_s13.json")); MA = np.load(MG.OUT + "anchor_marks.npz")["marks_refined"]
    init = np.r_[MA, np.array(zb["particles"][int(np.argmax(zb["weights"]))]).reshape(-1, 13)]
    states = [("start (sweep)", -1, init)] + [(f"sample {s['sweep']}", s["sweep"], np.array(s["marks"])) for s in SM[::2]]
    def ho_score(vv, VSx, M, key):
        z = np.load([f for f in __import__("glob").glob(MG.LM + f"blur_model/runs/{key.split('_t')[0]}_*_K4_pred_t{int(key.split('_t')[1])}.npz")][0])
        X0, X1, Y0, Y1 = [int(x) for x in z["box"]]; img = ME.up(render(VSx, M))[Y0:Y1, X0:X1]; return ME.fs_corr(img, z["obs"].astype(np.float32), z["mask"])
    if os.environ.get("C_REPLOT") and os.path.exists(OUT + "C_scores.json"):
        rows = json.load(open(OUT + "C_scores.json"))["rows"]; states = []
    else: rows = []
    for lab, sw, M in states:
        with torch.no_grad(): VS.rebuild(RL, torch.as_tensor(M, dtype=torch.float32)); llv = VS.total_ll(per_view=True).cpu().numpy()
        rows.append(dict(state=lab, sweep=sw, ll_per_view=llv.tolist(), ho_slow=ho_score(vh, VSh, M, "R19_t10"), ho_fast=ho_score(vf, VSf, M, "LS784_t05"))); print("C", lab, round(float(llv.sum()), 1), round(rows[-1]["ho_slow"], 3), round(rows[-1]["ho_fast"], 3), flush=True)
    json.dump(dict(views=names, rows=rows), open(OUT + "C_scores.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(15, 9)); x = np.arange(len(rows)); xl = [r["state"].replace("sample ", "s") for r in rows]
    L = np.array([r["ll_per_view"] for r in rows]); L = L - L[0]
    cm = plt.get_cmap("tab20")
    for j, n in enumerate(names): ax[0, 0].plot(x, L[:, j], label=n, color=cm(j % 20), ls=["-", "--", ":"][j % 3], lw=2 if n == "f531" else 1.2)
    ax[0, 0].set_title("training log-likelihood per view (change from the sweep start); fixed optics 73 / 3.2"); ax[0, 0].legend(fontsize=7, ncol=2); ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(xl, rotation=60, fontsize=7)
    ax2 = ax[0, 1]; ax2.plot(x, L.sum(1), "k-", label="training total (all 13 views)"); ax2.set_ylabel("training log-lik change"); ax3 = ax2.twinx()
    ax3.plot(x, [r["ho_slow"] for r in rows], "r-o", label="HELD-OUT slow R19 t10"); ax3.plot(x, [r["ho_fast"] for r in rows], "b-o", label="HELD-OUT fast LS784 t05"); ax3.set_ylabel("held-out fine-structure correlation")
    ax2.set_title("does a better training score give a better held-out score?"); ax2.legend(loc="upper left", fontsize=8); ax3.legend(loc="lower right", fontsize=8); ax2.set_xticks(x); ax2.set_xticklabels(xl, rotation=60, fontsize=7)
    T = TR["trace"]; sw = [t["sweep"] for t in T]
    for k, nm in enumerate(("temporal", "central", "nasal")): ax[1, 0].plot(sw, [t["third"][k] for t in T], label=nm)
    ax[1, 0].axvline(40, color="grey", ls="--"); ax[1, 0].text(41, ax[1, 0].get_ylim()[1] * 0.95, "sampling at T = 1 from here", fontsize=8)
    ax[1, 0].set_title("number of lashes per third vs sweep (run B)"); ax[1, 0].set_xlabel("sweep"); ax[1, 0].legend()
    # acceptance per move type from the log's cumulative counts (every 10 sweeps)
    import re; acc = {}; sws = []
    for line in open(RUN + "/log.txt"):
        if line.startswith("sweep "):
            s_ = int(line.split()[1]); d = dict(re.findall(r"'(\w+)': '(\d+/\d+)'", line)); sws.append(s_)
            for k, vv in d.items(): a, b = map(int, vv.split("/")); acc.setdefault(k, []).append((s_, a, b))
    for k, arr in acc.items():
        arr = np.array(arr); da = np.diff(arr[:, 1]); db = np.diff(arr[:, 2]); r = np.where(db > 0, da / np.maximum(db, 1), np.nan)
        ax[1, 1].plot(arr[1:, 0], r, label=k)
    ax[1, 1].set_title("acceptance rate per move type (per 10-sweep window)"); ax[1, 1].set_xlabel("sweep"); ax[1, 1].legend(fontsize=7, ncol=3)
    plt.tight_layout(); plt.savefig(OUT + "C_score_traces.png", dpi=90)

# ------------------------------------------------------------------------------------------------------------ B: movie
def part_B(n_prop=60, seed=5):
    names = ["f531", "C2_g31121", "R17_t18", "R20_t10"]                      # a subset of run B's training views (CPU speed)
    V = [MV.load_view(n) for n in names]; VS = MR.ViewSet(V, sigma_n=TR["sigma_n"], ll_scale=TR["ll_scale"])
    rng = np.random.default_rng(seed); S = RJ.State(RL, VS, list(FINAL), list(FINAL_AN), rng, T0=1.0)
    p = TR["trace"][-1]; S.lam = np.array(p["lam"]); S.mu = {k: (np.array(v) if isinstance(v, list) else v) for k, v in p["mu"].items()}
    vh, VSh = view_set("R19_t10", bg="flat", pose=np.array(HO["R19_t10"]["POST_pose"]))
    with torch.no_grad(): VSh.rebuild(RL, torch.as_tensor(np.array(S.M), dtype=torch.float32))
    z = np.load([f for f in __import__("glob").glob(MG.LM + "blur_model/runs/R19_*_K4_pred_t10.npz")][0]); X0, X1, Y0, Y1 = [int(x) for x in z["box"]]
    def ho(): return ME.fs_corr(ME.up(VSh.predict(0))[Y0:Y1, X0:X1], z["obs"].astype(np.float32), z["mask"])
    x0, y0 = crop_box(VS, 1, np.array(S.M))                                  # central band crop in f531 (view 0)
    hx, hy = crop_box(VSh, 1, np.array(S.M))
    frames = []; orig = S.try_move; info = {}
    def per_view(old_idx, new_marks):
        go = S.g([S.M[i] for i in old_idx]); gn = S.g(new_marks); org, Ph, Pw = VS.union_patch([go, gn]); idx = VS.patch_index(org, Ph, Pw)
        S0 = VS.S.view(-1)[idx]; dS = torch.zeros_like(S0)
        if go is not None: dS -= torch.log1p(-VS.alpha_patch(go, org, Ph, Pw)).sum(0)
        if gn is not None: dS += torch.log1p(-VS.alpha_patch(gn, org, Ph, Pw)).sum(0)
        B = VS.B.view(-1)[idx]; ob = VS.obs.view(-1)[idx]; m = VS.mask.view(-1)[idx]
        return ((VS.pix_ll(S0 + dS, B, ob, m) - VS.pix_ll(S0, B, ob, m)).sum((1, 2)) * VS.ll_scale).cpu().numpy()
    def wrapped(kind, old_idx, new_marks, log_rest):
        info.clear(); info.update(kind=kind, old=[S.M[i].copy() for i in old_idx], new=[np.array(m) for m in new_marks], dv=per_view(old_idx, new_marks) if np.isfinite(log_rest) else None, lr=log_rest)
        before = VS.predict(0); before_h = VSh.predict(0); h0 = ho()
        ok = orig(kind, old_idx, new_marks, log_rest)
        if ok:
            gh = lambda ms: VSh.geom(RL, torch.as_tensor(np.array(ms), dtype=torch.float32)) if ms else None
            d, st = VSh.delta(gh(info["old"]), gh(info["new"])); VSh.commit(st)
        info.update(ok=ok, before=before, after=VS.predict(0), h0=h0, h1=ho() if ok else h0, bh=before_h, ah=VSh.predict(0)); return ok
    S.try_move = wrapped
    names_move = dict(birth="BIRTH (new lash)", death="DEATH (lash removed)", split="SPLIT (one lash -> two)", merge="MERGE (two lashes -> one)", swap="TAIL SWAP (shapes exchanged)",
                      dswap="DEPTH SWAP", switch="TYPE SWITCH", local0="SHIFT root", local1="BEND (take-off / curl)", local2="YAW / LENGTH", local3="WIDTH / DARKNESS", local4="KINK change")
    t0 = time.time(); skipped = 0
    def in_crop(ms):
        if not ms: return False
        with torch.no_grad(): q, _, _ = VS.transform(MG.lash_curves(RL, torch.as_tensor(np.array(ms), dtype=torch.float32))[0]); q = q[:, 0, 0].reshape(-1, 2).numpy()
        return bool(((q[:, 0] >= x0) & (q[:, 0] < x0 + CW) & (q[:, 1] >= y0) & (q[:, 1] < y0 + CH)).any())
    while len(frames) < n_prop:
        info.clear(); S.step_one()
        if "before" not in info: skipped += 1; continue                        # proposal outside the prior box: nothing rendered
        if not (in_crop(info["old"]) or in_crop(info["new"])): skipped += 1; continue   # the chain ran it, but it does not touch the crop
        sl = (slice(y0, y0 + CH), slice(x0, x0 + CW)); slh = (slice(hy, hy + CH), slice(hx, hx + CW))
        obs = V[0]["obs"]
        def hl(img):
            im = cv2.cvtColor(u8(img), cv2.COLOR_GRAY2BGR); im = zoom(im[sl])
            for col, ms in (((255, 128, 0), info["old"]), ((0, 0, 255), info["new"])):
                if not ms: continue
                with torch.no_grad(): q, _, _ = VS.transform(MG.lash_curves(RL, torch.as_tensor(np.array(ms), dtype=torch.float32))[0]); q = q[:, 0, 0].numpy()
                for pp in q: cv2.polylines(im, [np.round((pp - [x0, y0]) * ZOOM).astype(np.int32)], False, col, 2)
            return im
        mv = names_move.get(info["kind"], info["kind"]); verdict = "ACCEPTED" if info["ok"] else "REJECTED"
        row1 = np.hstack(pad_to([label(zoom(u8(obs[sl])), "RAW f531 central band"), label(zoom(u8(info["before"][sl])), "model BEFORE"),
                          label(hl(info["before"]), [mv, "blue = lash before, red = proposed"]), label(zoom(u8(info["after"][sl])), "model AFTER" + ("" if info["ok"] else " (= before: rejected)")),
                          label(zoom(u8(128 + info["after"][sl] - info["before"][sl])), "after - before (mid-grey = 0)")]))
        row2 = np.hstack(pad_to([label(zoom(u8(vh["obs"][slh])), "RAW held-out frame R19 t10"), label(zoom(u8(info["bh"][slh])), "held-out model before (flat background)"), label(np.zeros_like(zoom(cv2.cvtColor(u8(vh["obs"][slh]), cv2.COLOR_GRAY2BGR))), "(held-out frame: not used to decide)"),
                          label(zoom(u8(info["ah"][slh])), "held-out model after"), label(zoom(u8(128 + info["ah"][slh] - info["bh"][slh])), "held-out after - before")]))
        txt = np.zeros((70, row1.shape[1], 3), np.uint8); dv = info["dv"]
        s1 = f"proposal {len(frames) + 1}: {mv} -> {verdict}   (run B's chain as it is: its last state, its optics focus {MG.FOCUS:.1f} mm / aperture {MG.APER:.2f} mm; scored on 4 of its 13 views)" ; s2 = "score change per training view: " + ("  ".join(f"{n} {d:+.2f}" for n, d in zip(names, dv)) if dv is not None else "n/a") + f"   prior+proposal term {info['lr']:+.2f}"
        s3 = f"held-out fine-structure score R19 t10: {info['h0']:.4f} -> {info['h1']:.4f}   (the held-out frame is NOT used to decide)   |   {skipped} proposals elsewhere on the lid since the start (run, not shown)"
        for k, s_ in enumerate((s1, s2, s3)): cv2.putText(txt, s_, (6, 20 + 22 * k), 0, 0.55, (0, 255, 0) if (k == 0 and info["ok"]) else ((0, 0, 255) if k == 0 else (255, 255, 255)), 1)
        frames.append(np.vstack([txt, row1, row2])); print("B", len(frames), mv, verdict, "%.0f s" % (time.time() - t0), flush=True)
    h, w = frames[0].shape[:2]; vw = cv2.VideoWriter(OUT + "B_movie.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (w, h))
    for f in frames: vw.write(f)
    vw.release()
    pick = [frames[i] for i in np.linspace(0, len(frames) - 1, 12).round().astype(int)]
    sheet = np.vstack([np.hstack([cv2.resize(p, (w // 2, h // 2)) for p in pick[k:k + 2]]) for k in range(0, 12, 2)]); cv2.imwrite(OUT + "B_contact.png", sheet)

if __name__ == "__main__":
    {"A": part_A, "B": part_B, "C": part_C, "D": part_D, "Ddraw": draw_D}[sys.argv[1]]()
