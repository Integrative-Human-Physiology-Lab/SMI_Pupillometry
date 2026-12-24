"""Figures for LASH_MATCH/montecarlo/RESULTS.md (repo .venv; renders on the GPU via the lock).
  POSTERIOR_LASHES_<run>.png     posterior lash samples (6 configurations, colour = existence probability of the lash's root bin)
                                 reprojected on raw f531 and on a closed frame (C1_g63000 / C1_stack), anchors cyan
  PREDICTIVE_<run>.png           held-out frames: raw | posterior-predictive mean | detector-rigid baseline | residuals
  SWEEP_COMPARE_<group>.png      per-0.4 mm root-bin count of non-anchor lashes: temporal->nasal vs nasal->temporal sweeps (+-1 sd),
                                 with the bins where they disagree marked; and on f531 the lashes of the two sweeps' best particles
  TYPES_<run>.png                every accepted non-regular lash (posterior samples) with its type, zoomed on f531 and its closed view
usage: mc_figs.py RUN_DIR | sweep GROUP"""
import sys, os, json, numpy as np, torch, cv2
import mc_geom as MG, mc_render as MR, mc_views as MV, mc_gpu
import mc_rjmcmc as RJ
PAD, H2, W2 = MR.PAD, MR.H2, MR.W2
COL = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 0, 255), (255, 128, 0), (255, 255, 255)]

def draw(v, marks, colors, thick=1):
    VS = MR.ViewSet([dict(v, mask=v.get("mask", np.ones((H2, W2))))]); im = cv2.cvtColor(np.clip(v["obs"], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if len(marks):
        with torch.no_grad(): q, _, _ = VS.transform(MG.lash_curves(RL, torch.as_tensor(np.array(marks), dtype=torch.float32))[0]); q = q[:, 0, 0].numpy()
        for p, c in zip(q, colors): cv2.polylines(im, [np.round(p).astype(np.int32)], False, c, thick)
    return im

def run_figs(run):
    smp = json.load(open(run + "/samples.json"))["samples"]; tr = json.load(open(run + "/trace.json")); name = os.path.basename(run.rstrip("/"))
    allm = np.concatenate([np.array(s["marks"]) for s in smp]); ns = len(smp)
    bins = np.arange(-1, RL.length + 0.6, 0.4); h, _ = np.histogram(allm[:, 0], bins); ex = h / ns          # mean lashes per bin
    pick = [smp[int(i)] for i in np.linspace(0, ns - 1, min(6, ns)).round().astype(int)]
    tiles = []
    for vn in ("f531", "C1_stack" if os.path.exists(MV.OUTV + "C1_stack.npz") else "C1_g63000", "C2_g31121"):
        if not os.path.exists(MV.OUTV + vn + ".npz"): continue
        v = MV.load_view(vn)
        for sp in pick[:2]:
            M = np.array(sp["marks"]); an = np.array(sp["anchor"]); c = [(255, 255, 0) if a else (0, 0, 255) for a in an]
            im = draw(v, M, c); cv2.putText(im, f"{vn}: sample sweep {sp['sweep']}, {len(M)} lashes (cyan anchors, red drawn)", (5, 20), 0, 0.5, (0, 255, 255), 1); tiles.append(cv2.resize(im, (726, 540)))
    while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(MG.OUT + f"POSTERIOR_LASHES_{name}.png", np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)]))
    # types gallery
    ty = np.round(allm[:, 11]).astype(int); exc = np.where(ty != 0)[0]; v = MV.load_view("f531")
    im = draw(v, allm[exc], [COL[t] for t in ty[exc]])
    y = 20
    for t, nm in enumerate(RJ.TYPES):
        cv2.putText(im, f"{nm}: {np.sum(ty == t) / ns:.1f} per sample", (5, y), 0, 0.45, COL[t], 1); y += 16
    cv2.imwrite(MG.OUT + f"TYPES_{name}.png", cv2.resize(im, None, fx=2, fy=2))
    # predictive (needs heldout.json from mc_eval for the poses); draw raw | posterior mean | detector for 4 held-out frames
    ho = json.load(open(run + "/heldout.json")) if os.path.exists(run + "/heldout.json") else {}
    import mc_eval as ME
    keys = [k for k in ho if not k.startswith("C")][:0] + [k for k in ("R19_t05", "R19_t10", "LS784_t09", "R53_t10") if k in ho] + [k for k in ho if k.startswith("C")][:2]
    P, wv, rho, _ = MG.anchor_polylines(A); rows = []
    for k in keys:
        v = MV.load_view(k); pr = ME.Pred(v, RL)
        post = [ME.chunks_marks(np.array(sp["marks"]), RL) for sp in pick]
        xp = np.array(ho[k].get("POST_pose", [0, 0, 0])); xd = np.array(ho[k].get("DET_pose", [0, 0, 0]))
        ip = np.mean([pr.image(f, xp) for f in post], 0); idt = pr.image(ME.chunks_poly(P, wv, rho), xd); ob = v["obs"]
        u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)
        row = np.hstack([u8(ob), u8(ip), u8(idt), u8(128 + 3 * (ip - ob)), u8(128 + 3 * (idt - ob))])
        cv2.putText(row, f"{k}: raw | posterior predictive (fs {ho[k].get('POST', np.nan):.2f}) | detector rigid (fs {ho[k].get('DET', np.nan):.2f}) | resid x3 post | resid x3 det", (5, 20), 0, 0.6, 255, 2)
        rows.append(cv2.resize(row, None, fx=0.5, fy=0.5))
    if rows: cv2.imwrite(MG.OUT + f"PREDICTIVE_{name}.png", np.vstack(rows))

def sweep_figs(group):
    d = {k: json.load(open(MG.OUT + f"sweeps/sweep_{group}_{k}_s{s}.json")) for k, s in (("tn", 11 if group == "A" else 13), ("nt", 12 if group == "A" else 14))}
    edges = np.array(d["tn"]["edges"]); nb = len(edges) - 1; H = {}
    for k, r in d.items():
        w = np.array(r["weights"]); C = np.zeros((len(r["particles"]), nb))
        for p, pl in enumerate(r["particles"]):
            for m in pl: C[p, np.clip(np.searchsorted(edges, m[0]) - 1, 0, nb - 1)] += 1
        mu = (C * w[:, None]).sum(0); sd = np.sqrt(((C - mu) ** 2 * w[:, None]).sum(0)); H[k] = (mu, sd)
    W, Hh = 1200, 300; img = np.full((Hh, W, 3), 255, np.uint8); xs = lambda i: int(40 + (W - 60) * i / nb); ymax = max(3.0, max(H[k][0].max() + H[k][1].max() for k in H))
    ys = lambda val: int(Hh - 30 - (Hh - 60) * val / ymax)
    dis = np.abs(H["tn"][0] - H["nt"][0]) > (H["tn"][1] + H["nt"][1] + 0.5)
    for i in np.where(dis)[0]: cv2.rectangle(img, (xs(i), 20), (xs(i + 1), Hh - 30), (200, 200, 255), -1)
    for k, c in (("tn", (255, 0, 0)), ("nt", (0, 140, 0))):
        mu, sd = H[k]; pts = np.array([[xs(i + 0.5), ys(mu[i])] for i in range(nb)], np.int32); cv2.polylines(img, [pts], False, c, 2)
        for i in range(nb): cv2.line(img, (xs(i + 0.5), ys(mu[i] - sd[i])), (xs(i + 0.5), ys(mu[i] + sd[i])), c, 1)
    for b in RL.third_bounds[1:3]: x = xs(np.searchsorted(edges, b)); cv2.line(img, (x, 20), (x, Hh - 30), (0, 0, 0), 1)
    cv2.putText(img, f"group {group}: new (non-anchor) lashes per 0.4 mm root bin; blue temporal->nasal, green nasal->temporal (+-1 sd); pink = disagree", (10, 15), 0, 0.45, (0, 0, 0), 1)
    cv2.putText(img, "temporal end (s = 0)", (40, Hh - 8), 0, 0.45, (0, 0, 0), 1); cv2.putText(img, "nasal end", (W - 120, Hh - 8), 0, 0.45, (0, 0, 0), 1)
    v = MV.load_view("f531"); ims = []
    for k, c in (("tn", (255, 0, 0)), ("nt", (0, 200, 0))):
        r = d[k]; p = int(np.argmax(r["weights"])); M = np.array(r["particles"][p]).reshape(-1, 13); ims.append(draw(v, M, [c] * len(M)))
    sv = np.array([0.5 * (edges[i] + edges[i + 1]) for i in np.where(dis)[0]])
    bot = np.hstack([cv2.resize(ims[0][:300], (600, 248)), cv2.resize(ims[1][:300], (600, 248))])
    cv2.imwrite(MG.OUT + f"SWEEP_COMPARE_{group}.png", np.vstack([img, bot]))
    json.dump(dict(disagree_bins_s_mm=sv.tolist(), per_bin={k: dict(mean=H[k][0].tolist(), sd=H[k][1].tolist()) for k in H}, edges=edges.tolist()), open(MG.OUT + f"sweeps/compare_{group}.json", "w"), indent=1)

if __name__ == "__main__":
    mc_gpu.acquire(); A = MG.anchors(); RL = MG.RootLine(A)
    if sys.argv[1] == "sweep": sweep_figs(sys.argv[2])
    else: run_figs(sys.argv[1])
