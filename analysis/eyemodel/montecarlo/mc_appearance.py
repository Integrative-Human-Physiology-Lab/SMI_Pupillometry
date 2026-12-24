"""DIAGNOSIS step (a): single-view sanity on f531 ALONE with the detector anchors only (CPU). Can the renderer reproduce the real lash
appearance (width, darkness, blur)? Optics fixed from the glints (focus 73 mm, aperture 3.2 mm), camera PSF 1.1 px.
  1. Shared appearance of the detector strands (polylines): grid over hair width w, darkness rho and hair radiance l_lash; scored by
     the f531 log-likelihood and by the rms of raw - model in the three A crops.
  2. The smooth anchors (13-mark model) fitted lash by lash (block-coordinate Adam, the other lashes' transmission held fixed) on the
     f531 likelihood + a tether to the detector's own strand points (each detector point within ~2 px of the lash; zig-zags and hooks
     are down-weighted by a Cauchy loss), with shape, width and darkness free.
  3. The f531 triptych (REVIEW/a_f531/) for: the detector baseline (default appearance), the detector with the best shared
     appearance, the smooth anchors after the fit.
usage: mc_appearance.py [passes]"""
import os, sys, json, time, numpy as np, torch, cv2
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import mc_geom as MG, mc_render as MR, mc_views as MV, mc_rjmcmc as RJ
MG.FOCUS, MG.APER = 73.0, 3.2
OUT = MG.OUT + "REVIEW/a_f531/"; os.makedirs(OUT, exist_ok=True)
A_ = MG.anchors(); RL = MG.RootLine(A_); P, wv0, rho0, ids = MG.anchor_polylines(A_)
v = MV.load_view("f531"); TRB = json.load(open(MG.OUT + "runs/cpuB_s3/trace.json")); SIG_N, LLS = TRB["sigma_n"], TRB["ll_scale"]
H2, W2, PAD = MR.H2, MR.W2, MR.PAD
def VSet(l_grey=22.0): return MR.ViewSet([v], sigma_n=SIG_N, ll_scale=LLS, l_lash_grey=l_grey)
CROPS = {"nasal": (471, 60), "central": (197, 23), "temporal": (0, 85)}        # the A crops of f531 (x0, y0), 150 x 100 half px
def crop_rms(pred):
    obs = v["obs"]; return {k: float(np.sqrt(np.mean((obs[y:y + 100, x:x + 150] - pred[y:y + 100, x:x + 150]) ** 2))) for k, (x, y) in CROPS.items()}
def poly_render(VS, w, rho):
    with torch.no_grad(): VS.rebuild_geom(VS.geom_poly(P, torch.full_like(wv0, w), torch.full_like(rho0, rho))); return VS.predict(0), VS.total_ll()

def step1():
    res = []; t0 = time.time()
    for lg in (8.0, 22.0, 40.0):
        VS = VSet(lg)
        for w in (0.05, 0.07, 0.09, 0.11, 0.13):
            for rho in (0.4, 0.55, 0.7, 0.85, 1.0):
                pred, ll = poly_render(VS, w, rho); r = crop_rms(pred); res.append(dict(l_grey=lg, w=w, rho=rho, ll=ll, rms=r, rms_mean=float(np.mean(list(r.values())))))
        print("step1 l_lash", lg, "done %.0f s" % (time.time() - t0), flush=True)
    base = [x for x in res if x["l_grey"] == 22.0 and x["w"] == 0.09 and x["rho"] == 0.85][0]
    best = max(res, key=lambda x: x["ll"]); json.dump(dict(grid=res, best=best), open(OUT + "step1_appearance_grid.json", "w"), indent=1)
    print("detector default-ish (w 0.09, rho 0.85, l 22):", base["ll"], base["rms"]); print("detector BEST appearance:", {k: best[k] for k in ("l_grey", "w", "rho", "ll", "rms")}, flush=True)
    return best

def tether_pts():
    cam = MG.Cam(MG.REF_T)
    with torch.no_grad(): q = cam.proj(P)[0]                                    # full picture px, (N, K, 2)
    return (q - 0.5) / 2                                                         # half px

def step2(best, passes=3):
    VS = VSet(best["l_grey"]); z = np.load(MG.OUT + "anchor_marks.npz"); M = z["marks"].copy(); M[:, 6] = best["w"]; M[:, 7] = best["rho"]; M[:, 11] = 0
    lo, hi = RJ.LO.copy(), np.array([RL.length + 0.5, 0.8, 12.0, 60.0, 40.0, 50.0, 0.18, 1.0, 40.0, 0.85, 90.0, 6.0, 1.5]); C_ = RJ.CONT; M[:, C_] = np.clip(M[:, C_], lo[C_] + 1e-3, hi[C_] - 1e-3)
    Mt = torch.as_tensor(M, dtype=torch.float32); TP = tether_pts()
    with torch.no_grad(): VS.rebuild(RL, Mt)
    ll0 = VS.total_ll(); print("smooth anchors before: ll %.1f rms %s" % (ll0, crop_rms(VS.predict(0))), flush=True)
    free = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12]; lo_t, hi_t = torch.as_tensor(lo, dtype=torch.float32), torch.as_tensor(hi, dtype=torch.float32)
    for ps in range(passes):
        t0 = time.time()
        for i in range(len(Mt)):
            mi = Mt[i:i + 1].clone()
            with torch.no_grad():
                g = VS.geom(RL, mi); org, Ph, Pw = VS.union_patch([g]); org = (org - 12).clamp(min=0); Ph, Pw = min(MR.PMAX, Ph + 24), min(MR.PMAX, Pw + 24)
                idx = VS.patch_index(org, Ph, Pw); S0 = VS.S.view(-1)[idx]; a_old = VS.alpha_patch(g, org, Ph, Pw); S_rest = S0 - torch.log1p(-a_old)[0]
                B = VS.B.view(-1)[idx]; ob = VS.obs.view(-1)[idx]; mk = VS.mask.view(-1)[idx]
            par = mi[:, free].clone().requires_grad_(True); opt = torch.optim.Adam([par], lr=0.02)
            scale = torch.tensor([0.1, 0.05, 0.2, 2.0, 0.5, 2.0, 0.005, 0.03, 0.5, 0.05])   # per-parameter step scale
            par0 = par.detach().clone()
            for it in range(20):
                opt.zero_grad(); mm = mi.clone(); mm[:, free] = par0 + (par - par0) * scale / 0.02
                mm = torch.max(torch.min(mm, hi_t - 1e-3), lo_t + 1e-3)
                gg = VS.geom(RL, mm); a = VS.alpha_patch(gg, org, Ph, Pw)[0]
                ll = VS.pix_ll(S_rest + torch.log1p(-a), B, ob, mk).sum() * VS.ll_scale
                q = gg[0][0, 0, 0]; tp = TP[i]; d = torch.cdist(tp, q).min(1).values; teth = torch.log1p((d / 2.0) ** 2).sum() * 0.5
                loss = -ll + teth; loss.backward(); opt.step()
            with torch.no_grad():
                mm = mi.clone(); mm[:, free] = par0 + (par - par0) * scale / 0.02; mm = torch.max(torch.min(mm, hi_t - 1e-3), lo_t + 1e-3)
                gg = VS.geom(RL, mm); a = VS.alpha_patch(gg, org, Ph, Pw)[0]; VS.S.view(-1).index_copy_(0, idx.reshape(-1), (S_rest + torch.log1p(-a)).reshape(-1)); Mt[i] = mm[0]
        with torch.no_grad(): VS.rebuild(RL, Mt)
        print("pass %d: ll %.1f rms %s (%.0f s)" % (ps, VS.total_ll(), crop_rms(VS.predict(0)), time.time() - t0), flush=True)
    np.savez(OUT + "anchors_f531_fit.npz", marks=Mt.numpy(), l_grey=best["l_grey"], note="smooth anchors fitted on f531 alone (optics 73 / 3.2)")
    return Mt.numpy(), VS

def triptych(best, Mfit):
    import mc_review as RV
    VSd = VSet(22.0); det_default, _ = poly_render(VSd, 0.10, 0.85)
    VSb = VSet(best["l_grey"]); det_best, _ = poly_render(VSb, best["w"], best["rho"])
    VSm = VSet(best["l_grey"])
    with torch.no_grad(): VSm.rebuild(RL, torch.as_tensor(Mfit, dtype=torch.float32))
    full = VSm.predict(0); vf = dict(v); vf["bg"] = np.full_like(v["obs"], float(MG.dec(RV.GREY_FLAT))); VSf = MR.ViewSet([vf], l_lash_grey=best["l_grey"])
    with torch.no_grad(): VSf.rebuild(RL, torch.as_tensor(Mfit, dtype=torch.float32))
    alone = VSf.predict(0); obs = v["obs"]; rows = []
    for nm, (x0, y0) in (("NASAL", CROPS["nasal"]), ("CENTRAL", CROPS["central"]), ("TEMPORAL", CROPS["temporal"])):
        sl = (slice(y0, y0 + 100), slice(x0, x0 + 150)); z = RV.zoom; u = RV.u8
        pan = [RV.label(z(u(obs[sl])), ["RAW frame (nothing drawn on it)"]), RV.label(z(u(alone[sl])), ["fitted anchor lashes alone", "on flat grey"]),
               RV.label(z(u(full[sl])), ["full model render", "background + fitted anchors"]), RV.label(z(u(128 + obs[sl] - full[sl])), ["raw - model (fitted anchors)", "mid-grey = 0"]),
               RV.label(z(u(128 + obs[sl] - det_default[sl])), ["raw - detector strands", "(baseline, default look)"]), RV.label(z(u(128 + obs[sl] - det_best[sl])), ["raw - detector strands", "(best shared look)"])]
        rm = lambda p: float(np.sqrt(np.mean((obs[sl] - p[sl]) ** 2)))
        row = np.hstack(RV.pad_to(pan)); bar = np.zeros((28, row.shape[1], 3), np.uint8)
        cv2.putText(bar, f"{nm}: rms raw-model {rm(full):.2f} grey | detector baseline {rm(det_default):.2f} | detector best look {rm(det_best):.2f}", (6, 20), 0, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        rows.append(np.vstack([bar, row]))
    head = np.zeros((40, rows[0].shape[1], 3), np.uint8); cv2.putText(head, f"STEP (a): f531 ALONE, detector anchors only; optics 73 mm / 3.2 mm; best shared look w {best['w']} mm, darkness {best['rho']}, hair grey {best['l_grey']}", (6, 26), 0, 0.6, (255, 255, 255), 1)
    cv2.imwrite(OUT + "A_triptych_f531_anchors_fit.png", np.vstack([head] + rows))

if __name__ == "__main__":
    passes = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    best = step1(); Mfit, _ = step2(best, passes); triptych(best, Mfit)
