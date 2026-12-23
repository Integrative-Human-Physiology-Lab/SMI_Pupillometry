"""v12 BUNDLE: casters chosen by the data. FULL-FRAME px in all inputs / outputs.
For each eye-picked shadow clump (B85, C1086a, C1086b, C315a):
 1 caster CANDIDATES on a grid over the lash band above the shadow (reference steady frame): x = shadow x +-150 px (25 px steps),
   y from the lid border - 5 up to border - 180 (lash line to tips, 25 px steps); each tracked through the reopening with the
   coordinator's tracker (highlights inpainted, high-pass sigma 30, 100 px template, rolling update); kept if NCC >= 0.5 in
   >= 70 % of the frames.
 2 each candidate's rigid 3D position from ITS OWN track (parallax under the per-frame lid rotation of the v11 joint fit),
   least squares, independent of the light.
 3 MOTION score per (candidate, light): rms distance between the shadow track and the candidate's cast shadow (point light L,
   caster rotated with the lid, cast onto the globe), over the frames.
 4 BUNDLE: for every light position on a grid (az -45..45, el -15..55 by 5 deg, r = 45..1000 mm from the globe centre, i.e. >= 30 mm
   outside the cornea), each clump takes its best candidate; total = sum of the clumps' costs; profiles over direction and
   distance; leave-one-clump-out argmins.
 5 SHAPE score for the top candidates at the bundle light: the caster patch's dark structure (band-pass, ref frame) placed at the
   caster depth along its rays, cast from L onto the globe, splatted and blurred (6 px) -> NCC with the shadow patch (band-pass,
   ref frame); reported per candidate and used as a tie-break (cost - 10 x NCC).
 6 continuous refinement of L with the chosen casters; parameter sd from the Jacobian.
usage: v12_bundle.py"""
import sys, os, json, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_bn as G, v4_epochs as E4, v11_joint as J11
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = J11.OUT; OFF = J11.OFF; M = J11.M
V11 = json.load(open(f"{OUT}/v11_joint.json"))["ALL"]; PHIALL = {int(b): {int(t): v for t, v in d.items()} for b, d in V11["phi"].items()}
AZ = np.arange(-45, 46, 5.0); EL = np.arange(-15, 56, 5.0); RS = np.array([45.0, 70.0, 100.0, 150.0, 300.0, 1000.0])
def clumps():
    cl, c3b = J11.build(); ref = {"B85": 99, "C1086a": 1100, "C1086b": 1100, "C315a": 333}
    for c in cl: c.rf = ref[c.name]; c.phi = PHIALL[c.blink] if c.blink in PHIALL else c.theta
    return cl
def candidates(c):
    fr = list(c.Z["frames"]); b = c.Z["border"][fr.index(c.rf)]; sx = c.sh[c.rf][0]; out = []
    P = {k: J11.prep(np.array(M[k])) for k in c.frames}
    for dx in np.arange(-150, 151, 25):
        x = sx + dx
        if x < 60 or x > 1390: continue
        for dy in np.arange(5, 181, 25):
            y = float(b[int(x)]) - dy
            if y < 60: continue
            tr = track_pre(P, c.rf, (x, y), min(c.frames), max(c.frames))
            ok = [t for t in c.frames if t in tr and tr[t][2] >= 0.5]
            if len(ok) >= 0.7 * len(c.frames): out.append(dict(seed=(float(x + OFF), float(y)), track={t: np.array(tr[t][:2], float) for t in ok}))
    return out
def track_pre(P, f0, seed, fa, fb, h=50):
    cx, cy = int(seed[0]), int(seed[1]); tr = {f0: (cx, cy, 1.0)}
    for rng in (range(f0 + 1, fb + 1), range(f0 - 1, fa - 1, -1)):
        tpl = P[f0][cy - h:cy + h, cx - h:cx + h].copy(); px, py = cx, cy
        if tpl.shape != (2 * h, 2 * h): return {}
        for k in rng:
            x0, y0 = px - h - 50, py - h - 90; reg = P[k][max(0, y0):py + h + 90, max(0, x0):px + h + 50]
            if reg.shape[0] < 2 * h or reg.shape[1] < 2 * h: break
            r = cv2.matchTemplate(reg, tpl, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(r); px, py = max(0, x0) + ml[0] + h, max(0, y0) + ml[1] + h; tr[k] = (px, py, float(mv))
            nt = P[k][py - h:py + h, px - h:px + h]
            if nt.shape == tpl.shape: tpl = 0.6 * tpl + 0.4 * nt
    return tr
def caster3d(c, track):
    def res(C): return np.concatenate([(G.proj(G.rot_x(C, c.phi[t] - c.phi[c.ref]))[0] - track[t]) / 5.0 for t in track])
    best = None
    for lam in (60.0, 64.0, 68.0, 72.0):
        C0 = G.rot_x(G.C + lam * G.ray(*track[c.rf]), c.phi[c.ref] - c.phi[c.rf]); r = least_squares(res, C0, x_scale="jac", diff_step=1e-4, max_nfev=80)
        if best is None or r.cost < best.cost: best = r
    return best.x, float(np.sqrt(2 * best.cost / len(best.fun)) * 5.0)
def shadow_cost(c, C, L):
    e = []
    for t in c.sh:
        Ct = G.rot_x(C, c.phi[t] - c.phi[c.ref]); G.DEFAULT_GAZE = c.gaze[t]; S = E4.cast_pt(Ct[None], L)[0]
        e.append(np.linalg.norm(G.proj(S)[0] - c.sh[t]) if np.all(np.isfinite(S)) else 150.0)
    return float(np.sqrt(np.mean(np.minimum(e, 150.0) ** 2)))
def shape_ncc(c, cand, C, L, h=50):
    """caster patch dark structure (ref frame, band-pass) placed at the caster depth along its rays, cast from L -> splat -> NCC with the shadow patch"""
    t = c.rf; P = J11.prep(np.array(M[t])); cx, cy = (np.array(cand["track"][t]) ).astype(int); patch = P[cy - h:cy + h, cx - h:cx + h]
    if patch.shape != (2 * h, 2 * h): return np.nan
    w = np.clip(-patch, 0, None); yy, xx = np.mgrid[cy - h:cy + h, cx - h:cx + h]; sel = w > np.percentile(w, 70)
    Ct = G.rot_x(C, c.phi[t] - c.phi[c.ref]); lam = float((Ct - G.C) @ G.ray(cx, cy)); d = G.ray(xx[sel].astype(float), yy[sel].astype(float)); Pp = G.C + lam * d
    G.DEFAULT_GAZE = c.gaze[t]; S = E4.cast_pt(Pp, L); ok = np.all(np.isfinite(S), 1)
    if ok.sum() < 20: return np.nan
    q, _ = G.proj(S[ok]); sx, sy = c.sh[t]; img = np.zeros((2 * h + 1, 2 * h + 1), np.float32); qi = np.round(q - [sx - h, sy - h]).astype(int); m = (qi[:, 0] >= 0) & (qi[:, 1] >= 0) & (qi[:, 0] <= 2 * h) & (qi[:, 1] <= 2 * h)
    if m.sum() < 20: return 0.0
    np.add.at(img, (qi[m, 1], qi[m, 0]), w[sel][ok][m]); img = cv2.GaussianBlur(img, (0, 0), 6); sp = -P[int(sy) - h:int(sy) + h + 1, int(sx) - h:int(sx) + h + 1]
    if sp.shape != img.shape: return np.nan
    a = img - img.mean(); b = sp - sp.mean(); return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))
def main():
    cl = clumps(); data = {}
    for c in cl:
        cs = candidates(c)
        for k in cs: k["C"], k["self_rms"] = caster3d(c, k["track"])
        data[c.name] = cs; print(c.name, "candidates", len(cs), "self-consistent (track rms < 8 px):", sum(k["self_rms"] < 8 for k in cs), flush=True)
    # cost cube per clump: (candidate, az, el, r)
    cube = {}
    for c in cl:
        cs = data[c.name]; Q = np.full((len(cs), len(AZ), len(EL), len(RS)), 150.0)
        for i, a in enumerate(AZ):
            for j, e in enumerate(EL):
                for k, r_ in enumerate(RS):
                    L = r_ * E4.sdir(a, e)
                    for n, cand in enumerate(cs):
                        if cand["self_rms"] < 8: Q[n, i, j, k] = shadow_cost(c, cand["C"], L)
        cube[c.name] = Q; print("cube", c.name, flush=True)
    best_per = {n: Q.min(0) for n, Q in cube.items()}; tot = sum(best_per.values()) ** 1.0
    tot2 = sum(v ** 2 for v in best_per.values())
    i, j, k = np.unravel_index(np.argmin(tot2), tot2.shape); Lb = (AZ[i], EL[j], RS[k]); print("bundle grid light az %.0f el %.0f r %.0f" % Lb, flush=True)
    loo = {}
    for drop in cube:
        t_ = sum(v ** 2 for n, v in best_per.items() if n != drop); a_, b_, c_ = np.unravel_index(np.argmin(t_), t_.shape); loo[drop] = (float(AZ[a_]), float(EL[b_]), float(RS[c_]))
        print("without", drop, "-> az %.0f el %.0f r %.0f" % loo[drop], flush=True)
    single = {n: tuple(float(v) for v in (AZ[np.unravel_index(np.argmin(Q), Q.shape)[0]], EL[np.unravel_index(np.argmin(Q), Q.shape)[1]], RS[np.unravel_index(np.argmin(Q), Q.shape)[2]])) for n, Q in best_per.items()}
    # choice per clump at the bundle light: cost and shape tie-break
    Lv = Lb[2] * E4.sdir(Lb[0], Lb[1]); chosen = {}
    for c in cl:
        cs = data[c.name]; costs = cube[c.name][:, i, j, k]; order = np.argsort(costs)[:6]; rows = []
        for n in order:
            ncc = shape_ncc(c, cs[n], cs[n]["C"], Lv); rows.append(dict(n=int(n), cost=float(costs[n]), shape_ncc=ncc, combined=float(costs[n] - 10 * (ncc if np.isfinite(ncc) else 0)), seed=cs[n]["seed"]))
        rows.sort(key=lambda r: r["combined"]); chosen[c.name] = rows; print(c.name, "chosen", rows[0], "| runner-up", rows[1] if len(rows) > 1 else None, flush=True)
    # continuous refinement with the chosen casters
    def resid(p):
        a, e, lr = p[:3]; L = np.exp(lr) * E4.sdir(a, e); out = []
        for q, c in enumerate(cl):
            cand = data[c.name][chosen[c.name][0]["n"]]; C = p[3 + 3 * q:6 + 3 * q]
            for t in c.frames:
                Ct = G.rot_x(C, c.phi[t] - c.phi[c.ref])
                if t in cand["track"]: out += list((G.proj(Ct)[0] - cand["track"][t]) / 5.0)
                if t in c.sh:
                    G.DEFAULT_GAZE = c.gaze[t]; S = E4.cast_pt(Ct[None], L)[0]; out += list((G.proj(S)[0] - c.sh[t]) / 8.0) if np.all(np.isfinite(S)) else [20.0, 20.0]
        out.append(max(0.0, np.log(45.0) - lr) * 100)   # distance guard: >= 45 mm from the globe centre (>= ~30 mm outside the cornea)
        return np.array(out)
    p0 = np.r_[Lb[0], Lb[1], np.log(Lb[2]), np.concatenate([data[c.name][chosen[c.name][0]["n"]]["C"] for c in cl])]
    rr = least_squares(resid, p0, x_scale="jac", diff_step=1e-4, max_nfev=300); Jm = rr.jac; s2 = 2 * rr.cost / max(len(rr.fun) - len(p0), 1); sd = np.sqrt(np.diag(np.linalg.pinv(Jm.T @ Jm) * s2))
    a, e, lr = rr.x[:3]; print("refined light az %.1f+-%.1f el %.1f+-%.1f r %.0f mm (log sd %.2f)" % (a, sd[0], e, sd[1], np.exp(lr), sd[2]), flush=True)
    prof_r = [float(np.min(tot2[:, :, kk])) for kk in range(len(RS))]; prof_dir = tot2.min(2)
    rep = dict(grid_light=dict(az=float(Lb[0]), el=float(Lb[1]), r=float(Lb[2])), refined=dict(az=float(a), el=float(e), r=float(np.exp(lr)), sd_az=float(sd[0]), sd_el=float(sd[1]), sd_logr=float(sd[2])),
               leave_one_clump_out=loo, single_clump=single, chosen=chosen, profile_r=dict(r=RS.tolist(), cost=prof_r), profile_dir=dict(az=AZ.tolist(), el=EL.tolist(), cost=prof_dir.tolist()),
               candidates={n: [dict(seed=k["seed"], self_rms=k["self_rms"], C=k["C"].tolist(), track_full={int(t): [float(v[0] + OFF), float(v[1])] for t, v in k["track"].items()}) for k in cs] for n, cs in data.items()},
               per_clump_cost_at_light={n: float(best_per[n][i, j, k]) for n in best_per})
    json.dump(rep, open(f"{OUT}/v12_bundle.json", "w"), indent=1, default=float); figures(cl, data, chosen, rep, prof_dir)
def figures(cl, data, chosen, rep, prof_dir):
    cla = cv2.createCLAHE(3.0, (8, 8)); rows = []
    for c in cl:
        t = [];
        for f in (c.frames[2], c.rf):
            g = cla.apply(np.array(M[f])); full = np.zeros((1080, 1920), np.uint8); full[:, OFF:OFF + 1451] = g; im = cv2.cvtColor(full, cv2.COLOR_GRAY2BGR); s = c.sh[f] + [OFF, 0]
            cv2.rectangle(im, (int(s[0]) - 50, int(s[1]) - 50), (int(s[0]) + 50, int(s[1]) + 50), (0, 0, 255), 2)
            for rank, col in ((1, (0, 200, 0)), (0, (0, 255, 0))):
                if rank >= len(chosen[c.name]): continue
                k = data[c.name][chosen[c.name][rank]["n"]]
                if f not in k["track"]: continue
                p = k["track"][f] + [OFF, 0]; x0, y0, x1, y1 = int(p[0]) - 50, int(p[1]) - 50, int(p[0]) + 50, int(p[1]) + 50
                if rank == 0: cv2.rectangle(im, (x0, y0), (x1, y1), col, 2)
                else:
                    for xx in range(x0, x1, 12): cv2.line(im, (xx, y0), (min(xx + 6, x1), y0), col, 2); cv2.line(im, (xx, y1), (min(xx + 6, x1), y1), col, 2)
                    for yy in range(y0, y1, 12): cv2.line(im, (x0, yy), (x0, min(yy + 6, y1)), col, 2); cv2.line(im, (x1, yy), (x1, min(yy + 6, y1)), col, 2)
            X0 = int(s[0]) - 230; Y0 = max(int(s[1]) - 330, 0); cr = im[Y0:Y0 + 460, X0:X0 + 460].copy()
            for x in range(0, 460, 50): cv2.putText(cr, str(X0 + x), (x, 12), 0, 0.4, (0, 255, 255), 1)
            for y in range(0, 460, 50): cv2.putText(cr, str(Y0 + y), (2, y + 10), 0, 0.4, (0, 255, 255), 1)
            ch = chosen[c.name]; txt = f"{c.name} f{f}: chosen cost {ch[0]['cost']:.1f}px ncc {ch[0]['shape_ncc']:.2f}" + (f" | runner-up {ch[1]['cost']:.1f}px ncc {ch[1]['shape_ncc']:.2f}" if len(ch) > 1 else "")
            cv2.putText(cr, txt, (5, 450), 0, 0.42, (255, 255, 255), 1); t.append(cr)
        rows.append(np.hstack(t))
    cv2.imwrite(f"{OUT}/v12_caster_check.png", np.vstack([np.hstack(rows[i:i + 2]) for i in (0, 2)]))
    fig, axs = plt.subplots(1, 2, figsize=(14, 5)); d = np.array(prof_dir); im = axs[0].imshow(np.log10(d.T - d.min() + 1), origin="lower", extent=[AZ[0] - 2.5, AZ[-1] + 2.5, EL[0] - 2.5, EL[-1] + 2.5], cmap="viridis_r", aspect="auto"); fig.colorbar(im, ax=axs[0])
    R = rep["refined"]; axs[0].errorbar(R["az"], R["el"], xerr=R["sd_az"], yerr=R["sd_el"], fmt="*", color="w", ms=15, label=f"bundle: az {R['az']:+.1f} el {R['el']:+.1f}")
    for n, v in rep["leave_one_clump_out"].items(): axs[0].plot(v[0], v[1], "wo", mfc="none", ms=9); axs[0].annotate("w/o " + n, (v[0], v[1]), color="w", fontsize=7)
    for n, v in rep["single_clump"].items(): axs[0].plot(v[0], v[1], "r.", ms=8); axs[0].annotate(n, (v[0], v[1]), color="r", fontsize=7)
    aa = np.linspace(-45, 45, 5); axs[0].plot(aa, -0.30 * aa + 10, "c--", label="v4 ridge"); axs[0].plot(0, 0, "ks"); axs[0].legend(fontsize=7); axs[0].set_xlabel("light az (deg, + nasal)"); axs[0].set_ylabel("el (deg)")
    axs[0].set_title("bundle cost over the light direction (min over distance and casters); circles = leave-one-clump-out", fontsize=9)
    pr = rep["profile_r"]; axs[1].semilogx(pr["r"], np.array(pr["cost"]) - min(pr["cost"]), "k.-"); axs[1].set_xlabel("light distance from the globe centre (mm; >= 45 = 30 mm outside the cornea)"); axs[1].set_ylabel("delta (sum of squared rms, px^2)"); axs[1].set_title("distance profile", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_v12_bundle.png", dpi=95); plt.close(fig)
if __name__ == "__main__":
    main()
