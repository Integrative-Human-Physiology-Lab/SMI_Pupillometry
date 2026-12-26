"""adds the closing clips (full-frame, closing.npy) to the fine map as extra still stretches: 49998-50018 + 50035-50049 (Valentin's marks), 42610-42650, 42700-42738, 42943-43002. -> data/fine_clips.npz"""
import px_fine; from px_fine import *
CL = [[(49998, 50018), (50035, 50049)], [(42610, 42650)], [(42700, 42738)], [(42943, 43002)]]
def main():
    z = np.load(DAT + "ride_prep.npz"); Z = {k: z[k] for k in z.files}; j = np.where(Z["gap"] >= 15)[0]; Z = {k: v[j] for k, v in Z.items()}; F = np.load(DAT + "fine_prep.npz"); CF = {int(g): c for g, c in zip(F["g"], F["C"])}; mm, _ = hour(); A = np.load(DAT + "closing.npy", mmap_mode="r"); G = np.load(DAT + "closing_g.npy").tolist(); Q = np.load(DAT + "hour_pose.npz"); hg = np.load(DAT + "hour_meta.npz")["g"]; val = (Q["src"] >= 0) & (Q["res"] < 6); rl = F["ref_lid"]; X4 = np.arange(363) * 4.
    keys = [k for k in np.argsort(Z["a"]) if int(Z["g"][k]) in CF]; keys = [keys[int(q)] for q in np.linspace(0, len(keys) * .6, 14)]; KI = [(hpl(np.asarray(mm[Z["i"][k]]).astype(np.float32) / 128), CF[int(Z["g"][k])], Z["lid"][k]) for k in keys]; out = {n: [] for n in ("V", "M", "XY", "C", "g", "c", "R", "lid", "st")}; T0t = time.time()
    lidof = lambda c: (lambda q: np.interp(q, *(lambda dx, dy: (X4 + dx, rl + dy))(*lid_shift(c, X4))))(X4)
    for sn, runs in enumerate(CL):
        fr = [g for a, b in runs for g in range(a, b + 1) if g in G]; I = {g: hpl(np.asarray(A[G.index(g)]).astype(np.float32)) for g in fr}; C = {}
        def tomatch(img, Ts, sy):
            """Ts: list of (template picture, its coefs, its lid) -> smooth coefs"""
            D = np.full((1, len(WX), 3), np.nan); D[0, :, 2] = 0
            for (J, cj, lj, gx) in Ts:
                for c, x in enumerate(WX):
                    x0, y0, T = tmpl(J, lj, x)
                    if T.shape != (110, 160): continue
                    dx, dy, v = match(img, T, x0, y0, x0 + gx[0], y0 + gx[1], 34, sy); a, b = lid_shift(cj, float(x))
                    if v > D[0, c, 2]: D[0, c] = [a + dx, b + dy, v]
            med = np.median(D[0, :, 2]); D[0, D[0, :, 2] < .55] = np.nan; c, r = smooth_reg(D); return c[0], r[0], med
        best = None
        for g in fr[::4]:
            for q, (J, cj, lj) in enumerate(KI):
                for gy in (0, 70):
                    c, r, v = tomatch(I[g], [(J, cj, lj, (0, gy))], 60)
                    if np.isfinite(r) and r < 6 and (best is None or v > best[0]): best = (v, g, c, r, q)
        if best is None: print(runs, "no link to the hour samples"); continue
        C[best[1]] = best[2]; print(runs, "linked at", best[1], "ncc %.2f residual %.1f px" % (best[0], best[3]), "dy", round(best[2][4]), flush=True); i0 = fr.index(best[1])
        for d in (1, -1):
            i = i0; last = [fr[i0]]
            while 0 <= i + d < len(fr):
                i += d; g = fr[i]; c, r, v = tomatch(I[g], [(I[q], C[q], lidof(C[q]), (0, 0)) for q in {last[-1], last[max(0, len(last) - 5)], fr[i0]}], 45)
                if not np.isfinite(r) or r > 5 or v < .6: continue
                C[g] = c; last.append(g)
        gs = sorted(C); gi = min(gs, key=lambda g: C[g][4]); n = int(np.argmin(np.where(val, np.abs(hg - gi), 1e9))); P = Q["P"][n]; ps = Pose(*P); T0 = None; circ = [pupil(np.asarray(A[G.index(g)]).astype(np.float32), ps)[0] for g in gs]; circ = [q for q in circ if q is not None and 120 < q[1] < 330]; Rm = float(np.median([q[1] for q in circ])); cm = np.median([q[0] for q in circ], 0); kept = 0
        for g in [gi] + [q for q in gs if q != gi]:
            im = np.asarray(A[G.index(g)]).astype(np.float32); lid = lidof(C[g]); z1 = dict(lid=[lid], c=[cm], R=[Rm]); v, w = values(im, z1, 0); low = (E_[:, 1] > np.interp(E_[:, 0], X4, lidof(C[max(gs, key=lambda q: C[q][4])])) + 60) & (np.hypot(*(E_ - cm).T) > Rm + 12); f = lambda dx, dy: (sm(v, E_[:, 0] + dx, E_[:, 1] + dy, 0), sm(w, E_[:, 0] + dx, E_[:, 1] + dy, 0) > .8)
            if T0 is None: T0 = f(0, 0); sh = (0, 0); q = 1
            else:
                def cost(d): a, m = f(*d); m = m & T0[1] & low; return -np.corrcoef(a[m], T0[0][m])[0, 1] if m.sum() > 300 else 0
                sh = min(((x, y) for x in range(-16, 17, 4) for y in range(-16, 17, 4)), key=cost)
                for h in (2, 1, .5): sh = min(((sh[0] + x, sh[1] + y) for x in (-h, 0, h) for y in (-h, 0, h)), key=cost)
                q = -cost(sh)
            if q < .5: continue
            a, m = f(*sh); kept += 1
            for k, x in dict(V=a.astype(np.float16), M=m & (np.hypot(*(E_ - cm).T) > Rm + 12), XY=(E_ + sh).astype(np.float32), C=C[g], g=g, c=cm + sh, R=Rm, lid=lid.astype(np.float32), st=sn).items(): out[k].append(x)
        print("   lash-registered", len(gs), "of", len(fr), "| eye-registered", kept, "| lash dy", round(min(C[g][4] for g in gs)), "..", round(max(C[g][4] for g in gs)), "| pupil R %.0f" % Rm, "%.0fs" % (time.time() - T0t), flush=True)
    np.savez(DAT + "fine_clips.npz", **{k: np.array(v) for k, v in out.items()})
main()
