"""WIDE LID RANGE on raw images. Oriented dark-line score: second derivative ACROSS the projected lash (blur s px) / local contrast, averaged along the lash, equal weight per lash. Lock-on: 6-dof pose of a FROZEN 3D
clump, frame by frame outwards from a known frame, coarse to fine, several starts. Baseline: flat clip-1 shape + affine (6 numbers), locked on the same way. usage: cs_wide.py lash8 | lock"""
from cs_clump4 import *
AR = {}; HC = {}
def raw(f):
    for a in ("49993", "42609", "42700", "42943"):
        if a not in AR: AR[a] = np.load(D_ + "../phone_map/full.npz")[a]
        i = f - int(a)
        if 0 <= i < len(AR[a]): return AR[a][i][:, 235:235 + WP].astype(np.float32)
def hes(f, s):
    if (f, s) not in HC:
        im = np.minimum(raw(f), 200.); im = cv2.medianBlur(im, 3); g = cv2.GaussianBlur(im, (0, 0), s); xx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4; yy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4; xy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4
        n = np.sqrt(cv2.GaussianBlur((xx + yy) ** 2, (0, 0), 25)) + .02; HC[(f, s)] = torch.as_tensor(np.stack([xx / n, xy / n, yy / n])[None])
        if len(HC) > 260: HC.pop(next(iter(HC)))
    return HC[(f, s)]
def line(P, f, s, full=False):      # P (NM, NP, 2)
    t = torch.empty_like(P); t[:, 1:-1] = P[:, 2:] - P[:, :-2]; t[:, 0] = P[:, 1] - P[:, 0]; t[:, -1] = P[:, -1] - P[:, -2]; t = F.normalize(t, dim=-1); H = hes(f, s); h, w = H.shape[2:]; g = torch.stack([P[..., 0] / (w - 1) * 2 - 1, P[..., 1] / (h - 1) * 2 - 1], -1)[None]; v = F.grid_sample(H, g, align_corners=True)[0]; q = v[0] * t[..., 1] ** 2 - 2 * v[1] * t[..., 0] * t[..., 1] + v[2] * t[..., 0] ** 2; q = torch.tanh(q / 2) * 2
    return q if full else q.mean(1)
USE = torch.tensor([2, 3, 5, 6, 9, 10])
def lock(X, f, p0, use=USE, sched=((5., 80, .06), (3., 80, .04), (1.6, 120, .02)), sd=(6, 5, 4, .6, .6, .6)):
    p = p0.clone().requires_grad_(True); sd = T32(sd)
    for s, n, lr in sched:
        op = torch.optim.Adam([p], lr=lr)
        for _ in range(n): op.zero_grad(); l = -line(mv(X, p), f, s)[use].mean() + .03 * (((p - p0) / sd) ** 2).sum(); l.backward(); op.step()
    return p.detach(), float(line(mv(X, p.detach()), f, 1.6)[use].mean())
def multi(X, f, p0, rxs=(0, 2, 4, -2), zs=(0,), **k):
    B = []
    for a in rxs:
        for z in zs: q = p0.clone(); q[0] += a; q[2] += z; p, s = lock(X, f, q, **k); B.append((s, p))
    return sorted(B, key=lambda b: -b[0])
G1 = T32(np.c_[(wV - cen) / sc, np.ones(len(wV))])
def lockaff(f, B0, use=USE):
    B = B0.clone().requires_grad_(True)
    for s, n, lr in ((5., 80, 1.), (3., 80, .5), (1.6, 120, .2)):
        op = torch.optim.Adam([B], lr=lr)
        for _ in range(n): op.zero_grad(); l = -line((G1 @ B).reshape(NM, NP, 2), f, s)[use].mean() + .03 * (((B - B0) / 12.) ** 2).sum(); l.backward(); op.step()
    B = B.detach(); return B, float(line((G1 @ B).reshape(NM, NP, 2), f, 1.6)[use].mean())
def pic(f, items, name, half=(230, 170), z=3):
    im = raw(f); c = np.mean([np.asarray(P)[USE].reshape(-1, 2).mean(0) for _, P in items], 0).astype(int); b = np.maximum(c - half, 0); out = []
    for lab, P in [("", None)] + items:
        a = np.clip(cv2.resize(im[b[1]:b[1] + 2 * half[1], b[0]:b[0] + 2 * half[0]], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) * 1.4, 0, 255).astype(np.uint8); a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        if P is not None:
            for i, q in enumerate(np.asarray(P)): q = (q - b + .5) * z; col = (0, 0, 255) if i in USE.tolist() else ((0, 200, 255) if i == 8 else (200, 120, 0)); cv2.polylines(a, [q.astype(np.int32)], False, col, 1, cv2.LINE_AA); cv2.putText(a, str(i), tuple(int(v) for v in q[0]), 0, .6, col, 2)
        cv2.putText(a, f"{f} {lab}", (10, 25), 0, .8, (255, 255, 255), 2); out.append(a)
    cv2.imwrite(O + name, np.hstack(out))
if __name__ == "__main__" and sys.argv[1] == "lash8":
    out = {}; h, ps, l = fit4(3, 1, ("clip1b", "clip2")); X = lift2(h); print("shape from clips 1+2 only", l, "tips", h[:, -1].numpy().round(1), flush=True); torch.save((h, ps), O + "shape12.pt")
    print("line score at the reference, per lash", line(T32(V), 50009, 1.6).numpy().round(2))
    for f in (42710, 42718, 42724, 42729):
        B = multi(X, f, init2(X, "clip5"), rxs=(0, 3, -3), zs=(0, 3, -3)); P = mv(X, B[0][1]); c = [round(b[0], 3) for b in B]; r = dict(scores=c, pose=B[0][1].numpy().round(2).tolist(), per_lash=line(P, f, 1.6).numpy().round(2).tolist())
        side = []
        for o in range(-26, 27, 2):      # where is the nearest dark line for each lash, sideways of the prediction (pose from the other lashes)
            t = F.normalize(P[:, -1] - P[:, 0], dim=1); n = torch.stack([-t[:, 1], t[:, 0]], 1); side.append(line(P + o * n[:, None], f, 1.6).numpy())
        r["lash8_by_sideways_px"] = {o: round(float(s[8]), 2) for o, s in zip(range(-26, 27, 2), side)}; r["best_offset_each_lash"] = [int(range(-26, 27, 2)[int(np.argmax([s[i] for s in side]))]) for i in range(NM)]
        q0 = fmap(MP[4][f] if f in MP[4] else MP[4][42724], R0.reshape(-1, 2)).reshape(NM, NP, 2) + [PX, 0]; dd = q0 - P.numpy(); t = np.gradient(P.numpy(), axis=1); nn = np.stack([-t[..., 1], t[..., 0]], -1) / np.linalg.norm(t, axis=-1)[..., None]; r["map_minus_3D_across_px"] = np.median((dd * nn).sum(-1), 1).round(1).tolist(); r["map_line_score"] = line(T32(q0), f, 1.6).numpy().round(2).tolist(); out[f] = r; print(f, json.dumps(r), flush=True); pic(f, [("3D from clips 1+2", P.numpy()), ("old map", q0)], f"lash8_{f}.png")
    json.dump(out, open(O + "lash8.json", "w"), indent=1)
CH = [list(range(42955, 42974)), list(range(42616, 42625))]; BLK = list(range(42638, 42650, 2)); FAR = list(range(43000, 43005))
def chain(fitf, st, frames, step):
    out = {}; prev = [st]
    for f in frames:
        c = [prev[-1]] + ([2 * prev[-1] - prev[-2]] if len(prev) > 1 else []); c += [x + d for x in c[:1] for d in step]; B = sorted([fitf(f, x) for x in c], key=lambda b: -b[1]); out[f] = B[0]; prev.append(B[0][0])
    return out
if __name__ == "__main__" and sys.argv[1] == "lock":      # frozen shapes with different common heights, locked on outwards; new frames 42958-42973, 43000-43004, 42621-42624, 42638-42648 were never used for a shape
    assert os.environ.get("DROP8") == "1"; res = {}; rs = lambda *a: T32([*a]); ST = [rs(2, 0, 0, 0, 0, 0), rs(4, 0, 0, 0, 0, 0), rs(-2, 0, 0, 0, 0, 0)]
    FG = ("clip1b", "clip2", "clip3", "clip5")
    def full(fitf, starts, step):
        r = chain(fitf, starts["clip3"], CH[0], step); r.update(chain(fitf, starts["clip2"], CH[1], step)); r.update(chain(fitf, r[42973][0], FAR, step)); r.update(chain(fitf, starts["clip1b"], BLK, step)); return r
    for cm in [float(v) for v in sys.argv[2].split(",")]:
        h, ps, l = fit4(cm, 1, FG, None, cm); X = lift2(h); torch.save((h, ps), O + f"shape_c{cm}.pt"); r = full(lambda f, p: lock(X, f, p), dict(zip(FG, ps)), ST); torch.save({f: v[0] for f, v in r.items()}, O + f"lock_c{cm}.pt"); res[cm] = dict(fit=l, score={f: round(v[1], 3) for f, v in r.items()}); print("common", cm, l, json.dumps(res[cm]["score"]), flush=True)
    if len(sys.argv) > 3:
        st = {g: T32(np.linalg.lstsq(G1.numpy(), aff4(g).reshape(-1, 2).numpy(), rcond=None)[0]) for g in ("clip1b", "clip2", "clip3")}; up = lambda y: T32([[0, 0], [0, 0], [0, y]]); r = full(lockaff, st, [up(-20), up(-40), up(20)]); torch.save({f: v[0] for f, v in r.items()}, O + "lock_affine.pt"); print("affine", json.dumps({f: round(v[1], 3) for f, v in r.items()}), flush=True)
