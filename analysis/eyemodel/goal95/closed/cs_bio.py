"""BIOLOGICALLY POSSIBLE lash set, started from a free strand fit. HARD limits, enforced after every optimiser step:
 - count: <= 130 upper, <= 80 lower (StatPearls NBK537278: 90-160 / 75-80), lit strands count as lashes; optional separate FAINT class (peak absorbance <= 0.15), off by default
 - shape: every lash is ONE quadratic curve (curls one way, no S, no loop), total turn <= 90 deg in the image (no measured curl angle is available in the notes: assumption)
 - 3D length <= 12 mm: outer bound only (Valentin, IDEAS #46: no imposed lengths); no typical-length prior; bound hits are counted
 - height 0-5 mm above the skin for both lids (assumption); root on the margin (tether of cs_strands)
Merging: strands that run along each other (closer than 3 px over 60 % of the shorter one, or an end continuing into the next within 8 px / 15 deg) become one before the count is cut by importance.
usage: ALL=1 PHYS=1 cs_bio.py FROM TAG [NUP NLO NFAINT ITS]"""
import cs_strands as CS; from cs_eval import *
FROM, TAG = sys.argv[1], sys.argv[2]; NUP, NLO, NF, ITS = [int(x) for x in (sys.argv[3:7] + ["130", "80", "0", "600"][len(sys.argv[3:7]):])]; TMAX, LMAX, HMAX = math.radians(90), 12.0, 5.0; HE_ = list(HE)
uc = np.linspace(0, 1, NS + 1); Q2 = np.stack([(1 - uc) ** 2, 2 * uc * (1 - uc), uc ** 2], 1); QP = T32(np.linalg.pinv(Q2) @ bsp(NC, NS)); PQ = T32(np.linalg.pinv(bsp(NC, NS)) @ Q2)     # 7 control points -> quadratic Bezier -> 7 control points (exact: a quadratic lies in the cubic spline space)
t0_ = CS.tether; hits = {}
def len3(S):
    q = BM @ S.c; h = CS.hprof(S.h); dr = ray(q[..., 0], q[..., 1]); b = (dr * C0).sum(-1); X = C0 + dr * (-b - torch.sqrt(torch.clamp(b * b - (C0 * C0).sum() + (R_SK + h) ** 2, min=1e-4)))[..., None]; return (X[:, 1:] - X[:, :-1]).norm(dim=-1).sum(1)
def turnQ(P): a, b = P[:, 1] - P[:, 0], P[:, 2] - P[:, 1]; return torch.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).abs(), (a * b).sum(-1))
@torch.no_grad()
def bio(S):
    t0_(S); P = QP @ S.c; v = P[:, 2] - P[:, 0]; n = v.norm(dim=1, keepdim=True); k = n[:, 0] < 12.0        # a strand never shrinks to a point (its direction gradient would be nan)
    if k.any(): u = torch.where(n > 1e-3, v / n.clamp(min=1e-3), torch.tensor([0.0, 1.0], device=dev)); P[k, 2] = P[k, 0] + 12.0 * u[k]; P[k, 1] = P[k, 0] + 6.0 * u[k]
    for _ in range(12):      # too much curl: pull the middle control point towards the chord
        t = turnQ(P); k = t > TMAX
        if not k.any(): break
        P[k, 1] = 0.75 * P[k, 1] + 0.25 * 0.5 * (P[k, 0] + P[k, 2])
    S.h.data.clamp_(0.0, HMAX); S.h.data[:, 0].clamp_(max=0.5); e_ = 0.5 * (S.h.data[:, 0] + S.h.data[:, 2]); S.h.data[:, 1] = torch.minimum(torch.maximum(S.h.data[:, 1], e_ - 0.8), e_ + 0.8); S.la.data.clamp_(max=math.log(2.5))      # smooth arch: mid height within 0.8 mm of the chord
    S.c.data = PQ @ P; L = len3(S); k = L > LMAX
    if k.any(): P[k, 1:] = P[k, :1] + (P[k, 1:] - P[k, :1]) * (LMAX / L[k])[:, None, None].clamp(max=.995); S.c.data = PQ @ P
    hits[S.upper] = (int(k.sum()), int((turnQ(P) > 0.97 * TMAX).sum()), int((S.h > HMAX - .02).any(1).sum()))
CS.tether = bio; NBAD = [0]
def safe(g):
    b = ~torch.isfinite(g)
    if b.any(): NBAD[0] += 1; g = torch.where(b, torch.zeros_like(g), g)
    return g
_train = train
def train(M, *a, **k):
    H_ = [q.register_hook(safe) for S in (M.up, M.lo) for q in S.parameters() if q.requires_grad] + [q.register_hook(safe) for q in (M.p, M.z, M.PU, M.PB, M.b) if q.requires_grad]
    _train(M, *a, **k); [h.remove() for h in H_]; print("  non-finite gradients blocked so far", NBAD[0], flush=True); save(M, TAG + "_ckpt", {})
def merge(S, imp):
    q = (BM @ S.c).detach().cpu().numpy(); lit = (S.lr.mean(1) > -4).cpu().numpy(); o = np.argsort(-imp); keep = []; n = 0
    for i in o:
        dup = False
        for j in keep:
            if lit[i] != lit[j] or np.hypot(*(q[i].mean(0) - q[j].mean(0))) > 90: continue
            D = np.linalg.norm(q[i][:, None] - q[j][None], axis=2); L = [np.linalg.norm(np.diff(q[k], axis=0), axis=1).sum() for k in (i, j)]; s = (D.min(1) if L[0] <= L[1] else D.min(0)); a = q[j][-1] - q[j][-4]; b = q[i][-1] - q[i][-4]
            if (s < 3).mean() > .6: dup = True
            else:
                e = np.linalg.norm(q[i] - q[j][-1], axis=1); m = int(e.argmin())        # j's tip continues along i
                if e[m] < 8 and 0 < m < NS and (q[i][m + 1] - q[i][m - 1]) @ a / (np.linalg.norm(q[i][m + 1] - q[i][m - 1]) * np.linalg.norm(a) + 1e-6) > .966 and L[0] > L[1]:
                    r = np.r_[q[j], q[i][m + 1:]]; s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]; g = np.linspace(0, s_[-1], NS + 1); q[j] = np.stack([np.interp(g, s_, r[:, c]) for c in (0, 1)], 1); S.c.data[j] = T32(BPI @ q[j]); dup = True
            if dup: n += 1; break
        if not dup: keep.append(i)
    return np.array(keep), n
def limit(M, nu, nl, tag):
    for nm, n in (("up", nu), ("lo", nl)):
        S = getattr(M, nm); [q.requires_grad_(True) for q in S.parameters()]; bio(S); v = strength(S) > .04; S = keepS(S, v) if int(v.sum()) > 5 else S; imp = importance(M, S).cpu().numpy(); k, nd = merge(S, imp); k = k[np.argsort(-imp[k])][:n]; print(f"  {tag} {nm}: {len(imp)} strands, {nd} merged, kept {len(k)}, importance kept {imp[k].clip(0).sum() / imp.clip(0).sum():.2f}", flush=True); setattr(M, nm, keepS(S, torch.as_tensor(np.sort(k), device=dev)))
def births(M, nu, nl, thr):
    R, _ = canon_resid(M); r = {}
    for nm, a, b, n, up in (("up", 0, 1, nu, True), ("lo", 1, 0, nl, False)):
        new = trace(R[a], R[b], thr, 2 * n) + trace(-R[a], -R[b], thr, n, g0=110.0); room = int(1.35 * n) - (0 if getattr(M, nm) is None else len(getattr(M, nm).c)); new = sorted(new, key=lambda x: -x[1] * x[2] * np.linalg.norm(np.diff(x[0], axis=0), axis=1).sum())[:max(0, room)]; setattr(M, nm, grow(getattr(M, nm), new, M.K, up)); r[nm] = len(new)
    print("  births", r, flush=True)
def report(M):
    r = {}
    for nm in ("up", "lo"):
        S = getattr(M, nm); L = len3(S).detach().cpu().numpy(); w, a, rd = S.attrs(); t = np.degrees(turnQ(QP @ S.c).detach().cpu().numpy()); h = S.h.detach().cpu().numpy(); r[nm] = dict(n=len(L), lit=int((S.lr.mean(1) > -4).sum()), length_mm=np.percentile(L, [10, 50, 90]).round(2).tolist(), turn_deg=np.percentile(t, [10, 50, 90]).round(0).tolist(), tip_height=np.percentile(h[:, 2], [10, 50, 90]).round(2).tolist(), at_bound_length_turn_height=hits.get(S.upper), contrast=np.percentile(a.max(1)[0].detach().cpu().numpy(), [10, 50, 90]).round(2).tolist())
    return r
if __name__ == "__main__":
    M = load_model(FROM); [q.requires_grad_(True) for o in (M.bg, M.up, M.lo) for q in o.parameters()]; [q.requires_grad_(True) for q in (M.p, M.z, M.PU, M.PB, M.b)]; res = {}
    if len(M.TR0 if hasattr(M, "TR0") else TR) != len(M.p): raise SystemExit("frame set differs from the start model")
    if os.environ.get('SCRATCH') != '1': M.lo.h.data[:] = T32(HPR)        # the free fit's lower heights were impossible
    if os.environ.get("SCRATCH") == "1":        # start from whole lashes traced in the denoised canonical images, not from pieces of the tangle
        M.up = M.lo = None; births(M, NUP, NLO, 0.05)
    limit(M, NUP, NLO, "start"); [setattr(S, "c0", None) or bio(S) or setattr(S, "c0", S.c.detach().clone()) for S in (M.up, M.lo)]
    for r in range(int(os.environ.get('ROUNDS', '3'))): train(M, ITS, tag=f"bio{r}"); births(M, NUP, NLO, 0.05); train(M, ITS // 2, tag=f"bio{r}b"); limit(M, NUP, NLO, f"round {r}"); 
    train(M, int(2.5 * ITS), lr=.6, tag="polish"); res["bio"] = evaluate(M, TAG, ("std",)); save(M, TAG, res); export_mm(M, TAG); rp = report(M); print(json.dumps(rp), flush=True); json.dump(dict(limits=dict(up=NUP, lo=NLO, turn=90, length=LMAX, height=HMAX), report=rp, res=res["bio"]), open(OUT95 + f"bio_{TAG}.json", "w"), indent=1)
