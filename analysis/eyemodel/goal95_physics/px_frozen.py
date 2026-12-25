"""Closed lid: do lash shadows add nothing, or did the strands absorb them? Strands FROZEN from the owner's no-shadow fit (snapshot crop_s2). On the 10 held-out frames:
 (a) match of the left-over (log obs - log model) with the shadow those strands cast, all pixels; (b) the same where strands cover < 5 %;
 (c) ABSORPTION: shadow cast by the strong half of the strands alone against the darkness given by the weak half: absorbed shadows make this exceed the null.
Null: 20 shuffled caster sets (each strand slid 0.5-2 mm along the lid). All high-passed (8 px). Lights: solved broad light, two LEDs, each LED, T mirror."""
import sys, os; sys.argv = ["px_joint_closed.py", "true", "0"]
src_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "px_joint_closed.py")).read().rsplit("run()", 1)[0]; exec(compile(src_, "px_joint_closed.py", "exec"))
import cv2
M = Model({k: z[k] for k in ("p", "z", "PU", "PB", "b", "TR")}, 4); M.bg.a.data = T32(z["bga"]); M.bg.m.data = T32(z["bgm"])
for nm in ("up", "lo"):
    c = z[nm + "_c"]; S_ = Strands(c, np.ones(len(c)), np.ones(len(c)), 4, nm == "up"); S_.lr0 = T32(z[nm + "_lr0"]); S_.c0 = T32(z[nm + "_c0"])
    for k in ("c", "h", "lw", "la", "lr", "m"): getattr(S_, k).data = T32(z[f"{nm}_{k}"])
    setattr(M, nm, S_)
M.phys = None; F = tuple(f.detach() for f in M.fields()); la = [M.up.la.data.clone(), M.lo.la.data.clone()]; st = [strength(S_) for S_ in (M.up, M.lo)]; med = float(torch.median(torch.cat(st))); strong = [q >= med for q in st]
def only(which):
    for S_, l, g in zip((M.up, M.lo), la, strong): m = torch.ones_like(g) if which == "all" else (g if which == "strong" else ~g if which == "weak" else torch.zeros_like(g)); q = l.clone(); q[~m] = -12; S_.la.data = q
x0, x1, y0, y1 = [int(k) for k in CROPB.split(",")]; FR = []; lg = lambda q: torch.log((q - BLACK).clamp(min=4)) / GAM
hpf = lambda a, m: (lambda w: np.where(m, a - cv2.GaussianBlur(np.where(m, a, 0).astype(np.float32), (0, 0), 8) / np.maximum(cv2.GaussianBlur(w, (0, 0), 8), 1e-3), 0))(m.astype(np.float32))
for g in HE:
    only("all"); p0, zz = INITF(M, g); keep = {}
    def fn(dp, bb, zf): keep["dp"], keep["bb"] = dp.detach().clone() if torch.is_tensor(dp) else dp, bb.detach().clone() if torch.is_tensor(bb) else bb; return M.render(*compose(p0, dp), zz, bb, F)
    r, im = std_fit(fn, g, None)
    with torch.no_grad():
        R_ = compose(p0, keep["dp"]); im = lg(M.render(*R_, zz, keep["bb"], F)); only("none"); b0 = lg(M.render(*R_, zz, keep["bb"], F)); only("weak"); wk = lg(M.render(*R_, zz, keep["bb"], F)) - b0; m = (mskT[g] > 0).cpu().numpy() if torch.is_tensor(mskT[g]) else mskT[g] > 0; bx = np.zeros_like(m); bx[y0:y1, x0:x1] = True; m = m & bx; FR.append(dict(g=g, R=R_, e=hpf((lg(obsT[g]) - im).cpu().numpy(), m), free=m & ((im - b0).abs().cpu().numpy() < .05), wk=hpf(wk.cpu().numpy(), m), m=m))
print("frames", len(FR), "free share", np.mean([f["free"].sum() / f["m"].sum() for f in FR]).round(3), "left-over sd", np.mean([f["e"][f["m"]].std() for f in FR]).round(3), flush=True)
LS = {"solved broad light": (Ls.copy(), w.copy()), "two LEDs": (np.array([[23.335, -2.377, -23.398], [-23.566, .622, -27.048]], np.float32), np.array([.45, .55])), "LED temporal": (np.array([[23.335, -2.377, -23.398]], np.float32), np.ones(1)), "LED nasal near": (np.array([[-23.566, .622, -27.048]], np.float32), np.ones(1)), "LED nasal far": (np.array([[-63.91, 1.69, -63.15]], np.float32), np.ones(1)), "T mirror image": (np.array([[-40.29, -2.38, -87.03]], np.float32), np.ones(1))}; J = {}
nc = lambda a, b, m: float((a[m] * b[m]).sum() / np.sqrt((a[m] ** 2).sum() * (b[m] ** 2).sum() + 1e-9))
for nm, (l_, w_) in LS.items():
    Lt = T32(l_); lw = torch.nn.Parameter(T32(np.log(w_ + 1e-3))); COND = "true" if nm.startswith("solved") else "leds"; SH_ = Shadow(M); T0 = []
    for sd in range(21):
        SH_.tr = torch.zeros(2000, device=dev) if sd == 0 else T32(np.random.default_rng(100 + sd).uniform(.5, 2, 2000) * np.random.default_rng(200 + sd).choice([-1, 1], 2000)); COND = "shuffled"; r3 = []
        for f in FR:
            with torch.no_grad(): only("all"); s = hpf(SH_(None, None, *f["R"]).cpu().numpy(), f["m"]); only("strong"); q = hpf(SH_(None, None, *f["R"]).cpu().numpy(), f["m"])
            r3.append((nc(f["e"], s, f["m"]), nc(f["e"], s, f["free"]), nc(f["wk"], q, f["m"])))
        T0.append(np.mean(r3, 0))
    T0 = np.array(T0); J[nm] = T0.tolist(); print("%-20s" % nm, " | ".join("%s %.3f (shuffled med %.3f max %.3f, above %d/20)" % (t, T0[0, k], np.median(T0[1:, k]), T0[1:, k].max(), (T0[1:, k] < T0[0, k]).sum()) for k, t in enumerate(("left-over", "left-over, lash-free px", "weak strands on strong shadows"))), flush=True)
json.dump(J, open(OP + "frozen_shadow_test.json", "w"), indent=1)
