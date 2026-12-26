"""Is the own-height gain real parallax or just extra freedom per lash? (1) equal-freedom control: affine per frame + every lash its own drift (4 numbers along the lash, like the height) proportional to the
lid motion, in ONE direction theta common to all lashes; real parallax must win at the epipolar direction (theta = 0: the lid motion direction) and lose across it. (2) heights from the upper half of the passage against the
lower half. (3) the same 3D fit on the tracker's own decoy lines (all lines moved in x). usage: cs_passage_ctl.py N"""
from cs_passage import *; import cs_passage as c
def ctl(n):
    fr, Q, ok, nm, ref = loadn(n); W = ok.float(); c.CEN0 = Q[:, ref].reshape(-1, 2).mean(0); F_ = len(fr); L = len(Q); out = {}; sh = pose0f(Q, W, ref); e0 = (sh[-1] - sh[0]) / (sh[-1] - sh[0]).norm(); sf = sh @ e0 / 40
    held = list(range(1, F_ - 1, 3)) if F_ > 5 else [F_ // 2]; tr = [i for i in range(F_) if i not in held]; rf = tr.index(ref) if ref in tr else int(np.argmin([abs(i - ref) for i in tr]))
    def V(uv, g, ps, s, dr): return view("aff", uv, None, ps) + torch.einsum("nc,lc->ln", BZ, g)[:, None, :, None] * s[None, :, None, None] * dr
    for th in (0, 30, 60, 90, 120, 150):
        a = np.radians(th); dr = T32([e0[0] * np.cos(a) - e0[1] * np.sin(a), e0[0] * np.sin(a) + e0[1] * np.cos(a)]); b0 = fit("aff", Q[:, tr], W[:, tr], rf, its=400); uv, ps, g = b0["uv"].clone().requires_grad_(True), b0["ps"].clone().requires_grad_(True), torch.zeros(L, 4, requires_grad=True)
        op = torch.optim.Adam([dict(params=[uv], lr=.1), dict(params=[ps], lr=.2), dict(params=[g], lr=.2)]); w = W[:, tr] / W[:, tr].sum()
        for i in range(500):
            op.zero_grad(); d = dist(V(uv, g, ps, sf[tr], dr), Q[:, tr]); l = ((d ** 2 / (1 + d ** 2 / 9)).mean(-1) * w).sum() + 1e-5 * (g ** 2).mean() + 3e-5 * ((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).mean(); l.backward(); op.step()
        g = g.detach(); uv = uv.detach(); R = []
        for z in (0, 1):      # affine of the held frames from half of the lashes, the drift scale from the frame's own mean shift
            a_ = torch.arange(L) % 2 == z; q = torch.zeros(len(held), 6); q[:, :2] = sh[held] - sh[tr[rf]]; q.requires_grad_(True); op = torch.optim.Adam([q], lr=.4); w = W[:, held] * a_[:, None]
            for i in range(400): op.zero_grad(); d = dist(V(uv, g, q, sf[held], dr), Q[:, held]); r = 20 * max(0, 1 - i / 200) + 3; l = ((d ** 2 / (1 + d ** 2 / r ** 2)).mean(-1) * w / w.sum(0)).sum(); l.backward(); op.step()
            R.append(torch.where((W[:, held] * (~a_)[:, None] > 0)[..., None], d.detach(), torch.nan))
        d = torch.stack(R).nanmean(0); out[f"own drift, {th} deg from the lid motion"] = (round(float(np.nanmedian(d)), 2), round(float(np.nanpercentile(d, 90)), 2)); print("  drift", th, out[f"own drift, {th} deg from the lid motion"], flush=True)
    HP = lambda h: torch.einsum("nc,lc->ln", BZ, h); half = [list(range(0, F_ // 2 + 1)), list(range(F_ // 2, F_))]; hs = []
    for k in half: s = min([fit("3d", Q[:, k], W[:, k], int(np.argmin([abs(i - ref) for i in k])), h0, 2.) for h0 in (1.5, 5.)], key=lambda r: r["loss"]); hs.append(HP(s["h"]))
    s = min([fit("3d", Q, W, ref, h0, 2.) for h0 in (1.5, 5.)], key=lambda r: r["loss"]); H = HP(s["h"]); m = [x.mean(1).numpy() for x in hs]; out["heights upper half vs lower half of the passage"] = dict(corr_mean_height=round(float(np.corrcoef(*m)[0, 1]), 2), median_abs_diff_after_common_shift=round(float(np.median(abs((m[0] - np.median(m[0])) - (m[1] - np.median(m[1]))))), 2), spread_sd=[round(float(x.std()), 2) for x in m])
    out["all frames"] = dict(mean_height_pct10_50_90=np.percentile(H.mean(1), [10, 50, 90]).round(1).tolist(), tip=np.percentile(H[:, -1], [10, 50, 90]).round(1).tolist(), pose_first=s["ps"][0].numpy().round(2).tolist(), pose_last=s["ps"][-1].numpy().round(2).tolist(), px=float(s["d"].median())); np.savez(O + f"passage_{n}_fit.npz", uv=s["uv"], h=s["h"], ps=s["ps"], names=nm, frames=fr, ref=fr[ref]); print(out["heights upper half vs lower half of the passage"], out["all frames"], flush=True)
    json.dump(out, open(O + f"passage_{n}_controls.json", "w"), indent=1)
if __name__ == "__main__": ctl(ARG[1])
