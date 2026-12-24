"""Lash-free background for montecarlo_v2, built so that it CANNOT erase or smear a lash (coordinator 2026-12-24):
  B(x) = sum over regions r of m_r(x) * softplus(bicubic upsampling of a coarse grid g_r, knot spacing KNOT px)
  - regions: from the 3D model's own G-buffer (Unity meshes): SKIN (head proxy + lid-margin strip) vs EYE (sclera, cornea, iris);
    the region edge (the lid edge) is sharp because it is geometry, not smoothed data;
  - knot spacing 20 px (1.2 mm on the lid) and a second-difference penalty: the field cannot form a 4-8 px wide lash or a 7 px
    lash spacing, so lashes must be explained by lash tubes;
  - fitted JOINTLY with the lashes on the same frame (it is a nuisance parameter of the likelihood, refitted per frame), never a
    morphological closing of the frame (v1), which took every hair-thin dark structure out of the data before scoring."""
import torch, torch.nn.functional as Fn
KNOT = 20.0
class Background(torch.nn.Module):
    def __init__(s, h, w, n_regions, init_lin, dev, knot=KNOT):
        super().__init__(); s.h, s.w = h, w; gh, gw = int(h / knot) + 4, int(w / knot) + 4
        v = torch.log(torch.expm1(torch.as_tensor(init_lin, dtype=torch.float32).clamp(min=1e-3)))
        s.g = torch.nn.Parameter(torch.full((n_regions, 1, gh, gw), float(v), device=dev))
        s.knot = knot
    def field(s):
        f = Fn.interpolate(s.g, size=(int((s.g.shape[2] - 1) * s.knot), int((s.g.shape[3] - 1) * s.knot)), mode="bicubic", align_corners=True)
        o = int(1.5 * s.knot); return Fn.softplus(f[:, 0, o:o + s.h, o:o + s.w])
    def forward(s, region_w):
        """region_w (R, h, w) soft region weights (sum 1) -> B (h, w) linear"""
        return (s.field() * region_w).sum(0)
    def penalty(s):
        g = s.g[:, 0]; d2x = g[:, :, 2:] - 2 * g[:, :, 1:-1] + g[:, :, :-2]; d2y = g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]
        return (d2x ** 2).sum() + (d2y ** 2).sum()
    def init_from(s, obs_lin, region_w, mask):
        """least-squares-ish start: per region, blur of the masked observation at the knot scale"""
        with torch.no_grad():
            k = int(s.knot * 2) | 1; pool = lambda x: Fn.avg_pool2d(x[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
            for r in range(s.g.shape[0]):
                m = region_w[r] * mask; num = pool(obs_lin * m); den = pool(m).clamp(min=1e-4); est = (num / den).clamp(1e-3, 1.0)
                small = Fn.interpolate(est[None, None], size=(s.g.shape[2] - 3, s.g.shape[3] - 3), mode="area")[0, 0]
                small = Fn.pad(small[None, None], (1, 2, 1, 2), mode="replicate")[0, 0]
                s.g[r, 0] = torch.log(torch.expm1(small.clamp(min=1e-3)))
