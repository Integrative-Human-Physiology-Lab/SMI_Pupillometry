"""lash_synth/ls_nets.py -- the two networks.

LashNet  (a): EyelashNet's GCA-matting generator (TOOLS/EyelashNet_ours, pretrained EyelashNet weights) fine-tuned on synthetic
              sequences. Input: 3 consecutive grey frames as the 3 'RGB' channels + a constant 'unknown' trimap. Output 5 channels:
              alpha (lash matte), LED-shadow darkening, corneal lash-reflection darkening, cos 2theta, sin 2theta (lash orientation,
              image x right / y down, theta in [0, pi)).
LashFree (b): a small residual U-Net: 3 frames -> the centre frame without lashes / lash shadows / reflections (+ an aux alpha).
Input sizes must be multiples of 32 (tile real frames, see tile_apply)."""
import os, sys, math, torch, torch.nn as nn, torch.nn.functional as F
OURS = os.environ.get("LS_EYELASHNET_OURS", "D:/Komisaruk_Lab/Iris Study/TOOLS/EyelashNet_ours")
PRE = os.environ.get("LS_EYELASHNET_PRE", "D:/Komisaruk_Lab/Iris Study/TOOLS/EyelashNet/weights/EyelashNet/best_model.pth")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SH_SCALE, RF_SCALE = 64.0, 16.0                       # grey units of the shadow / reflection outputs at value 1

class LashNet(nn.Module):
    def __init__(s, pretrained=True):
        super().__init__()
        if OURS not in sys.path: sys.path.insert(0, OURS)
        from networks.generators import get_generator
        s.g = get_generator("resnet_gca_encoder_29", "res_gca_decoder_22")
        if pretrained:
            sd = torch.load(PRE, map_location="cpu", weights_only=True)["state_dict"]
            sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
            missing, unexpected = s.g.load_state_dict(sd, strict=False); s.load_report = (len(missing), len(unexpected))
        old = s.g.decoder.conv2; new = nn.Conv2d(32, 5, old.kernel_size, padding=old.padding)
        with torch.no_grad():
            nn.init.xavier_uniform_(new.weight); new.weight.mul_(0.1); new.bias.zero_()
            new.weight[0] = old.weight[0]; new.bias[0] = old.bias[0]; new.bias[1] = -3.0; new.bias[2] = -3.0
        s.g.decoder.conv2 = new
        s.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1)); s.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
    def forward(s, frames):
        """frames (B, 3, h, w) grey 0..255 (t-1, t, t+1)"""
        x = (frames / 255.0 - s.mean) / s.std; tri = torch.zeros_like(x); tri[:, 1] = 1
        out, _ = s.g(x, tri)
        return dict(alpha=out[:, 0], shadow=out[:, 1], refl=out[:, 2], ocos=2 * out[:, 3] - 1, osin=2 * out[:, 4] - 1)

def _gn(c): return nn.GroupNorm(8, c)
class _Blk(nn.Module):
    def __init__(s, ci, co):
        super().__init__(); s.a = nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), _gn(co), nn.SiLU(), nn.Conv2d(co, co, 3, padding=1), _gn(co), nn.SiLU())
        s.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
    def forward(s, x): return s.a(x) + s.sk(x)

class LashFree(nn.Module):
    def __init__(s, base=32, depth=4):
        super().__init__(); ch = [base * 2 ** i for i in range(depth)]
        s.inc = _Blk(3, ch[0]); s.down = nn.ModuleList([_Blk(ch[i], ch[i + 1]) for i in range(depth - 1)])
        s.mid = nn.Sequential(_Blk(ch[-1], ch[-1]), nn.Conv2d(ch[-1], ch[-1], 3, padding=2, dilation=2), nn.SiLU(), _Blk(ch[-1], ch[-1]))
        s.up = nn.ModuleList([_Blk(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(depth - 1))])
        s.out = nn.Conv2d(ch[0], 2, 3, padding=1)
        with torch.no_grad(): s.out.weight.mul_(0.1); s.out.bias.zero_()
    def forward(s, frames):
        x = frames / 255.0; f = [s.inc(x)]
        for d in s.down: f.append(d(F.avg_pool2d(f[-1], 2)))
        y = s.mid(f[-1])
        for i, u in enumerate(s.up):
            y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False); y = u(torch.cat([y, f[-2 - i]], 1))
        o = s.out(y)
        return dict(lashfree=(frames[:, 1] + 255.0 * o[:, 0]), alpha_aux=torch.sigmoid(o[:, 1] - 3.0))

def tile_apply(fn, frames, tile=512, ov=64, keys=None):
    """run fn on overlapping tiles (multiple of 32) of frames (1, 3, H, W), Hann-blended; returns dict of (H, W) maps"""
    _, _, Hh, Ww = frames.shape; step = tile - ov
    padh = max(0, tile - Hh); padw = max(0, tile - Ww); x = F.pad(frames, (0, padw, 0, padh), mode="replicate"); Hp, Wp = x.shape[-2:]
    ys = list(range(0, max(1, Hp - tile) + 1, step)); xs = list(range(0, max(1, Wp - tile) + 1, step))
    if ys[-1] + tile < Hp: ys.append(Hp - tile)
    if xs[-1] + tile < Wp: xs.append(Wp - tile)
    win = torch.hann_window(tile, periodic=False, device=frames.device).clamp(min=1e-3); win = win[:, None] * win[None]
    acc = None; wsum = torch.zeros(Hp, Wp, device=frames.device)
    for y in ys:
        for x0 in xs:
            o = fn(x[..., y:y + tile, x0:x0 + tile]); keys = keys or list(o.keys())
            if acc is None: acc = {k: torch.zeros(Hp, Wp, device=frames.device) for k in keys}
            for k in keys: acc[k][y:y + tile, x0:x0 + tile] += o[k][0].float() * win
            wsum[y:y + tile, x0:x0 + tile] += win
    return {k: (v / wsum)[:Hh, :Ww] for k, v in acc.items()}
