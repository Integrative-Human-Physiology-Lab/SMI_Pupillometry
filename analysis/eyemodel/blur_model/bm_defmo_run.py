"""Run kornia.feature.DeFMO (pretrained, weights from kornia's HF mirror) on the stabilised crops. Runs ONLY in the DeFMO venv
(TOOLS/DeFMO/venv, CPU torch), with python -I. Inputs are read with allow_pickle=False. Writes <rid>_t<t>_out.npz: 24 sub-frame
RGBA (T, 4, H, W) and a sheet."""
import sys, glob, numpy as np, torch, cv2
import kornia.feature as KF
D = sys.argv[1]
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/blur_model"); import safe_legacy_load as SL
W = "D:/Komisaruk_Lab/Iris Study/TOOLS/DeFMO/weights"           # legacy-format pickles: loaded with the restricted unpickler, never torch.load
m = KF.DeFMO(pretrained=False); m.encoder.load_state_dict(SL.load(f"{W}/encoder_best.pt"), strict=True); m.rendering.load_state_dict(SL.load(f"{W}/rendering_best.pt"), strict=True); m.eval()
for f in sorted(glob.glob(f"{D}/*_in.npz")):
    z = np.load(f, allow_pickle=False); im = z["im"].astype(np.float32) / 255; bg = z["bg"].astype(np.float32) / 255
    x = torch.from_numpy(np.concatenate([np.repeat(im[None], 3, 0), np.repeat(bg[None], 3, 0)])[None])
    with torch.no_grad(): y = m(x)[0].numpy()                                  # (24, 4, H, W): RGB appearance + alpha
    np.savez_compressed(f.replace("_in.npz", "_out.npz"), sub=y.astype(np.float16))
    a = y[:, 3]; rgb = y[:, :3].mean(1); recon = (rgb * a).mean(0) + (1 - a.mean(0)) * bg
    tiles = [im, bg, a.mean(0), a[0], a[12], a[23], recon, np.abs(recon - im) * 4]
    names = ["input (stabilised)", "background", "mean alpha", "alpha t0", "alpha t12", "alpha t23", "eq.3 recon", "|recon-in| x4"]
    T = []
    for tt, nm in zip(tiles, names):
        g = cv2.cvtColor((np.clip(tt, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); cv2.putText(g, nm, (4, 14), 0, 0.45, (0, 255, 255), 1); T.append(g)
    cv2.imwrite(f.replace("_in.npz", "_sheet.png"), np.vstack([np.hstack(T[:4]), np.hstack(T[4:])]))
    print(f, "alpha mean %.3f max %.3f, recon MAE %.4f (grey %.1f)" % (a.mean(), a.max(), np.abs(recon - im).mean(), np.abs(recon - im).mean() * 255), flush=True)
