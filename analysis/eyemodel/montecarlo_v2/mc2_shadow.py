"""PREDICTED LED lash shadows of the fitted lashes (NOT fitted to shadows), rendered with the shader agent's renderer
(shader_render/sr_lash.py LashRenderer + its f531 StaticView: the refit LEDs and their hot-mirror image, the exact fraction of the LED disc
covered by each lash tube as seen from the receiver point, iris receivers through the refracting cornea), fed the MEASURED optics.
My own shadow channel (mc2_render.shadow_ratio) darkened the whole band smoothly and is not used.
Shadow-only image = enc(B * Sh) - enc(B): the darkening the lashes' shadows add to the lash-free background, compared with raw - model
(the residual left after the camera-view lashes) where a cast shadow would have to show.
usage: mc2_shadow.py <clump.npz or fit*.npz>  -> REVIEW/J_shadow_prediction.png, shadow/shadow_pred.npz"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("shadow prediction (sr_lash)")
import numpy as np, torch, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shader_render"))
import sr_lash as SL
import mc2_data as DA
OUT = DA.OUT + "shadow/"; os.makedirs(OUT, exist_ok=True); REV = DA.OUT + "REVIEW/"
def main():
    z = np.load(sys.argv[1]); P = torch.as_tensor(z["P3"] if "P3" in z.files else z["P"], dtype=torch.float32, device="cuda")
    N, K, _ = P.shape; rho = torch.as_tensor(z["rho"], dtype=torch.float32, device="cuda"); wv = torch.full((N, K), 0.09, device="cuda") * torch.linspace(1, 0.35, K, device="cuda")[None]
    v = SL.StaticView.load("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/views/f531_data.npz")
    out = {}
    for sh in (True, False):
        R = SL.LashRenderer(v, focus=81.7, aper=0.5, sig0=1.06, shadows=sh, glint_bites=False)
        with torch.no_grad(): Lin, S_cam, S_ch = R.render_linear(dict(P=P, wv=wv, rho=rho))
        out[sh] = Lin
    with torch.no_grad():
        R = SL.LashRenderer(v, focus=81.7, aper=0.5, sig0=1.06, shadows=True, glint_bites=False); g = R.segments(P, wv, rho); S_cam, S_ch = R.maps(*g); S_ch = R.blur_sh(S_ch)
        Ed = v.E; num = (Ed * torch.exp(S_ch[:v.Cd])).sum(0); den = Ed.sum(0); Sh = torch.where(den > 0, num / den.clamp(min=1e-20), torch.ones_like(den))
        shadow_grey = (SL.enc(v.B * Sh) - SL.enc(v.B)).cpu().numpy()
    x0, y0, w, h = int(v.x0), int(v.y0), int(v.w), int(v.h)
    raw = z["obs"]; pm = z["p_m"]; H = min(raw.shape[0], y0 + h)
    shd = np.zeros_like(raw); shd[y0:H, x0:x0 + w] = shadow_grey[:H - y0]
    np.savez_compressed(OUT + "shadow_pred.npz", shadow_grey=shd, Sh=Sh.cpu().numpy(), box=np.array([x0, y0, w, h]))
    u8 = lambda a: np.clip(np.nan_to_num(a), 0, 255).astype(np.uint8)
    res = np.nan_to_num(raw - pm); m = (z["mask"] > 0) & (shd < -0.5)
    corr = float(np.corrcoef(shd[m], res[m])[0, 1]) if m.sum() > 100 else float("nan")
    CR = json.load(open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/crops.json"))["rows"]; rows = []
    for nm in ("temporal", "nasal", "central"):
        c = CR[nm]; sl = (slice(c["y0"], c["y0"] + c["h"]), slice(c["x0"], c["x0"] + c["w"])); Z = lambda a: cv2.resize(cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        rows.append(np.hstack([Z(u8(raw[sl])), Z(u8(128 + 4 * shd[sl])), Z(u8(128 + 2 * res[sl]))]))
    fig = np.vstack(rows); bar = np.zeros((84, fig.shape[1], 3), np.uint8)
    lines = ["J: PREDICTED LED lash shadows of the fitted lashes (not fitted to shadows): shader renderer (sr_lash, exact LED-disc coverage, refit LEDs + hot-mirror image), measured optics",
             "per row (temporal / nasal / central SHADER crops, x3 nearest): RAW | predicted shadow darkening (128 + 4x) | raw - model (128 + 2x): a real cast shadow must show here",
             f"predicted shadow: min {shd.min():.1f} grey, pixels darker than 0.5 grey {int((shd < -0.5).sum())}; correlation with the residual there {corr:+.2f}"]
    for i, t in enumerate(lines): cv2.putText(bar, t, (6, 22 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(REV + "J_shadow_prediction.png", np.vstack([bar, fig])); print("shadow min %.2f grey, n<-0.5: %d, corr with residual %.2f" % (shd.min(), (shd < -0.5).sum(), corr))
if __name__ == "__main__": main()
