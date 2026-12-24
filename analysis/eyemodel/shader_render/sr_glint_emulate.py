"""CPU emulation of UNITY_PORTS/01 GlintTracePass (same maths as EyeOptics.hlsl / the shader, numpy) on BN f531, before the
unity-look agent ports it: positions, saturated sizes and axis ratios of every glint vs the real frame, and a side-by-side
picture (real | emulated | difference) for checking by eye. Also calibrates the PSF wing weight on the saturated areas of T and N.
CPU only. usage: sr_glint_emulate.py [wing_weight ...]"""
import os, sys, json, copy, numpy as np, cv2
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import eyeoptics as EO
OUT = "D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/"
RAW = cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", -1).astype(np.float32)
P = dict(T_ab=(1.40, 1.64), N_ab=(3.00, 2.60), L_T=170.0, L_N=340.0, L_M=15.0, N2=(-86.03, 2.01, -49.03), N2_r=0.9, L_N2=800.0,
         S_a=(-51.94, -4.74, -47.59), S_b=(-53.86, -8.27, -44.31), S_r=0.65, L_Sa=6.2, L_Sb=1.8, psf=(1.28, 1.92), wing_d=12.5, wing_w=0.10,
         gains=(1.0, 1.0, 0.7))   # calibrated on f531 (README 3)
N_CORTEX = 1.386
P.update(json.loads(os.environ.get("SR_P", "{}")))

eye, sc, _ = EO.bn_eye(); S = copy.deepcopy(EO.SURF); S[1]["R"] = 6.45; eye = EO.Eye(eye.A, eye.a, eye.rp, surf=S); cam = sc.cam
L = {l["name"]: l for l in sc.leds()}

def face(Ld, ab, rad):
    n = EO.unit(np.asarray(Ld["axis"], float)); u = np.cross([0, 1, 0], n); u = u / np.linalg.norm(u); v = np.cross(n, u)
    return dict(c=np.asarray(Ld["pos"], float), n=n, u=u, v=v, ab=np.asarray(ab, float), L=rad)
FT = face(L["LED_temporal [refit]"], P["T_ab"], P["L_T"]); FN = face(L["LED_nasal [refit]"], P["N_ab"], P["L_N"])
FM = face(L["LED_temporal [refit] (mirror image)"], P["T_ab"], P["L_M"])

def hit_ellipse(o, d, F, soft=0.05):
    dn = d @ F["n"]; t = ((F["c"] - o) @ F["n"]) / np.where(dn < -1e-6, dn, np.nan); q = o + t[:, None] * d - F["c"]
    r = np.hypot((q @ F["u"]) / F["ab"][0], (q @ F["v"]) / F["ab"][1]); m = soft / F["ab"].min()
    x = np.clip((r - (1 - m)) / (2 * m), 0, 1); s = 1 - x * x * (3 - 2 * x)
    return np.where((dn < -1e-6) & (t > 0), s, 0.0)

def hit_capsule(o, d, a, b, rad):
    a, b = np.asarray(a, float), np.asarray(b, float); ba = b - a; oa = o - a; baba = ba @ ba; bard = d @ ba; baoa = oa @ ba; rdoa = (d * oa).sum(-1)
    den = baba - bard ** 2; s = np.clip((baoa - bard * rdoa) / np.maximum(den, 1e-8), 0, 1); pa = a + s[:, None] * ba
    t = np.maximum(((pa - o) * d).sum(-1), 0); dm = np.linalg.norm(o + t[:, None] * d - pa, axis=-1)
    return np.exp(-0.5 * (dm / rad) ** 2), s

def schlick(f0, c): return f0 + (1 - f0) * (1 - np.clip(c, 0, 1)) ** 5

def radiance(o, d):
    """display-linear glint radiance per camera ray (P1 all sources, P2 / P4 the two LEDs)"""
    t, P0, n0 = eye.isect(0, o, d); ok = np.isfinite(t); R1 = schlick(EO.fresnel0(1, EO.N_COR), -(d * n0).sum(-1))
    r1 = EO.Eye.reflect(d, n0); out = np.zeros(len(o))
    srcP1 = sum(F["L"] * hit_ellipse(P0, r1, F) for F in (FT, FN, FM))
    n2 = EO.unit(-np.asarray(P["N2"])); u2 = np.cross([0, 1, 0], n2); u2 /= np.linalg.norm(u2)
    srcP1 = srcP1 + P["L_N2"] * hit_ellipse(P0, r1, dict(c=np.asarray(P["N2"]), n=n2, u=u2, v=np.cross(n2, u2), ab=np.array([P["N2_r"]] * 2), L=1))
    g, s = hit_capsule(P0, r1, P["S_a"], P["S_b"], P["S_r"]); srcP1 = srcP1 + g * (P["L_Sa"] + (P["L_Sb"] - P["L_Sa"]) * s)
    out += P["gains"][0] * np.where(ok, R1 * srcP1, 0)
    # P2 / P4 with the same tracer as the purkinje check (throughput (1 - R1)^2 R_k, Schlick at normal-ish incidence)
    for kind, f0, gk in (("P2", EO.fresnel0(EO.N_COR, EO.N_AQ), P["gains"][1]), ("P4", EO.fresnel0(N_CORTEX, EO.N_VIT), P["gains"][2])):
        Pk, rk = eye.trace(o, d, kind); okk = np.all(np.isfinite(rk), -1)
        Pk = np.where(okk[:, None], Pk, 0); rk = np.where(okk[:, None], rk, [0, 0, 1])
        w = (1 - R1) ** 2 * f0
        out += gk * np.where(okk & ok, w * (FT["L"] * hit_ellipse(Pk, rk, FT) + FN["L"] * hit_ellipse(Pk, rk, FN)), 0)
    return np.nan_to_num(out)

def render(box, wing_w):
    x0, x1, y0, y1 = box; xs = np.arange(x0, x1, dtype=float); ys = np.arange(y0, y1, dtype=float); h, w = len(ys), len(xs)
    sx, sy = P["psf"]; acc = np.zeros(h * w); sw = 0
    for j in range(-2, 3):
        for i in range(-2, 3):
            wt = np.exp(-0.5 * (i * i + j * j)); o, d, _, _ = EO.cam_rays(cam, xs + i * sx, ys + j * sy); acc += wt * radiance(o, d); sw += wt
    Lc = acc / sw * (1 - wing_w); Lw = np.zeros(h * w)
    for k in range(16):
        a = 2 * np.pi * ((k % 8) + (0 if k < 8 else 0.5)) / 8; rr = (0.35 if k < 8 else 0.8) * P["wing_d"] / 2
        o, d, _, _ = EO.cam_rays(cam, xs + rr * np.cos(a), ys + rr * np.sin(a)); Lw += radiance(o, d)
    return (Lc + wing_w * Lw / 16).reshape(h, w)

def blob(g, thr, near):
    """area, w, h, h/w of the connected >= thr component nearest 'near' (crop px)"""
    n, lab, st, cen = cv2.connectedComponentsWithStats((g >= thr).astype(np.uint8))
    if n < 2: return None
    k = 1 + int(np.argmin(np.hypot(*(cen[1:] - np.asarray(near)).T)))
    ys, xs = np.nonzero(lab == k); c = np.cov(np.stack([xs, ys])); ev, evec = np.linalg.eigh(c)
    wv, hv = 4 * np.sqrt(c[0, 0]), 4 * np.sqrt(c[1, 1])
    return dict(area=int(st[k, 4]), w=float(wv), h=float(hv), h_over_w=float(hv / wv), centroid=cen[k].tolist())

if __name__ == "__main__":
    wings = [float(a) for a in sys.argv[1:]] or [P["wing_w"]]
    box = (230, 980, 440, 640); x0, y0 = box[0], box[2]
    raw = RAW[box[2]:box[3], box[0]:box[1]]
    res = {}
    for ww in wings:
        Lg = render(box, ww)
        # composite on the RAW background where it is not a glint (raw linearised, minus nothing: the glints are additive on it)
        # lash/glint-free background: the raw crop with every glint-like spot (white top-hat > 12 grey, dilated) inpainted
        r8 = raw.astype(np.uint8); th = cv2.morphologyEx(r8, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
        msk = cv2.dilate((th > 12).astype(np.uint8), np.ones((9, 9), np.uint8)); bg8 = cv2.inpaint(r8, msk, 9, cv2.INPAINT_TELEA)
        bg = np.clip((bg8.astype(np.float32) - 14) / 241, 1e-4, 1) ** (1 / 0.45)
        em = np.clip(14 + 241 * (bg + Lg) ** 0.45, 0, 255)
        r = {}
        for nm, xy in (("T", (293.4, 549.0)), ("N", (772.5, 520.0))):
            near = (xy[0] - x0, xy[1] - y0); r[nm] = dict(real=blob(raw, 250, near), emu=blob(em, 250, near), real140=blob(raw, 140, near), emu140=blob(em, 140, near))
        # peaks of the weak features (top-hat = peak - local median) at the measured offsets
        def peak(img, xy, rad=5):
            # contrast of a faint spot: mean grey in a disc of radius rad about its brightest pixel (searched within 6 px of the
            # nominal position) minus the inpainted background there
            X, Y = int(round(xy[0] - x0)), int(round(xy[1] - y0)); w = img[Y - 6:Y + 7, X - 6:X + 7]; dy, dx = np.unravel_index(np.argmax(w), w.shape)
            X, Y = X - 6 + dx, Y - 6 + dy; yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]; m = xx * xx + yy * yy <= rad * rad
            return float(img[Y - rad:Y + rad + 1, X - rad:X + rad + 1][m].mean() - bg8[Y - rad:Y + rad + 1, X - rad:X + rad + 1][m].mean())
        for nm, xy in (("P2_n", (772.5 - 38, 523)), ("P2_t", (293.4 + 41, 548)), ("S", (772.5 + 18, 546.6)), ("N2", (772.5 + 64, 519)), ("P4_n", (396, 526))):
            r[nm] = dict(real_tophat=peak(raw, xy), emu_tophat=peak(em, xy))
        res[str(ww)] = r; print("wing", ww, json.dumps(r, indent=None), flush=True)
        if ww == wings[-1]:
            d = np.clip(128 + 2 * (raw - em), 0, 255); z = lambda a: cv2.resize(a.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            pic = np.vstack([z(raw), z(em), z(d)]); pic = cv2.cvtColor(pic, cv2.COLOR_GRAY2BGR)
            for i, t in enumerate(["REAL f531 (raw, nothing drawn)", "EMULATED glint pass (analytic), on the raw with its glints inpainted", "real - emulated (128 + 2 x diff)"]):
                cv2.putText(pic, t, (8, 24 + i * 2 * raw.shape[0]), 0, 0.7, (0, 255, 0), 2)
            cv2.imwrite(OUT + "UNITY_PORTS/01_corneal_glints_purkinje/EMULATED_vs_REAL_f531.png", pic)
            np.save(OUT + "_scratch/glint_emu_L.npy", Lg)
    json.dump(dict(params=P, results=res), open(OUT + "UNITY_PORTS/01_corneal_glints_purkinje/emulation_check.json", "w"), indent=1)
