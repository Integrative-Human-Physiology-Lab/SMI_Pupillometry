"""lash_synth/ls_scene.py -- DATA-FREE synthetic eye / lid / lash-clump renderer in the SMI goggle camera geometry.

Everything here is population priors + the goggle device geometry; no study frame, crop or per-subject measurement is read.
  - camera: the rig camera (picture 1451 x 1080, F 4764 px, pos / fwd / up of the device frame, as in SHADER_RENDER views);
  - LEDs: the two goggle LED positions of RIG_REFIT/PROPOSED_RIG_ALL.json (LEFT unit, device level; jittered +-1.5 mm);
  - eye: population cornea (conicoid R 7.2-8.4 mm, Q -0.5..0.05), limbus radius, anterior-chamber depth, pupil 2-7 mm with
    low-order shape harmonics + optional sector bump, gaze +-15 deg, eye position in the goggle over a wide prior;
  - lids: lid sphere about the globe, parabolic margins, margin face, lid band shadow (port 04 idea), tear menisci, crease;
  - lashes: CG-hair CLUMPS (guide strand + children: count / spread / clumping / curl / length / yaw random over wide priors),
    density by thirds, dense temporal tangles, strays and long sagging hairs, upper lashes curl UP; widths taper (mc_geom);
  - light: lambert from the two LEDs + ambient; lash LED shadows (sr_kernels raster3d: exact LED-disc coverage; iris receivers use
    the corneal ENTRY point of the refracted light path, fixed point as SHADER_RENDER port 04); glints = corneal mirror of the LED
    discs, bitten by lashes on the LED path; corneal reflection of the lid skin with the lashes' virtual images (convex mirror);
  - optics: thin lens per lash vertex (sr_lash: sigma = A F |z - s| / (z s) / 4) and per background pixel (depth-varying blur),
    PSF 0.8-1.3 px, tone curve grey = 14 + 241 L^0.45, read + shot noise, 4x4-DCT block quantisation (H.264-like), 30 / 60 fps
    exposure motion blur of the lashes (sr_lash's analytic motion covariance), 3-frame sequences with lid motion.
The lash coverage / shadow maths are the SHADER_RENDER kernels (sr_kernels.cu via sr_lash.ext()), unchanged; a pure-torch
fallback (raster2d_torch / raster3d_torch) gives the same maps on CPU (slow, for tests and kernel cross-checks).

Coordinates: rig mm, +y up, -z toward the camera; LEFT eye: nasal = -x, so nasal is image-RIGHT. Picture px x right, y down."""
import os, sys, math, numpy as np, torch, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "eyemodel", "shader_render"))
W, H = 1451, 1080
CAM = dict(pos=(-0.122, -0.0181, -83.0025), fwd=(-0.02789902, -0.00959966, 0.99956465), up=(-1.99942248e-04, 9.99953920e-01, 9.59781840e-03), F=4764.113)
LED_T, LED_N = (23.335, -2.377, -23.398), (-63.914, 1.688, -63.154)
BLACK, SPAN, GAM = 14.0, 241.0, 0.45
N_CORNEA = 1.3375
K_LASH = 16                       # vertices per strand (15 segments)
CHUNK_L = 40                      # lashes per kernel call (keeps every 16x16 tile list far below the 768 cap)

def enc(L): return BLACK + SPAN * torch.clamp(L, 1e-7, None) ** GAM
def dec(g): return float(np.clip((np.asarray(g, np.float64) - BLACK) / SPAN, 1e-5, None) ** (1.0 / GAM))

_EXT = None
def kernels():
    """the SHADER_RENDER CUDA kernels (compiled once, cached); None on CPU"""
    global _EXT
    if _EXT is None and torch.cuda.is_available():
        # the compiled SHADER_RENDER build (sr_lash.ext() -> load_inline needs ninja + MSVC on PATH only to re-check it)
        pyd = os.environ.get("LS_KERNEL_PYD", "D:/Komisaruk_Lab/IS_TOOLS/_cache/torch_ext/sr_lash_kernels_v2/sr_lash_kernels_v2.pyd")
        try:
            import importlib.machinery, importlib.util
            ld = importlib.machinery.ExtensionFileLoader("sr_lash_kernels_v2", pyd); spec = importlib.util.spec_from_file_location("sr_lash_kernels_v2", pyd, loader=ld)
            _EXT = importlib.util.module_from_spec(spec); ld.exec_module(_EXT)
        except Exception as e:
            print("cached kernel build not loadable (%s); compiling sr_kernels.cu with load_inline" % e, flush=True)
            from torch.utils.cpp_extension import load_inline
            src = open(os.environ.get("LS_SR_KERNELS", os.path.join(HERE, "..", "eyemodel", "shader_render", "sr_kernels.cu")), encoding="utf-8").read()
            decl = ("std::vector<torch::Tensor> bin2d(torch::Tensor seg, int x0, int y0, int w, int h, int cap);\n"
                    "torch::Tensor raster2d(torch::Tensor seg, torch::Tensor segl, torch::Tensor rho, torch::Tensor cnt, torch::Tensor lst, int cap, int x0, int y0, int w, int h, torch::Tensor zocc, int zx, int zy);\n"
                    "std::vector<torch::Tensor> bin3d(torch::Tensor seg, torch::Tensor tsph, torch::Tensor lite, int cap);\n"
                    "torch::Tensor raster3d(torch::Tensor seg, torch::Tensor segl, torch::Tensor rho, torch::Tensor orig, torch::Tensor lite, torch::Tensor cnt, torch::Tensor lst, int cap);\n")
            _EXT = load_inline("ls_sr_kernels", cpp_sources=decl, cuda_sources=src, functions=["bin2d", "raster2d", "bin3d", "raster3d"], extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
    return _EXT

# =============================================================================================== camera
class Cam:
    def __init__(s, dev):
        T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
        fw = np.asarray(CAM["fwd"], float); fw /= np.linalg.norm(fw); up = np.asarray(CAM["up"], float); up -= (up @ fw) * fw; up /= np.linalg.norm(up)
        s.C, s.fw, s.up, s.rt, s.F = T(CAM["pos"]), T(fw), T(up), T(np.cross(up, fw)), float(CAM["F"]); s.dev = dev
    def proj(s, P):
        v = P - s.C; z = (v * s.fw).sum(-1); sx = W / 2 + s.F * (v * s.rt).sum(-1) / z; sy = H / 2 + s.F * (v * s.up).sum(-1) / z
        return torch.stack([W - 1 - sx, H - sy], -1), z
    def rays(s, x0, y0, w, h):
        xp = torch.arange(x0, x0 + w, device=s.dev, dtype=torch.float32); yp = torch.arange(y0, y0 + h, device=s.dev, dtype=torch.float32)
        sx = (W - 1 - xp)[None, :] - W / 2; sy = (H - yp)[:, None] - H / 2
        d = s.fw + s.rt * (sx / s.F)[..., None] + s.up * (sy / s.F)[..., None]
        return d / d.norm(dim=-1, keepdim=True)                                          # (h, w, 3)

# =============================================================================================== priors
def U(r, a, b): return float(r.uniform(a, b))

def sample_params(rng):
    """one synthetic eye + lids + lashes + light + optics + motion: wide population priors (see RESULTS.md, reuse inventory)"""
    p = {}
    # ---- eye
    p["G"] = [U(rng, -2.5, 2.5), U(rng, -2.5, 2.5), U(rng, -4.0, 10.0)]
    p["yaw"], p["pitch"] = U(rng, -15, 15), U(rng, -15, 15)
    p["Rc"], p["Q"], p["A"] = U(rng, 7.2, 8.4), U(rng, -0.5, 0.05), U(rng, 13.0, 14.0)
    p["rL"] = U(rng, 5.5, 6.3)
    a = 1 + p["Q"]; Rc = p["Rc"]; rL = p["rL"]
    p["sL"] = (2 * Rc - math.sqrt(max(4 * Rc * Rc - 4 * a * rL * rL, 1e-6))) / (2 * a)     # apex depth of the limbus plane
    p["sI"] = p["sL"] + U(rng, 0.4, 1.2)                                                    # iris plane depth from the apex
    p["Rs"] = math.hypot(rL, p["A"] - p["sL"])                                              # sclera sphere through the limbus
    p["rp"] = U(rng, 1.0, 3.5)
    p["pc"] = [float(rng.normal(0, 0.15)) - U(rng, 0, 0.3), float(rng.normal(0, 0.15))]     # pupil centre (nasal decentration: -x)
    p["harm"] = [[U(rng, 0, 0.04), U(rng, 0, 2 * np.pi)], [U(rng, 0, 0.02), U(rng, 0, 2 * np.pi)], [U(rng, 0, 0.01), U(rng, 0, 2 * np.pi)]]
    p["sector"] = [U(rng, -0.06, 0.06) if rng.random() < 0.3 else 0.0, U(rng, 0, 2 * np.pi), U(rng, 0.2, 0.6)]   # rel. amp, centre, width (rad)
    p["alb_iris"], p["alb_scl"], p["L_pupil"] = U(rng, 0.03, 0.15), U(rng, 0.25, 0.6), U(rng, 0.0, 0.002)
    p["limb_w"], p["limb_dark"] = U(rng, 0.2, 0.8), U(rng, 0.3, 0.85)
    p["iris_seed"] = int(rng.integers(1 << 30))
    # ---- lids (angular margins on the lid sphere about the globe centre; az > 0 temporal for the LEFT eye)
    p["skin_t"] = U(rng, 0.5, 1.5)
    u = rng.random(); p["U0"] = U(rng, 6, 22) if u < 0.7 else (U(rng, 22, 30) if u < 0.9 else U(rng, -8, 6))
    p["a_u"], p["p_u"], p["skew_u"] = U(rng, 6, 18) / 1600, U(rng, -10, 10), U(rng, -0.6, 0.6) / 64000
    p["L0"], p["a_l"], p["p_l"] = -U(rng, 14, 26), U(rng, 4, 12) / 1600, U(rng, -10, 10)
    p["du"], p["dl"] = U(rng, 0.15, 0.6), U(rng, 0.15, 0.5)                                 # PROJECTED margin face widths, mm (seen obliquely)
    p["lsh_D"], p["lsh_lam"] = U(rng, 0.2, 0.85), U(rng, 0.15, 1.0)                        # lid band shadow on the globe
    p["men_u"], p["men_l"], p["men_w"] = U(rng, 0, 0.25), U(rng, 0, 0.5), U(rng, 0.1, 0.35)
    p["alb_skin"], p["alb_margin"] = U(rng, 0.45, 0.9), U(rng, 0.15, 0.45)
    p["crease"] = [U(rng, 5, 10), U(rng, 0.1, 0.4), U(rng, 0.3, 1.0)] if rng.random() < 0.6 else None
    p["skin_seed"] = int(rng.integers(1 << 30))
    # ---- light
    p["LT"] = list(np.asarray(LED_T) + rng.normal(0, 1.5, 3)); p["LN"] = list(np.asarray(LED_N) + rng.normal(0, 1.5, 3))
    p["IN"], p["rl"], p["amb"] = U(rng, 0.4, 3.0), [U(rng, 0.8, 3.0), U(rng, 0.8, 3.0)], U(rng, 0.0, 0.08)
    p["Kg"], p["skin_grey"] = U(rng, 4, 12), U(rng, 90, 190)
    p["env_th"] = [U(rng, 15, 40), U(rng, 20, 45)]                                          # reflected elevation that sees lid skin
    p["fresnel"] = U(rng, 0.02, 0.035)
    p["sss_px"] = U(rng, 4, 30)
    p["skin_spec"] = (U(rng, 0.0, 1.5) if rng.random() < 0.6 else 0.0, U(rng, 15, 80)); p["hot_frac"] = float(np.exp(rng.uniform(np.log(2e-5), np.log(6e-4))))
    # the lash's own (lit) grey: dark against skin / sclera, but BRIGHTER than the pupil floor (WT's lash over the pupil is bright)
    p["lash_grey"] = U(rng, 4, 30) if rng.random() < 0.6 else U(rng, 30, 90)
    # v3: LED-lit hair lobes (R specular streak, TT forward scatter), relative to the lid-skin radiance; ~1/3 of eyes unlit
    p["lash_light"] = dict(ks=(0.0 if rng.random() < 0.3 else float(np.exp(rng.uniform(np.log(0.2), np.log(5.0))))), n=U(rng, 4, 80),
                           kt=(0.0 if rng.random() < 0.5 else U(rng, 0.0, 1.0)), m=U(rng, 3, 16))
    # v3 sensor structure: banding and a real NIR dark-floor texture (if the PopEYE bank is loaded)
    p["band"] = (U(rng, 0.0, 1.5) if rng.random() < 0.6 else 0.0, U(rng, 3, 40), U(rng, 0, 6.28)); p["floor_amp"] = U(rng, 0.0, 1.5) if rng.random() < 0.7 else 0.0
    # ---- optics
    p["focus"], p["aper"], p["psf"] = U(rng, 70, 90), float(np.exp(rng.uniform(np.log(0.3), np.log(3.0)))), U(rng, 0.8, 1.3)
    p["fps"] = 30 if rng.random() < 0.5 else 60; p["shutter"] = U(rng, 0.2, 1.0)
    p["sig_r"], p["kap"] = U(rng, 1.5, 4.0), U(rng, 0, 0.12); p["q_dct"] = U(rng, 0, 8) if rng.random() < 0.8 else 0.0
    p["fpn"] = (U(rng, 0.0, 5.0), U(rng, 0.0, 3.0), U(rng, 0.0, 1.5))                       # fixed-pattern sigmas: pixel, column, row (grey)
    # ---- motion over the 3-frame sequence
    p["lid_v"] = float(rng.normal(0, 10)) if rng.random() < 0.75 else float(rng.choice([-1, 1]) * rng.uniform(50, 250))   # deg/s
    p["gaze_jit"] = [list(rng.normal(0, 0.15, 2)) for _ in range(3)]
    # ---- lashes: half the eyes from the wide CG-clump prior, half from the literature prior (v3)
    if rng.random() < 0.5: p["lash"] = sample_lashes(rng, p); p["lash_prior"] = "wide"
    else: p["lash"] = sample_lashes_lit(rng, p); p["lash_prior"] = "literature"
    return p

def sample_lashes_lit(rng, p):
    """LITERATURE prior (EYE_ANATOMY_REFERENCE/EYELASH_BIOLOGY/README.md), mapped to this generator's strand parameters:
      upper N ~ 130 +- 25 (Kerbiriou 2024; Aumond 2018: 90-160), root density peaking at 0.6 of the lash line from the inner canthus
        (Beta(3.4, 2.6)); the nasal end medial to the punctum bare (first 5 %);
      length 7.5 +- 1 mm (Kikuchi 2015, Glaser 2014), longest temporally (Kerbiriou), cap 12 mm; ~10 % regrowing lashes 2-4 mm;
      near-circular arcs, total turn 0.36 rad (Kerbiriou), root curvature > tip (Tohmyoh 2018: k0 = 1.3, k1 = 0.7 x mean);
        25-60 % 'straight' lashes (Kikuchi: curly in 40-76 %), turn ~ 0.1 rad;
      take-off: Kikuchi's root angle 66.6 +- 14 deg from vertical (upper), 95 +- 10 deg (lower) -> initial elevation above the horizontal
        (Kerbiriou's pitch -0.8 +- 0.15 rad is in his own lid frame, which I could not map reliably: not used);
      yaw 0 -> +0.2 rad from nasal to temporal (Kerbiriou); diameter 0.06-0.085 mm (Fukami 2014: 78 x 64 um);
      NIR translucency: black lashes transmit ~33-45 % through a central chord -> rho 0.5-0.75; 20 % of eyes brown lashes rho 0.15-0.4;
      clumping: none measured for dry lashes -> weak (c 0-0.3); 20 % 'wet' eyes (tears; elastocapillary coalescence L > 2 mm) c 0.5-0.9;
      lower N ~ 60 +- 15 (Kikuchi ~3/mm), central (Beta(2.5, 2.5)), length 5.3 +- 0.7 mm, turn 2 x upper (Kerbiriou)."""
    S = []; clumps = []; Rl = p["Rs"] + p["skin_t"]; mm2deg = 57.2958 / Rl
    brown = rng.random() < 0.2; wet = rng.random() < 0.2; q_straight = U(rng, 0.25, 0.6)
    for lid in (0, 1):
        n_l = int(np.clip(rng.normal(130, 25), 80, 180)) if lid == 0 else int(np.clip(rng.normal(60, 15), 25, 90))
        az0, az1 = -U(rng, 45, 65), U(rng, 50, 70)
        tp = 0.05 + 0.95 * (rng.beta(3.4, 2.6, n_l) if lid == 0 else rng.beta(2.5, 2.5, n_l)); tp.sort()
        i = 0
        while i < n_l:
            nch = 1 + int(rng.poisson(2.5 if wet else 0.4)); c = U(rng, 0.5, 0.9) if wet else U(rng, 0.0, 0.3); gam = U(rng, 0.7, 2.0)
            clumps.append(dict(lid=lid, n=nch, clumping=c, gamma=gam, prior="literature")); cid = len(clumps) - 1
            for j in range(i, min(n_l, i + nch)):
                t_ = float(tp[j]); az = az0 + t_ * (az1 - az0)
                el_u, el_l = margins(p, az, 0.6 * p["pitch"]); el_r = el_u + p["du"] * mm2deg if lid == 0 else el_l - p["dl"] * mm2deg
                if lid == 0:
                    L = float(np.clip(rng.normal(7.5, 1.0) + 1.2 * (t_ - 0.5), 4, 12)) if rng.random() > 0.1 else U(rng, 2, 4)
                    turn = abs(rng.normal(0.1, 0.05)) if rng.random() < q_straight else max(0.0, rng.normal(0.36, 0.1))
                    e_t = 90 - rng.normal(66.6, 14); phi0 = e_t - el_r; psi = math.degrees(0.2 * t_) + rng.normal(0, 5)
                else:
                    L = float(np.clip(rng.normal(5.3, 0.7), 2.5, 8)); turn = max(0.0, rng.normal(0.72, 0.2))
                    e_t = 90 - rng.normal(95, 10); phi0 = el_r - e_t; psi = rng.normal(0, 8)
                km = math.degrees(turn) / L
                S.append(dict(lid=lid, az=az, row=U(rng, 0, 0.12), phi0=phi0, k0=1.3 * km, k1=0.7 * km, psi=psi, L=L, w0=U(rng, 0.06, 0.085),
                              rho=(U(rng, 0.15, 0.4) if brown else U(rng, 0.5, 0.75)), fa=U(rng, 0, 0.04), ff=U(rng, 0.05, 0.3), fph=U(rng, 0, 6.28),
                              cid=cid, c=c, gam=gam, kind=3))
            i += nch
    strays = []
    if rng.random() < 0.05:
        strays.append(dict(seed=int(rng.integers(1 << 30)), L=U(rng, 8, 22), w0=U(rng, 0.05, 0.08), rho=U(rng, 0.3, 0.8)))
    return dict(strands=S, clumps=clumps, strays=strays)

def sample_lashes(rng, p):
    """CG-hair clumps -> strand parameter table. Per strand: lid (0 upper, 1 lower), root az (deg), root row offset (mm across the
    margin face), take-off phi0 (deg above the outward normal, toward 'away from the eye opening'), curl k0, k1 (deg/mm, base / tip),
    yaw psi (deg, + temporal), length L (mm), width w0 (mm), rho, frizz amp (mm), frizz freq (1/mm), clump id, clumping c, gamma.
    Children are blended toward their guide's curve (c f^gamma), so tips converge into clumps (CG hair 'clumping')."""
    S = []; clumps = []
    for lid in (0, 1):
        n_l = int(rng.integers(70, 181)) if lid == 0 else int(rng.integers(20, 81))
        az0, az1 = -U(rng, 45, 65), U(rng, 50, 70)                                          # nasal .. temporal end of the lash line
        wthird = rng.dirichlet([2.0, 2.0, 2.0]) if lid == 0 else rng.dirichlet([1.0, 3.0, 1.5])
        lam_c = U(rng, 0.3, 4.0); n_done = 0; cid0 = len(clumps)
        while n_done < n_l:
            th = rng.choice(3, p=wthird); a_lo = az0 + (az1 - az0) * th / 3; az = U(rng, a_lo, a_lo + (az1 - az0) / 3)
            tpos = (az - az0) / (az1 - az0)
            if lid == 0:
                g = dict(phi0=U(rng, -60, 25), k0=U(rng, 1, 14), L=U(rng, 6, 12) * (0.85 + 0.3 * tpos), psi=U(rng, 0, 25) * (tpos - 0.4) + rng.normal(0, 8))
            else:
                g = dict(phi0=U(rng, -25, 15), k0=U(rng, 2, 12), L=U(rng, 3, 8), psi=rng.normal(0, 10))
            g["k1"] = g["k0"] + rng.normal(0, 4); g["az"] = az
            nch = 1 + int(rng.poisson(lam_c)); spread = U(rng, 0.1, 0.6); c = U(rng, 0.0, 0.9); gam = U(rng, 0.7, 2.5)
            clumps.append(dict(lid=lid, guide=g, n=nch, spread=spread, clumping=c, gamma=gam))
            cid = len(clumps) - 1
            for _ in range(nch):
                st = dict(lid=lid, az=az + float(rng.normal(0, spread)) / 13.0 * 57.2958, row=U(rng, 0, 0.12), phi0=g["phi0"] + rng.normal(0, 6),
                          k0=max(0.5, g["k0"] + rng.normal(0, 2)), k1=max(0.0, g["k1"] + rng.normal(0, 2)), psi=g["psi"] + rng.normal(0, 5),
                          L=max(1.5, g["L"] * (1 + rng.normal(0, 0.12))), w0=U(rng, 0.06, 0.12), rho=U(rng, 0.3, 1.0),
                          fa=U(rng, 0, 0.08), ff=U(rng, 0.05, 0.35), fph=U(rng, 0, 6.28), cid=cid, c=c, gam=gam, kind=0)
                u = rng.random()
                if u < 0.04: st.update(phi0=U(rng, -70, 60), psi=U(rng, -60, 60), k0=U(rng, -5, 15), kind=1)          # misdirected
                S.append(st); n_done += 1
        # dense temporal tangle (upper lid, half the eyes): many crossing strands in the temporal third
        if lid == 0 and rng.random() < 0.5:
            for _ in range(int(rng.integers(10, 41))):
                S.append(dict(lid=0, az=U(rng, az1 - (az1 - az0) / 3, az1), row=U(rng, 0, 0.12), phi0=U(rng, -40, 30), k0=U(rng, 0, 16), k1=U(rng, 0, 16),
                              psi=rng.normal(15, 25), L=U(rng, 5, 12), w0=U(rng, 0.06, 0.12), rho=U(rng, 0.3, 1.0), fa=U(rng, 0, 0.12), ff=U(rng, 0.05, 0.4),
                              fph=U(rng, 0, 6.28), cid=-1, c=0.0, gam=1.0, kind=2))
    # long sagging stray hairs lying across the eye (a few percent of eyes)
    strays = []
    if rng.random() < 0.08:
        for _ in range(int(rng.integers(1, 3))):
            strays.append(dict(seed=int(rng.integers(1 << 30)), L=U(rng, 8, 22), w0=U(rng, 0.05, 0.1), rho=U(rng, 0.4, 1.0)))
    return dict(strands=S, clumps=clumps, strays=strays)

# =============================================================================================== geometry helpers
def rotm(yaw, pitch, dev):
    """eye rotation: local axes as columns (rig = R @ local); yaw about +y, pitch about +x (positive pitch = looking up)"""
    cy, sy, cp, sp = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); Rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
    return torch.tensor(Ry @ Rx, dtype=torch.float32, device=dev)

def sph_hit(o, d, c, r):
    oc = o - c; b = (oc * d).sum(-1); cc = (oc * oc).sum(-1) - r * r; disc = b * b - cc
    sq = torch.sqrt(disc.clamp(min=0)); t1, t2 = -b - sq, -b + sq; ok = disc > 0
    return torch.where(ok, t1, torch.full_like(t1, float("inf"))), torch.where(ok, t2, torch.full_like(t2, float("inf")))

def angcoords(Pr, G, R):
    """az (deg, + temporal = +x), el (deg, + up) of rig points about the lid-sphere centre"""
    q = (Pr - G) / R
    return torch.rad2deg(torch.atan2(q[..., 0], -q[..., 2])), torch.rad2deg(torch.asin(q[..., 1].clamp(-1, 1)))

def margins(p, az, dU=0.0):
    a = az - p["p_u"]; el_u = p["U0"] + dU - p["a_u"] * a * a + p["skew_u"] * a ** 3
    b = az - p["p_l"]; el_l = p["L0"] + p["a_l"] * b * b
    return el_u, el_l

def cornea_hit(ol, dl, p):
    """ray (eye-local) vs the corneal conicoid cap; returns t, point, outward normal, valid"""
    a1 = 1 + p["Q"]; A, Rc = p["A"], p["Rc"]
    s0 = ol[..., 2] + A
    qa = dl[..., 0] ** 2 + dl[..., 1] ** 2 + a1 * dl[..., 2] ** 2
    qb = 2 * (ol[..., 0] * dl[..., 0] + ol[..., 1] * dl[..., 1] + a1 * s0 * dl[..., 2] - Rc * dl[..., 2])
    qc = ol[..., 0] ** 2 + ol[..., 1] ** 2 + a1 * s0 ** 2 - 2 * Rc * s0
    disc = qb * qb - 4 * qa * qc; t = (-qb - torch.sqrt(disc.clamp(min=0))) / (2 * qa)
    P = ol + t[..., None] * dl; s = P[..., 2] + A
    ok = (disc > 0) & (t > 0) & (s >= 0) & (s <= p["sL"])
    n = torch.stack([P[..., 0], P[..., 1], a1 * s - Rc], -1); n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return torch.where(ok, t, torch.full_like(t, float("inf"))), P, n, ok

def refract(d, n, eta):
    ci = -(d * n).sum(-1, keepdim=True); k = 1 - eta * eta * (1 - ci * ci)
    return eta * d + (eta * ci - torch.sqrt(k.clamp(min=0))) * n

def pupil_radius(p, th, scale=1.0):
    r = p["rp"] * scale * torch.ones_like(th)
    for k, (amp, ph) in zip((2, 3, 4), p["harm"]): r = r * (1 + amp * torch.cos(k * (th - ph)))
    sa, sc, sw = p["sector"]
    if sa != 0:
        dth = torch.atan2(torch.sin(th - sc), torch.cos(th - sc)); r = r * (1 + sa * torch.exp(-0.5 * (dth / sw) ** 2))
    return r

# =============================================================================================== procedural textures
def _waves(seed, n, fmin, fmax, dev):
    g = np.random.default_rng(seed); f = np.exp(g.uniform(np.log(fmin), np.log(fmax), n)); th = g.uniform(0, np.pi, n); ph = g.uniform(0, 2 * np.pi, n)
    amp = g.normal(0, 1, n) / np.sqrt(n)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    return T(f * np.cos(th)), T(f * np.sin(th)), T(ph), T(amp)

def noise2(u, v, seed, n, fmin, fmax):
    kx, ky, ph, amp = _waves(seed, n, fmin, fmax, u.device)
    return (torch.cos(u[..., None] * kx + v[..., None] * ky + ph) * amp).sum(-1)

_TEX = {}
def iris_albedo(p, rho, th, rp):
    """iris_albedo_direct tabulated once per eye on a polar grid (rn 0..1.2 x theta 0..2pi, 160 x 2048) and sampled bilinearly"""
    key = (p["iris_seed"], round(p["rp"], 6), round(p["rL"], 6), str(rho.device))
    if key not in _TEX:
        if len(_TEX) > 8: _TEX.clear()
        rp_ = p["rp"]; rL = p["rL"]; span = max(rL - rp_, 0.5)
        rn = torch.linspace(0, 1.2, 160, device=rho.device); tt = torch.linspace(-math.pi, math.pi, 2049, device=rho.device)[:-1]
        R_, T_ = torch.meshgrid(rp_ + rn * span, tt, indexing="ij"); _TEX[key] = (iris_albedo_direct(p, R_, T_, rp_), span)
    tex, span = _TEX[key]; rn = ((rho - rp) / span).clamp(0, 1.2)
    gx = (torch.atan2(torch.sin(th), torch.cos(th)) / math.pi); gy = rn / 0.6 - 1
    g = torch.stack([gx, gy], -1).reshape(1, 1, -1, 2)
    return Fn.grid_sample(tex[None, None], g, mode="bilinear", padding_mode="border", align_corners=False).reshape(rho.shape)

def iris_albedo_direct(p, rho, th, rp):
    """radial fibres, crypts, collarette, ruff, dark outer ring; rho mm from the pupil centre"""
    g = np.random.default_rng(p["iris_seed"]); dev = rho.device
    rn = ((rho - rp) / (p["rL"] - rp).clamp(min=0.5) if torch.is_tensor(rp) else (rho - rp) / max(p["rL"] - rp, 0.5)).clamp(0, 1.2)
    f = torch.zeros_like(rho); fib = float(g.uniform(0.15, 0.45))
    for _ in range(48):                                                                    # fine, irregular radial fibres
        m = int(g.integers(40, 320)); f = f + fib * float(g.normal(0, 1)) / 7.0 * torch.cos(m * th + float(g.uniform(0, 6.28)) + float(g.normal(0, 6)) * rn)
    for _ in range(6):                                                                     # broad angular / radial variation
        f = f + float(g.normal(0, 0.06)) * torch.cos(int(g.integers(1, 9)) * th + float(g.uniform(0, 6.28))) * torch.cos(float(g.uniform(2, 12)) * rn + float(g.uniform(0, 6.28)))
    for _ in range(int(g.integers(5, 26))):
        c_r, c_t, s_r, s_t, dk = g.uniform(0.1, 0.9), g.uniform(-np.pi, np.pi), g.uniform(0.03, 0.12), g.uniform(0.05, 0.25), g.uniform(0.2, 0.7)
        dt = torch.atan2(torch.sin(th - c_t), torch.cos(th - c_t)); f = f - dk * torch.exp(-0.5 * (((rn - c_r) / s_r) ** 2 + (dt / s_t) ** 2))
    cr = g.uniform(0.22, 0.42); f = f + g.uniform(0.05, 0.3) * torch.exp(-0.5 * ((rn - cr) / 0.05) ** 2)
    f = f - g.uniform(0.1, 0.5) * torch.exp(-0.5 * (rn / 0.03) ** 2) - g.uniform(0.0, 0.4) * torch.sigmoid((rn - 0.9) / 0.03)
    return p["alb_iris"] * (1 + f).clamp(0.15, 2.5)

# =============================================================================================== the scene (per frame)
class Frame:
    """eye + lids + light for one frame state; everything is per pixel of a window (padded)"""
    def __init__(s, p, cam, x0, y0, w, h, dU=0.0, gj=(0.0, 0.0), dev="cpu", want_sdf=False):
        s.p, s.cam, s.dev = p, cam, dev; s.x0, s.y0, s.w, s.h = x0, y0, w, h
        G = torch.tensor(p["G"], dtype=torch.float32, device=dev); s.G = G
        Rm = rotm(p["yaw"] + gj[0], p["pitch"] + gj[1], dev); s.Rm = Rm
        d = cam.rays(x0, y0, w, h); o = cam.C.expand_as(d)
        # ---------------- eye (traced for every pixel: the true pupil exists under lids and lashes too)
        ol = (o - G) @ Rm; dl = d @ Rm
        tc, Pc_l, nc_l, okc = cornea_hit(ol, dl, p)
        Rs = p["Rs"]; t1, _ = sph_hit(ol, dl, torch.zeros(3, device=dev), Rs); Ps_l = ol + t1[..., None] * dl
        oks = torch.isfinite(t1) & (Ps_l[..., 2] > -p["A"] + p["sL"]) & ~okc
        dt = refract(dl, nc_l, 1.0 / N_CORNEA); zI = -p["A"] + p["sI"]; tI = (zI - Pc_l[..., 2]) / dt[..., 2].clamp(min=1e-6)
        Qi = Pc_l + tI[..., None] * dt; u, v = Qi[..., 0] - p["pc"][0], Qi[..., 1] - p["pc"][1]; rho = torch.hypot(u, v); th = torch.atan2(v, u)
        rq = torch.hypot(Qi[..., 0], Qi[..., 1])
        rp_th = pupil_radius(p, th); sdf = rp_th - rho                                       # > 0 inside the pupil (mm, iris plane)
        s.sdf = torch.where(okc, sdf, torch.full_like(sdf, -9.0)); s.iris_th = th
        # ---------------- lids: lid sphere about the globe centre (lids do not rotate with gaze; upper lid follows pitch 0.6)
        Rl = Rs + p["skin_t"]; tl1, tl2 = sph_hit(o, d, G, Rl)
        t_eye = torch.minimum(tc, torch.where(oks, t1, torch.full_like(t1, float("inf"))))
        t_cls = torch.where(torch.isfinite(t_eye) & (t_eye < tl1), t_eye, tl1)
        Pcls = o + t_cls[..., None] * d; az, el = angcoords(Pcls, G, Rl)
        s.dU = dU + 0.6 * (p["pitch"] + gj[1]); el_u, el_l = margins(p, az, s.dU)
        mm2deg = 57.2958 / Rl
        up_skin = el >= el_u + p["du"] * mm2deg; up_marg = (el >= el_u) & ~up_skin
        lo_skin = el <= el_l - p["dl"] * mm2deg; lo_marg = (el <= el_l) & ~lo_skin
        fiss = (el < el_u) & (el > el_l) & torch.isfinite(t_cls); nohit = ~torch.isfinite(tl1) & ~torch.isfinite(t_eye)
        lid = (up_skin | up_marg | lo_skin | lo_marg | nohit) & ~fiss
        eyepix = fiss & (okc | oks); s.okc_vis = okc & fiss
        lid = lid | ~eyepix          # inside the opening but missing the globe (far canthus): shade as skin (was NaN, 0.4 % of renders)
        # surface points / normals (rig)
        P_lid = o + tl1[..., None] * d; P_lid = torch.where(torch.isfinite(tl1)[..., None], P_lid, o + 75.0 * d)
        n_lid = (P_lid - G) / Rl
        Pc = Pc_l @ Rm.T + G; nc = nc_l @ Rm.T; Ps = Ps_l @ Rm.T + G; ns = Ps_l @ Rm.T / Rs; Pi = Qi @ Rm.T + G; n_iris = (Rm @ torch.tensor([0., 0., -1.], device=dev)).expand_as(Pc)
        # ---------------- albedo
        sk_n = noise2(az, el, p["skin_seed"], 24, 0.05, 0.6) * 0.25 + noise2(az, el, p["skin_seed"] + 1, 32, 3.0, 12.0) * 0.08
        alb = p["alb_skin"] * (1 + sk_n).clamp(0.4, 1.6)
        if p["crease"] is not None:
            cel, cdk, cw = p["crease"]; alb = alb * (1 - cdk * torch.exp(-0.5 * ((el - el_u - cel * mm2deg) / (cw * mm2deg)) ** 2))
        fr_m = torch.where(up_marg, (el - el_u) / (p["du"] * mm2deg), (el_l - el) / (p["dl"] * mm2deg)).clamp(0, 1)   # 0 posterior .. 1 anterior
        alb = torch.where(up_marg | lo_marg, p["alb_skin"] * p["alb_margin"] * (0.55 + 0.9 * fr_m) * (1 + 0.5 * sk_n), alb)
        a_iris = iris_albedo(p, rho, th, p["rp"])
        lw = p["limb_w"]; dlimb_c = rq - p["rL"]                                          # <0 inside the limbus (iris plane), mm
        band_c = torch.exp(-0.5 * (dlimb_c / (0.5 * lw)) ** 2)
        a_c = torch.where(sdf > 0, torch.zeros_like(rho), a_iris) * (1 - p["limb_dark"] * band_c) + torch.where(dlimb_c > 0, p["alb_scl"] * 0.6 * torch.ones_like(rho), torch.zeros_like(rho)) * (1 - band_c)
        rs_ = torch.hypot(Ps_l[..., 0], Ps_l[..., 1]); dls = (p["A"] - p["sL"]) - (-Ps_l[..., 2])     # depth behind the limbus plane, mm
        band_s = torch.exp(-0.5 * (dls.clamp(min=0) / (0.5 * lw)) ** 2)
        a_s = p["alb_scl"] * (1 + 0.15 * noise2(Ps_l[..., 0], Ps_l[..., 1], p["iris_seed"] + 7, 16, 0.3, 4.0)) * (1 - 0.7 * p["limb_dark"] * band_s)
        # ---------------- irradiance (lambert, per LED) at the visible surface
        Ls = [torch.tensor(p["LT"], dtype=torch.float32, device=dev), torch.tensor(p["LN"], dtype=torch.float32, device=dev)]; Is = [1.0, p["IN"]]
        def irr(P, n, k):
            v = Ls[k] - P; r = v.norm(dim=-1).clamp(min=1.0); return Is[k] * (n * v).sum(-1).div(r).clamp(min=0.0) / (r.clamp(min=22.0) / 50.0) ** 2   # LED beam: no 1/r^2 blow-up near the LED
        P_vis = torch.where(lid[..., None], P_lid, torch.where(okc[..., None], Pi, Ps))
        n_vis = torch.where(lid[..., None], n_lid, torch.where(okc[..., None], n_iris, ns))
        alb_vis = torch.where(lid, alb, torch.where(okc, a_c, a_s))
        E = torch.stack([irr(P_vis, n_vis, k) for k in range(2)]) * 1.0                    # (2, h, w)
        # lid band shadow on the globe + menisci (fissure only)
        gap_u = (el_u - el).clamp(min=0) / mm2deg; gap_l = (el - el_l).clamp(min=0) / mm2deg
        f_ls = 1 - p["lsh_D"] * torch.exp(-gap_u / p["lsh_lam"]) - 0.5 * p["lsh_D"] * torch.exp(-gap_l / p["lsh_lam"])
        f_ls = torch.where(fiss, f_ls.clamp(min=0.05), torch.ones_like(f_ls))
        ref_P = G + Rl * torch.tensor([0.0, math.sin(math.radians(p["U0"] + 3 * mm2deg)), -math.cos(math.radians(p["U0"] + 3 * mm2deg))], device=dev)
        Eref = sum(float(irr(ref_P, (ref_P - G) / Rl, k)) for k in range(2)) + p["amb"]
        s.expo = dec(p["skin_grey"]) / max(p["alb_skin"] * Eref, 1e-6)
        men = (p["men_u"] * torch.exp(-0.5 * ((gap_u - 0.5 * p["men_w"]) / (0.3 * p["men_w"])) ** 2) + p["men_l"] * torch.exp(-0.5 * ((gap_l - 0.5 * p["men_w"]) / (0.3 * p["men_w"])) ** 2))
        men = torch.where(fiss, men, torch.zeros_like(men)) * p["alb_skin"] * Eref
        pupil_L = p["L_pupil"] * Eref * torch.ones_like(rho)
        alb_eff = alb_vis * torch.where(lid, torch.ones_like(f_ls), f_ls)
        inpupil = okc & (sdf > 0) & fiss
        s.Ek = E * alb_eff * s.expo                                                         # per-LED diffuse radiance (shadowable)
        # skin specular sheen (oily lid skin glare): Blinn-Phong from each LED, patchy; part of the shadowable LED term
        ks, msh = p.get("skin_spec", (0.0, 40.0))
        if ks > 0:
            vdir = -d; patch = torch.sigmoid(4 * noise2(az, el, p["skin_seed"] + 3, 12, 0.1, 1.5))
            for k in range(2):
                ldir = Ls[k] - P_vis; ldir = ldir / ldir.norm(dim=-1, keepdim=True); hh = ldir + vdir; hh = hh / hh.norm(dim=-1, keepdim=True)
                sp = ks * patch * (n_vis * hh).sum(-1).clamp(min=0) ** msh * Is[k] * torch.where(lid, torch.ones_like(patch), torch.zeros_like(patch))
                s.Ek[k] = s.Ek[k] + sp * Eref * s.expo
        s.Lamb = (p["amb"] * alb_eff + men + torch.where(inpupil, pupil_L, torch.zeros_like(pupil_L))) * s.expo
        # ---------------- glints (corneal mirror of the LED discs) and the corneal reflection of the lid skin
        r_l = dl - 2 * (dl * nc_l).sum(-1, keepdim=True) * nc_l; r_rig = r_l @ Rm.T
        zc = ((Pc - cam.C) * cam.fw).sum(-1); pixang = 2 * zc / (cam.F * p["Rc"])
        Gk = []
        for k in range(2):
            v = Ls[k] - Pc; dist = v.norm(dim=-1); cosa = (r_rig * v).sum(-1) / dist; ang = torch.acos(cosa.clamp(-1, 1)); beta = torch.asin((p["rl"][k] / dist).clamp(max=1))
            g = ((beta - ang) / pixang.clamp(min=1e-6) + 0.5).clamp(0, 1)
            Gk.append(torch.where(s.okc_vis, g * Is[k] * p["Kg"] * dec(p["skin_grey"]) / max(Is[0], 1e-6), torch.zeros_like(g)))
        s.Gk = torch.stack(Gk)
        # what the cornea mirrors: the upper lid / brow skin above, the lower lid / cheek below, the dark goggle + camera in between
        # (the lid sphere cannot represent the lid bulging in front of the cornea, so classify by the reflected elevation)
        rel = torch.rad2deg(torch.asin(r_rig[..., 1].clamp(-1, 1)))
        env_skin = (rel > p["env_th"][0]) | (rel < -p["env_th"][1])
        s.Renv = torch.where(s.okc_vis & env_skin, p["fresnel"] * p["alb_skin"] * Eref * s.expo * torch.ones_like(rel), torch.zeros_like(rel))
        # ---------------- shadow-path origins: skin / sclera = the surface point; iris = corneal ENTRY point (fixed point)
        s.orig_d = []
        for k in range(2):
            Oe = s._entry_point(Pi, Ls[k], p) if okc.any() else Pi
            O = torch.where(okc[..., None], Oe, P_vis); valid = (lid | eyepix).float()
            s.orig_d.append(torch.cat([O, valid[..., None]], -1))
        s.orig_g = [torch.cat([Pc, (s.Gk[k] > 0).float()[..., None]], -1) for k in range(2)]
        s.lite = torch.tensor([list(p["LT"]) + [p["rl"][0]], list(p["LN"]) + [p["rl"][1]]], dtype=torch.float32, device=dev)
        # ---------------- depth (occlusion and background defocus), receiver blur class
        Pfirst = torch.where(lid[..., None], P_lid, torch.where(okc[..., None], Pc, Ps))
        s.zsurf = ((Pfirst - cam.C) * cam.fw).sum(-1); s.zsurf = torch.where(lid | eyepix, s.zsurf, torch.full_like(s.zsurf, 1e9))
        s.zdef = torch.where(okc & ~lid, ((Pi - cam.C) * cam.fw).sum(-1) - 0.0, s.zsurf.clamp(max=200))   # the iris is seen through the cornea
        s.is_skin = lid; s.fiss = fiss; s.Rl = Rl; s.el_u, s.el_l, s.az, s.el = el_u, el_l, az, el
        s.Cc = G + Rm @ torch.tensor([0.0, 0.0, -p["A"] + p["Rc"]], device=dev)
    def _entry_point(s, Pi, L, p):
        """corneal entry point E of the light path LED -> E -> (refraction) -> iris point Pi (3 fixed-point steps)"""
        Rm, G = s.Rm, s.G; Ll = (L - G) @ Rm; Pil = (Pi - G) @ Rm; T = Pil.clone(); zI = -p["A"] + p["sI"]
        E = Pil
        for _ in range(3):
            d = T - Ll; d = d / d.norm(dim=-1, keepdim=True); tc, E, n, ok = cornea_hit(Ll.expand_as(d), d, p)
            dt = refract(d, n, 1.0 / N_CORNEA); tI = (zI - E[..., 2]) / dt[..., 2].clamp(min=1e-6); Pp = E + tI[..., None] * dt
            T = torch.where(ok[..., None], T + (Pil - Pp), T)
        return torch.where(ok[..., None], E @ Rm.T + G, Pi)

# =============================================================================================== lashes -> 3D polylines
_LT = {}
def strand_curves(p, dev, dU=0.0):
    """(N, K, 3) rig mm centre lines (root -> tip), widths (N, K), rho (N), lid (N) for the frame with upper-lid offset dU (deg)"""
    S = p["lash"]["strands"]; G = torch.tensor(p["G"], dtype=torch.float32, device=dev); Rl = p["Rs"] + p["skin_t"]
    if len(S) == 0: return torch.zeros(0, K_LASH, 3, device=dev), torch.zeros(0, K_LASH, device=dev), torch.zeros(0, device=dev), torch.zeros(0, device=dev)
    ck = (id(p["lash"]), len(S), round(sum(st["az"] * 1.3 + st["L"] + st["phi0"] * 0.7 for st in S), 6), str(dev))   # id + content fingerprint
    if ck not in _LT:
        if len(_LT) > 16: _LT.clear()
        keys = ("lid", "az", "row", "phi0", "k0", "k1", "psi", "L", "w0", "rho", "fa", "ff", "fph", "c", "gam", "cid")
        arr = torch.tensor([[st[k] for k in keys] for st in S], dtype=torch.float32, device=dev); _LT[ck] = {k: arr[:, i].contiguous() for i, k in enumerate(keys)}
    T = lambda key: _LT[ck][key]
    lidv, az, row, phi0, k0, k1, psi, L, w0, rho = (T(k) for k in ("lid", "az", "row", "phi0", "k0", "k1", "psi", "L", "w0", "rho"))
    fa, ff, fph, c, gam = T("fa"), T("ff"), T("fph"), T("c"), T("gam")
    el_u, el_l = margins(p, az, 0.6 * p["pitch"])            # roots at the resting margin; the frame's dU is a rotation below
    upper = lidv < 0.5; mm2deg = 57.2958 / Rl
    el_r = torch.where(upper, el_u + (p["du"] - row) * mm2deg, el_l - (p["dl"] - row) * mm2deg)
    a, e = torch.deg2rad(az), torch.deg2rad(el_r)
    q = torch.stack([torch.sin(a) * torch.cos(e), torch.sin(e), -torch.cos(a) * torch.cos(e)], -1)
    P0 = G + (Rl + 0.08) * q; n = q
    t = torch.stack([torch.cos(a), torch.zeros_like(a), torch.sin(a)], -1)                    # d/d az (toward temporal)
    upv = torch.cross(n, t, dim=-1); upv = torch.where((upv[..., 1:2] < 0), -upv, upv)      # 'up' along the lid surface
    away = torch.where(upper[:, None], upv, -upv)                                             # away from the eye opening
    ps = torch.deg2rad(psi)[:, None]; n2 = torch.cos(ps) * n + torch.sin(ps) * t; n2 = n2 / n2.norm(dim=-1, keepdim=True)
    u2 = away - (away * n2).sum(-1, keepdim=True) * n2; u2 = u2 / u2.norm(dim=-1, keepdim=True)
    f = torch.linspace(0, 1, K_LASH, device=dev)[None]; fm = (f[:, 1:] + f[:, :-1]) / 2; lm = fm * L[:, None]
    phi = torch.deg2rad(phi0[:, None] + k0[:, None] * lm + (k1 - k0)[:, None] * lm * fm / 2)
    v = torch.cos(phi)[..., None] * n2[:, None] + torch.sin(phi)[..., None] * u2[:, None]; ds = (L / (K_LASH - 1))[:, None, None]
    P = torch.cat([P0[:, None], P0[:, None] + torch.cumsum(v * ds, 1)], 1)
    side = torch.cross(n2, u2, dim=-1)
    P = P + (fa[:, None] * torch.sin(ff[:, None] * f * L[:, None] * 6.28 + fph[:, None]) * f)[..., None] * side[:, None]       # frizz
    # clumping: children blend toward their clump's guide curve (the guide = the clump's mean child curve), tips converge
    cid = T("cid").long()
    if (cid >= 0).any():
        nC = int(cid.max()) + 1; idx = cid.clamp(min=0)
        sumP = torch.zeros(nC, K_LASH, 3, device=dev).index_add_(0, idx[cid >= 0], P[cid >= 0]); cnt = torch.zeros(nC, device=dev).index_add_(0, idx[cid >= 0], torch.ones(int((cid >= 0).sum()), device=dev))
        Gd = sumP / cnt.clamp(min=1)[:, None, None]; Gd = Gd[idx]
        Gd = Gd - Gd[:, :1] + P[:, :1]                                                        # keep each child's own root
        wb = (c[:, None] * f ** gam[:, None]) * (cid >= 0).float()[:, None]
        P = (1 - wb[..., None]) * P + wb[..., None] * Gd
    wv = w0[:, None] * (1 - 0.65 * f)
    # upper-lid motion: rotate the upper lashes about the lid axis (x through G) by dU (the margins moved by the same angle)
    if dU != 0:
        ang = math.radians(dU); ca, sa = math.cos(ang), math.sin(ang); Q_ = P - G; y, z = Q_[..., 1], Q_[..., 2]
        # el increases with y and with -z: rotation in the (y, -z) plane
        y2, z2 = y * ca - z * sa, y * sa + z * ca; Pr = torch.stack([Q_[..., 0], y2, z2], -1) + G
        P = torch.where(upper[:, None, None], Pr, P)
    # strays: long smooth random curves lying in front of the eye
    extra = []
    for sy in p["lash"]["strays"]:
        g = np.random.default_rng(sy["seed"]); c0 = np.array([g.uniform(-6, 6), g.uniform(-4, 6), -(p["Rs"] + p["skin_t"] + g.uniform(0.3, 3.0))]) + np.asarray(p["G"])
        ang0 = g.uniform(0, np.pi); k = g.uniform(-0.25, 0.25); s_ = np.linspace(-0.5, 0.5, K_LASH) * sy["L"]
        th_ = ang0 + k * s_; pts = c0 + np.stack([np.cumsum(np.cos(th_)) * sy["L"] / K_LASH, np.cumsum(np.sin(th_)) * sy["L"] / K_LASH, g.uniform(-0.1, 0.1) * s_], -1)
        pts -= pts.mean(0) - c0; extra.append((pts, sy["w0"], sy["rho"]))
    if extra:
        P = torch.cat([P, torch.tensor(np.stack([e[0] for e in extra]), dtype=torch.float32, device=dev)], 0)
        wv = torch.cat([wv, torch.tensor([[e[1]] * K_LASH for e in extra], dtype=torch.float32, device=dev)], 0)
        rho = torch.cat([rho, torch.tensor([e[2] for e in extra], dtype=torch.float32, device=dev)]); lidv = torch.cat([lidv, torch.full((len(extra),), 2.0, device=dev)])
    return P, wv, rho, lidv

def virtual_images(P, wv, Cc, Rc):
    """convex corneal mirror (sphere Cc, Rc): virtual image of each vertex on the line through the centre (paraxial mirror law)"""
    v = P - Cc; D = v.norm(dim=-1).clamp(min=Rc + 1e-3); do = D - Rc; f = Rc / 2.0
    di = do * f / (do + f)                                                                    # |image distance| behind the surface
    Pv = Cc + v / D[..., None] * (Rc - di)[..., None]; m = di / do
    return Pv, wv * m

# =============================================================================================== segment arrays and maps
def segments(cam, P, wv, focus, aper, sig0, Psub=None, sw=None):
    """sr_lash.LashRenderer.segments, with the optics as arguments"""
    N, K, _ = P.shape; q, z = cam.proj(P); F = cam.F
    wpx = wv * F / z; sd = aper * F * (z - focus).abs() / (z * focus) / 4.0; sig2 = sd ** 2 + sig0 ** 2
    a, b = q[:, :-1], q[:, 1:]; e = b - a; nrm = torch.stack([-e[..., 1], e[..., 0]], -1); nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    if Psub is not None:
        qs, _ = cam.proj(Psub); swt = torch.as_tensor(sw, dtype=torch.float32, device=P.device).view(-1, 1, 1, 1); swt = swt / swt.sum()
        mu = (qs * swt).sum(0); dq = qs - mu; Sig = (swt[..., None] * dq[..., :, None] * dq[..., None, :]).sum(0)
        q = mu; a, b = q[:, :-1], q[:, 1:]
        nSn = lambda S_, n_: (n_[..., :, None] * S_ * n_[..., None, :]).sum((-1, -2))
        sa2 = sig2[:, :-1] + nSn(Sig[:, :-1], nrm); sb2 = sig2[:, 1:] + nSn(Sig[:, 1:], nrm)
    else: sa2, sb2 = sig2[:, :-1], sig2[:, 1:]
    seg2 = torch.cat([a, b, wpx[:, :-1, None], wpx[:, 1:, None], sa2.sqrt()[..., None], sb2.sqrt()[..., None], z[:, :-1, None], z[:, 1:, None]], -1).reshape(-1, 10).contiguous()
    seg3 = torch.cat([P[:, :-1], P[:, 1:], 0.5 * wv[:, :-1, None], 0.5 * wv[:, 1:, None]], -1).reshape(-1, 8).contiguous()
    return seg2, seg3

# ------------------------------------------------- pure-torch equivalents of the kernels (CPU tests / cross-checks)
def _cov2d_t(seg, px, py, zo):
    ax, ay, bx, by, wa, wb, sa, sb, za, zb = (seg[:, i][:, None, None] for i in range(10))
    ex, ey = bx - ax, by - ay; L2 = (ex * ex + ey * ey).clamp(min=1e-12)
    h = (((px - ax) * ex + (py - ay) * ey) / L2).clamp(0, 1); dx = px - ax - h * ex; dy = py - ay - h * ey; d = torch.sqrt(dx * dx + dy * dy)
    w = 0.5 * (wa + h * (wb - wa)); sg = torch.sqrt((sa + h * (sb - sa)) ** 2 + 1 / 12) * 1.41421356
    c = 0.5 * (torch.erf((w - d) / sg) + torch.erf((w + d) / sg)); c = torch.where(d - w > 3.5 * sg, torch.zeros_like(c), c)
    return torch.where(za + h * (zb - za) > zo, torch.zeros_like(c), c)

def raster2d_torch(seg2, segl, rho, x0, y0, w, h, zocc, chunk=48):
    """per-lash max of the segment coverages (index_reduce amax), then the log-transmission sum; segments in chunks"""
    py, px = torch.meshgrid(torch.arange(y0, y0 + h, device=seg2.device, dtype=torch.float32), torch.arange(x0, x0 + w, device=seg2.device, dtype=torch.float32), indexing="ij")
    L = int(segl.max()) + 1 if segl.numel() else 0; m = torch.zeros(L, h, w, device=seg2.device); sl = segl.long()
    # cull segments whose padded box misses the window
    r = 0.5 * seg2[:, 4:6].amax(1) + 3.5 * 1.42 * torch.sqrt(seg2[:, 6:8].amax(1) ** 2 + 1 / 12) + 1
    keep = ((torch.maximum(seg2[:, 0], seg2[:, 2]) + r >= x0) & (torch.minimum(seg2[:, 0], seg2[:, 2]) - r <= x0 + w) &
            (torch.maximum(seg2[:, 1], seg2[:, 3]) + r >= y0) & (torch.minimum(seg2[:, 1], seg2[:, 3]) - r <= y0 + h))
    idx = torch.nonzero(keep)[:, 0]
    for i in range(0, idx.numel(), chunk):
        j = idx[i:i + chunk]; m.index_reduce_(0, sl[j], _cov2d_t(seg2[j], px, py, zocc), "amax")
    return torch.log1p(-(rho[:, None, None] * m).clamp(max=0.999)).sum(0)

def _discF(u):
    u = u.clamp(-1, 1); return 0.5 + (u * torch.sqrt((1 - u * u).clamp(min=0)) + torch.asin(u)) / math.pi

def raster3d_torch(seg3, segl, rho, orig, lite, chunk=24):
    """the k_raster3d maths (clamped segment-segment closest points, Ericson 5.1.9; exact LED-disc band coverage), vectorised over
    segment chunks; per-lash max by index_reduce amax"""
    Ch, h, w, _ = orig.shape; out = torch.zeros(Ch, h, w, device=seg3.device); sl = segl.long(); L_ = int(segl.max()) + 1
    for c in range(Ch):
        O = orig[c, ..., :3].reshape(-1, 3); val = orig[c, ..., 3].reshape(-1) > 0.5; L = lite[c, :3]; rl = float(lite[c, 3])
        if not val.any(): continue
        O = O[val]; D = (L - O).norm(dim=-1); aL = (rl / D).clamp(min=1e-3); m = torch.zeros(L_, O.shape[0], device=seg3.device)
        d2 = (L - O)[None]; e = (d2 * d2).sum(-1)
        for i in range(0, seg3.shape[0], chunk):
            s_ = seg3[i:i + chunk]; P0, P1, ra, rb = s_[:, None, :3], s_[:, None, 3:6], s_[:, 6:7], s_[:, 7:8]
            d1 = P1 - P0; r = P0 - O[None]
            a = (d1 * d1).sum(-1); f = (d2 * r).sum(-1); cc = (d1 * r).sum(-1); b = (d2 * d1).sum(-1); den = a * e - b * b
            ss = torch.where(den > 1e-12, ((b * f - cc * e) / den.clamp(min=1e-12)).clamp(0, 1), torch.zeros_like(den))
            tt = (b * ss + f) / e.clamp(min=1e-12)
            ss = torch.where(tt < 0, (-cc / a.clamp(min=1e-12)).clamp(0, 1), torch.where(tt > 1, ((b - cc) / a.clamp(min=1e-12)).clamp(0, 1), ss)); tt = tt.clamp(0, 1)
            dv = P0 + ss[..., None] * d1 - O[None] - tt[..., None] * d2; d2_ = (dv * dv).sum(-1)
            dist = tt * D[None]; rr = ra + ss * (rb - ra); aw = rr / dist.clamp(min=1e-6); dl = torch.sqrt(d2_) / dist.clamp(min=1e-6)
            cv = _discF((dl + aw) / aL[None]) - _discF((dl - aw) / aL[None]); cv = torch.where((dist < 1e-3) | (tt >= 1), torch.zeros_like(cv), cv)
            m.index_reduce_(0, sl[i:i + chunk], cv, "amax")
        S = torch.log1p(-(rho[:, None] * m).clamp(max=0.999)).sum(0)
        tmp = torch.zeros(h * w, device=seg3.device); tmp[val] = S; out[c] = tmp.reshape(h, w)
    return out

def tile_spheres(orig, w, h):
    """sr_lash.StaticView._tile_spheres for an (Ch, h, w, 4) origin array"""
    Ch = orig.shape[0]; ntx, nty = (w + 15) // 16, (h + 15) // 16; ph, pw = nty * 16 - h, ntx * 16 - w
    O = Fn.pad(orig.permute(0, 3, 1, 2), (0, pw, 0, ph)).permute(0, 2, 3, 1)
    O = O.reshape(Ch, nty, 16, ntx, 16, 4).permute(0, 1, 3, 2, 4, 5).reshape(Ch, nty * ntx, 256, 4)
    v = O[..., 3] > 0.5; n = v.sum(-1).clamp(min=1); C = (O[..., :3] * v[..., None]).sum(2) / n[..., None]
    R = torch.where(v, (O[..., :3] - C[:, :, None]).norm(dim=-1), torch.zeros_like(v, dtype=torch.float32)).amax(-1)
    return torch.cat([C, torch.where(v.any(-1), R, torch.full_like(R, -1.0))[..., None]], -1).contiguous()

def map2d(seg2, segl, rho, x0, y0, w, h, zocc):
    E = kernels()
    if E is None: return raster2d_torch(seg2, segl, rho, x0, y0, w, h, zocc)
    cnt, lst = E.bin2d(seg2, x0, y0, w, h, 768)
    return E.raster2d(seg2, segl, rho, cnt, lst, 768, x0, y0, w, h, zocc.contiguous(), 0, 0)

def map3d(seg3, segl, rho, orig, lite):
    E = kernels()
    if E is None: return raster3d_torch(seg3, segl, rho, orig, lite)
    tsph = tile_spheres(orig, orig.shape[2], orig.shape[1]); c3, l3 = E.bin3d(seg3, tsph, lite, 768)
    return E.raster3d(seg3, segl, rho, orig.contiguous(), lite, c3, l3, 768)

def lash_maps(seg2, seg3, rho, K, x0, y0, w, h, zocc, orig=None, lite=None, orient=False):
    """log transmission of the camera rays (and of the shadow / glint channels), summed over lash chunks; orientation sums"""
    N = rho.shape[0]; dev = rho.device; S = torch.zeros(h, w, device=dev); Sch = None if orig is None else torch.zeros(orig.shape[0], h, w, device=dev)
    nseg = K - 1
    for i in range(0, N, CHUNK_L):
        j = min(N, i + CHUNK_L); s2 = seg2[i * nseg:j * nseg].contiguous(); s3 = seg3[i * nseg:j * nseg].contiguous()
        sl = torch.arange(j - i, device=dev, dtype=torch.int32)[:, None].expand(j - i, nseg).reshape(-1).contiguous(); r = rho[i:j].contiguous()
        S = S + map2d(s2, sl, r, x0, y0, w, h, zocc)
        if orig is not None: Sch = Sch + map3d(s3, sl, r, orig, lite)
    out = dict(S=S, Sch=Sch)
    if orient:                                                                               # coverage-weighted doubled angle (rho = eps * c)
        ang = torch.atan2(seg2[:, 3] - seg2[:, 1], seg2[:, 2] - seg2[:, 0]); eps = 1e-3; acc = []
        for cw in (torch.ones_like(ang), 1 + torch.cos(2 * ang), 1 + torch.sin(2 * ang)):
            T = torch.zeros(h, w, device=dev)
            for i in range(0, seg2.shape[0], 600):
                s2 = seg2[i:i + 600].contiguous(); n_ = s2.shape[0]
                T = T + map2d(s2, torch.arange(n_, device=dev, dtype=torch.int32), (eps * cw[i:i + 600]).contiguous(), x0, y0, w, h, zocc)
            acc.append(-T / eps)
        Wt = acc[0]; out["ocos"], out["osin"], out["owt"] = acc[1] - Wt, acc[2] - Wt, Wt
    return out

# =============================================================================================== blur helpers
def gblur(img, sig):
    """separable Gaussian, replicate padding; img (..., h, w)"""
    if sig <= 0.05: return img
    r = max(1, int(math.ceil(3 * sig))); x = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype); k = torch.exp(-0.5 * (x / sig) ** 2); k = k / k.sum()
    sh = img.shape; im = img.reshape(-1, 1, sh[-2], sh[-1])
    im = Fn.conv2d(Fn.pad(im, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1)); im = Fn.conv2d(Fn.pad(im, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return im.reshape(sh)

LEVELS = (0.8, 1.5, 3.0, 6.0, 12.0)
def var_blur(img, sig):
    """depth-varying blur: interpolate between Gaussian levels; sig (h, w) px"""
    sig = sig.clamp(LEVELS[0], LEVELS[-1]); stack = torch.stack([gblur(img, s) for s in LEVELS]); out = torch.zeros_like(img)
    for i in range(len(LEVELS) - 1):
        a, b = LEVELS[i], LEVELS[i + 1]; m = (sig >= a) & (sig <= b); t = ((sig - a) / (b - a)).clamp(0, 1)
        out = torch.where(m, stack[i] * (1 - t) + stack[i + 1] * t, out)
    return out

def dct4_quant(g, q, rng_t):
    """H.264-like: 4x4 DCT-II block quantisation with step q (grey units, flat matrix, mild weighting of high frequencies)"""
    if q <= 0: return g
    h, w = g.shape[-2:]; ph, pw = (-h) % 4, (-w) % 4; x = Fn.pad(g[None, None], (0, pw, 0, ph), mode="replicate")[0, 0]
    n = torch.arange(4, device=g.device, dtype=g.dtype); k = n[:, None]
    D = torch.cos(math.pi * (2 * n[None] + 1) * k / 8) * math.sqrt(0.5); D[0] = 0.5                   # orthonormal 4-point DCT-II
    B = x.reshape(x.shape[0] // 4, 4, x.shape[1] // 4, 4).permute(0, 2, 1, 3); C = D @ B @ D.T
    wq = q * (1 + 0.35 * (k + n[None]).float())
    C = torch.round(C / wq) * wq; B2 = D.T @ C @ D
    y = B2.permute(0, 2, 1, 3).reshape(x.shape)[:h, :w]
    return y

# =============================================================================================== lit lashes (v3)
def lash_radiance(p, P, cam):
    """per-vertex lash radiance (N, K), linear, exposure-normalised like the background: a dark diffuse base (lash grey) + the LED-lit
    hair lobes (EYELASH_BIOLOGY: NIR lashes are semi-translucent fibres, eta 1.55):
      R  : Kajiya-Kay specular streak, (sqrt(1 - (t.h)^2))^n, h = half vector of LED and camera directions, t = lash tangent;
      TT : forward scatter through the fibre when the LED is behind it, (-(l_perp . v_perp))^m (perp = across the fibre).
    Strengths are relative to the lid-skin radiance, so a lit lash can be brighter than the iris or even the skin (WT's 295 deg lash)."""
    LL = p.get("lash_light", None); base = dec(p["lash_grey"])
    rad = torch.full(P.shape[:2], base, device=P.device)
    if LL is None or P.shape[0] == 0: return rad
    t = torch.zeros_like(P); t[:, 1:-1] = P[:, 2:] - P[:, :-2]; t[:, 0] = P[:, 1] - P[:, 0]; t[:, -1] = P[:, -1] - P[:, -2]
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-9); v = cam.C - P; v = v / v.norm(dim=-1, keepdim=True)
    skin = dec(p["skin_grey"])
    for Lp, I in ((p["LT"], 1.0), (p["LN"], p["IN"])):
        l = torch.tensor(Lp, dtype=torch.float32, device=P.device) - P; r = l.norm(dim=-1); l = l / r[..., None]; E = I * (30.0 / r.clamp(min=22.0)) ** 2
        h = l + v; h = h / h.norm(dim=-1, keepdim=True); th = (t * h).sum(-1)
        spec = (1 - th * th).clamp(min=0).sqrt() ** LL["n"]
        tl, tv = (t * l).sum(-1), (t * v).sum(-1); lp = l - tl[..., None] * t; vp = v - tv[..., None] * t
        lp = lp / lp.norm(dim=-1, keepdim=True).clamp(min=1e-9); vp = vp / vp.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        tt = (-(lp * vp).sum(-1)).clamp(min=0) ** LL["m"]
        lob = skin * E * (LL["ks"] * spec + LL["kt"] * tt)
        rad = rad + lob
    # per-lash melanin / translucency spread (fixed per eye): highlight strength x 0.3-1.7
    g = torch.Generator(device="cpu").manual_seed(p["iris_seed"] % (2 ** 31)); f = (0.3 + 1.4 * torch.rand(P.shape[0], 1, generator=g)).to(P.device)
    return base + (rad - base) * f

def mean_lash_radiance(seg2, radseg, x0, y0, w, h, zocc, base):
    """coverage-weighted mean lash radiance per pixel: sum_s cov_s l_s / sum_s cov_s (segments as their own 'lashes', rho = eps * weight)"""
    dev = seg2.device; eps = 1e-3; M = seg2.shape[0]
    if M == 0: return torch.full((h, w), base, device=dev)
    rmax = float(radseg.max().clamp(min=1e-6)); Wt = torch.zeros(h, w, device=dev); Rt = torch.zeros(h, w, device=dev)
    for i in range(0, M, 600):
        s2 = seg2[i:i + 600].contiguous(); n_ = s2.shape[0]; sl = torch.arange(n_, device=dev, dtype=torch.int32)
        Wt = Wt - map2d(s2, sl, torch.full((n_,), eps, device=dev), x0, y0, w, h, zocc) / eps
        Rt = Rt - map2d(s2, sl, (eps * radseg[i:i + 600] / rmax).contiguous(), x0, y0, w, h, zocc) / eps * rmax
    return torch.where(Wt > 1e-4, Rt / Wt.clamp(min=1e-6), torch.full_like(Wt, base))

FLOOR_TEX = None              # optional bank (N, S, S) of real NIR dark-floor textures (zero mean, grey units): ls_popeye.py

# =============================================================================================== a whole sequence
def render_seq(p, x0, y0, w, h, dev="cpu", nfr=3, pad=40, want=("all",), noise_seed=0, overlay=None):
    """overlay (optional, v3): a REAL 2D lash-fringe alpha matte (EyelashNet captured masks) composited in linear light before the
    sensor: dict(a=(Hp, Wp) alpha on the padded window, l=linear radiance, oc/os=(Hp, Wp) its orientation, shift=[(dy, dx)] per
    frame); it is part of the alpha / orientation ground truth and absent from lashfree."""
    """3-frame sequence (t = -1, 0, +1) of the window (x0, y0, w, h) picture px. Returns a dict of float tensors:
         obs (nfr, h, w) grey after optics / noise / codec;   lashfree (h, w) grey of the centre frame without lashes, lash shadows,
         lash reflections and glint bites (same optics, no noise / codec);   alpha (h, w) camera lash matte 1 - T_cam;
         shadow (h, w) grey darkening by lash LED shadows;   refl (h, w) grey darkening of the corneal skin reflection by the lashes'
         virtual images;  ocos, osin (h, w) lash orientation (doubled angle, image x right / y down) and owt (coverage sum);
         sdf (h, w) mm signed distance to the TRUE pupil contour in the iris plane (> 0 inside), traced through the cornea for every
         pixel (lids and lashes ignored);  fiss (h, w) 1 where the eye opening is visible."""
    cam = Cam(dev); X0, Y0, Wp, Hp = x0 - pad, y0 - pad, w + 2 * pad, h + 2 * pad
    dt = 1.0 / p["fps"]; exp_t = p["shutter"] * dt; g = torch.Generator(device="cpu").manual_seed(noise_seed)
    outs = {"obs": []}
    for fi, tf in enumerate(range(-(nfr // 2), nfr // 2 + 1)):
        dU = p["lid_v"] * tf * dt; centre = (tf == 0)
        Fr = Frame(p, cam, X0, Y0, Wp, Hp, dU=dU, gj=p["gaze_jit"][fi % 3], dev=dev)
        P, wv, rho, lidv = strand_curves(p, dev, dU)
        # motion blur: 3 sub-steps of the upper-lid rotation over the exposure
        sub = [dU + p["lid_v"] * exp_t * a for a in (-0.5, 0.0, 0.5)]
        Psub = torch.stack([strand_curves(p, dev, su)[0] for su in sub]) if abs(p["lid_v"] * exp_t) > 0.02 else None
        seg2, seg3 = segments(cam, P, wv, p["focus"], p["aper"], p["psf"], Psub, [1, 1, 1] if Psub is not None else None)
        rad = lash_radiance(p, P, cam); radseg = (0.5 * (rad[:, :-1] + rad[:, 1:])).reshape(-1)
        orig = torch.stack(Fr.orig_d + Fr.orig_g)                                            # (4, Hp, Wp, 4)
        lite = torch.cat([Fr.lite, Fr.lite], 0)
        M = lash_maps(seg2, seg3, rho, K_LASH, X0, Y0, Wp, Hp, Fr.zsurf, orig, lite, orient=centre)
        Tcam = torch.exp(M["S"]); Tch = torch.exp(M["Sch"])
        # receiver blur of the diffuse shadow channels: skin subsurface vs eye surfaces
        Td = Tch[:2]; Td = torch.where(Fr.is_skin[None], gblur(Td, p["sss_px"]), gblur(Td, 1.5))
        Ek = Fr.Ek; Esum = Ek.sum(0) + 1e-12
        Bdiff_free = Ek.sum(0) + Fr.Lamb; Bdiff = (Ek * Td).sum(0) + Fr.Lamb
        Gfree = Fr.Gk.sum(0); Gb = (Fr.Gk * Tch[2:]).sum(0)
        # virtual lash images in the cornea (reflection of the lid skin)
        Pv, wvv = virtual_images(P, wv, Fr.Cc, p["Rc"]); s2v, _ = segments(cam, Pv, wvv, p["focus"], p["aper"], p["psf"])
        Sv = lash_maps(s2v, s2v[:, :8] * 0, rho, K_LASH, X0, Y0, Wp, Hp, torch.full_like(Fr.zsurf, 1e9))["S"]
        Tv = torch.exp(Sv); Rfree = Fr.Renv; Rb = Fr.Renv * Tv
        # background optics (depth-varying thin-lens blur + PSF), then the lashes on top
        zz = Fr.zdef.clamp(20, 200); sig = torch.sqrt((p["aper"] * cam.F * (zz - p["focus"]).abs() / (zz * p["focus"]) / 4.0) ** 2 + p["psf"] ** 2)
        if centre:   # all components blurred in one batched pass (blur is linear): diffuse free / shadowed, glints free / bitten, reflection free / lashed
            VB = var_blur(torch.stack([Bdiff_free, Bdiff, Gfree, Gb, Rfree, Rb]), sig)
            Lfree = VB[0] + VB[2] + VB[4]; Lwith = VB[1] + VB[3] + VB[5]
        else: Lwith = var_blur(Bdiff + Gb + Rb, sig)
        lbar = mean_lash_radiance(seg2, radseg, X0, Y0, Wp, Hp, Fr.zsurf, dec(p["lash_grey"])) if "lash_light" in p else dec(p["lash_grey"])
        L = Lwith * Tcam + lbar * (1 - Tcam)
        if overlay is not None:
            dy, dx = overlay["shift"][fi]; a_ov = torch.roll(overlay["a"], (dy, dx), (0, 1))
            L = L * (1 - a_ov) + overlay["l"] * a_ov
            if centre: A_ov = a_ov
        grey = enc(L).clamp(0, 255)
        # sensor noise + codec
        nz = torch.randn(grey.shape, generator=g).to(dev); var = p["sig_r"] ** 2 + p["kap"] * (grey - BLACK).clamp(min=0)
        if fi == 0:        # sensor defects, FIXED over the sequence: hot pixels (the white dots of the real frames) and the fixed-pattern
                           # offsets (pixel / column / row) that dominate the real dark pupil floor (57 % of its variance is frame-fixed)
            hp = torch.rand(grey.shape, generator=g) < p.get("hot_frac", 2e-4); hv = 60 + 195 * torch.rand(grey.shape, generator=g)
            sp_, sc_, sr_ = p.get("fpn", (0.0, 0.0, 0.0))
            fpn = sp_ * torch.randn(grey.shape, generator=g) + sc_ * torch.randn(1, grey.shape[1], generator=g) + sr_ * torch.randn(grey.shape[0], 1, generator=g)
            ba, bl, bp = p.get("band", (0.0, 20.0, 0.0))                                      # row / column banding (v3)
            yy_ = torch.arange(grey.shape[0], dtype=torch.float32)[:, None]; xx_ = torch.arange(grey.shape[1], dtype=torch.float32)[None]
            fpn = fpn + ba * torch.sin(2 * math.pi * (yy_ + Y0) / bl + bp) + 0.5 * ba * torch.sin(2 * math.pi * (xx_ + X0) / (1.7 * bl) + 2 * bp)
            if FLOOR_TEX is not None and p.get("floor_amp", 0) > 0:                         # a REAL NIR dark-floor texture (PopEYE pupils), tiled
                k_ = int(torch.randint(FLOOR_TEX.shape[0], (1,), generator=g)); T_ = FLOOR_TEX[k_].float().cpu()
                if bool(torch.rand(1, generator=g) < 0.5): T_ = T_.flip(-1)
                if bool(torch.rand(1, generator=g) < 0.5): T_ = T_.T
                ry, rx = -(-grey.shape[0] // T_.shape[0]), -(-grey.shape[1] // T_.shape[1])
                fpn = fpn + p["floor_amp"] * T_.repeat(ry, rx)[:grey.shape[0], :grey.shape[1]]
            hp, hv, fpn = hp.to(dev), hv.to(dev), fpn.to(dev)
        gn = (grey + fpn + nz * torch.sqrt(var)).clamp(0, 255)
        gn = torch.where(hp, torch.maximum(gn, hv), gn)
        gn = dct4_quant(gn, p["q_dct"], False).clamp(0, 255).round()
        sl = (slice(pad, pad + h), slice(pad, pad + w))
        outs["obs"].append(gn[sl])
        if centre:
            gf = enc(Lfree).clamp(0, 255); outs["lashfree"] = gf[sl]; alpha_full = 1 - Tcam
            if overlay is not None: alpha_full = 1 - (1 - alpha_full) * (1 - A_ov)
            outs["alpha"] = alpha_full[sl]
            outs["shadow"] = (gf - enc(VB[1] + VB[2] + VB[4]).clamp(0, 255))[sl].clamp(min=0)
            outs["refl"] = (gf - enc(VB[0] + VB[2] + VB[5]).clamp(0, 255))[sl].clamp(min=0)
            outs["bite"] = (gf - enc(VB[0] + VB[3] + VB[4]).clamp(0, 255))[sl].clamp(min=0)
            if overlay is not None:                                                         # merge the overlay's orientation (weight = its alpha)
                M["ocos"] = M["ocos"] + overlay["oc"] * A_ov; M["osin"] = M["osin"] + overlay["os"] * A_ov; M["owt"] = M["owt"] + A_ov
            nrm = torch.sqrt(M["ocos"] ** 2 + M["osin"] ** 2).clamp(min=1e-6)
            outs["ocos"] = (M["ocos"] / nrm)[sl] * (M["owt"][sl] > 1e-3); outs["osin"] = (M["osin"] / nrm)[sl] * (M["owt"][sl] > 1e-3); outs["owt"] = M["owt"][sl]
            outs["sdf"] = Fr.sdf[sl]; outs["fiss"] = Fr.fiss[sl].float(); outs["skin"] = Fr.is_skin[sl].float()
            outs["strands"] = P.detach().cpu().numpy(); outs["lidv"] = lidv.cpu().numpy()
            outs["n_seg"] = int(seg2.shape[0])
    outs["obs"] = torch.stack(outs["obs"])
    return outs

def lash_window(p, rng, w, h, mode=None):
    """a training window: 60 % centred where the upper lash line meets the pupil / iris top, else anywhere over the eye opening"""
    cam = Cam("cpu"); G = np.asarray(p["G"]); Rl = p["Rs"] + p["skin_t"]
    u_ = rng.random(); mode = mode or ("edge" if u_ < 0.6 else ("pupil" if u_ < 0.75 else ("lower" if u_ < 0.87 else "any")))   # v3: lower-lid windows
    if mode == "edge":
        az = rng.uniform(-25, 25); el = p["U0"] + 0.6 * p["pitch"] - p["a_u"] * (az - p["p_u"]) ** 2 + rng.uniform(-4, 6)
    elif mode == "lower":
        az = rng.uniform(-30, 30); el = p["L0"] + p["a_l"] * (az - p["p_l"]) ** 2 + rng.uniform(-6, 3)
    elif mode == "pupil":
        az, el = p["yaw"] * 0.9, p["pitch"] * 0.9
    else:
        az = rng.uniform(-40, 40); el = rng.uniform(p["L0"] - 5, p["U0"] + 15)
    a, e = math.radians(az), math.radians(el)
    P = torch.tensor(G + Rl * np.array([math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e)]), dtype=torch.float32)
    q, _ = cam.proj(P[None]); cx, cy = float(q[0, 0]), float(q[0, 1])
    x0 = int(np.clip(cx - w / 2 + rng.normal(0, w / 8), 0, W - w)); y0 = int(np.clip(cy - h / 2 + rng.normal(0, h / 8), 0, H - h))
    return x0, y0
