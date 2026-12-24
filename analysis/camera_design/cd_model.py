"""camera_design/cd_model.py -- SYNTHETIC population eye + lids + lashes + LEDs + camera chain, rendered in torch (CPU or CUDA).

DATA-FREE: every number below is a published population value or generic optics. No subject frame, crop, fitted pose or measurement
is used or imported (this file imports nothing from the study pipeline), so it can run on a cloud GPU.

Techniques ported from analysis/eyemodel/shader_render (sr_lash.py / eyeoptics.py / UNITY_PORTS 01, 03, 04, 05), re-written generic:
  * analytic eye: ray vs conic of revolution in closed form (cornea front R 7.8 Q -0.25, back R 6.5 Q 0; Navarro 1985 /
    Gullstrand-Le Grand), Snell at both surfaces, flat iris plane 3.6 mm below the apex, sclera sphere; P1 glints of finite LED
    discs (Fresnel R0 at 850 nm); the limbus as a logistic scleral overlap + darker outer band (port 03, generic widths);
  * lid band: the lid-lip albedo band + the posterior-lid-lip shadow on the globe below the upper margin (port 04, as a profile);
  * lashes: analytic coverage of tapered segments = box profile (projected width) (x) Gaussian with
    sigma^2 = sigma_defocus(z)^2 + sigma_lens^2 + n^T Sigma_motion n + 1/12 (sr_lash), per-lash union = max over segments,
    lashes compose by transmission products; thin-lens defocus per vertex (port 05); motion = per-vertex covariance over the exposure;
  * background defocus: per-pixel thin-lens sigma from the apparent depth, applied as a sigma-stack gather; background motion blur by
    sub-step averaging over the exposure.
Units: mm, degrees, seconds; radiance W m^-2 sr^-1.
World frame: origin = eye rotation centre (fixed in the goggle), +z out of the face toward the camera, +y up, +x temporal."""
import math, numpy as np, torch

F32 = torch.float32
# ---------------------------------------------------------------------------------------------------------------- population anatomy
EYE = dict(R1=7.8, Q1=-0.25, R2=6.5, Q2=0.0, cct=0.55,       # cornea front / back (Navarro 1985; Gullstrand-Le Grand posterior 6.5)
           apex=13.5,                                         # corneal apex 13.5 mm in front of the rotation centre (axial 24 mm eye)
           iris_depth=3.6,                                    # iris plane below the apex (ACD ~3.05 + cct 0.55)
           limbus=5.85,                                       # HVID 11.7 mm
           sclera_r=12.0, sclera_cz=0.52,                     # sclera sphere, centre shifted so it meets the cornea at the limbus
           n_cor=1.370, n_aq=1.330)                           # indices near 850 nm
LID = dict(r=13.2,                                            # lid shell radius about the rotation centre
           up0=18.0, lo0=-22.0,                               # margin elevation at the centre (deg): MRD1 ~4 mm, MRD2 ~5 mm
           ku=19.6, kl=14.5,                                  # arch (deg per rad^2): margins meet at the canthi (+-62 deg azimuth)
           amax=62.0, band_mm=0.8, closed_psi=38.0)           # fissure ~29 mm; lid-lip band width; upper-lid rotation at full closure
ALB = dict(skin=0.50, margin=0.18, sclera=0.45, iris=0.20, limbus=0.12, pupil=0.01, retro=0.25, lash=0.04)   # NIR (850 nm) albedos
FRESNEL_CORNEA = ((EYE["n_cor"] - 1) / (EYE["n_cor"] + 1)) ** 2
H_NU = 6.626e-34 * 2.998e8 / 850e-9                          # photon energy at 850 nm (J)

def dev_default(): return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def T(a, dev): return torch.as_tensor(np.asarray(a, np.float64), dtype=F32, device=dev)

def rotx(a):
    a = math.radians(a); c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def roty(a):
    a = math.radians(a); c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def gaze_R(yaw, pitch):
    """eye rotation: yaw toward +x (temporal), pitch up (+y)"""
    return roty(yaw) @ rotx(-pitch)

def unit(v): return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)

# ---------------------------------------------------------------------------------------------------------------------------- pupil
def pupil_r(theta, P):
    """pupil margin radius (mm) vs polar angle on the iris (rad, eye frame, 0 = +x temporal, ccw toward +y).
    P: r0, a2 (k=2 amplitude, mm), phi2 (deg), pulls [(centre deg, amp mm, width deg)]"""
    r = P["r0"] + P.get("a2", 0.0) * torch.cos(2 * (theta - math.radians(P.get("phi2", 0.0))))
    for (c, a, w) in P.get("pulls", []):
        d = torch.remainder(theta - math.radians(c) + math.pi, 2 * math.pi) - math.pi
        r = r + a * torch.exp(-0.5 * (d / math.radians(w)) ** 2)
    return r

class IrisTexture:
    """procedural stroma (port 07 idea, generic): radial fibres from a sum of angular harmonics with radially drifting phases,
    Gaussian crypts, collarette at 1/3 width, dark pigment ruff at the pupil margin. Rubber-sheet coordinate u in [0, 1]
    (u = 0 pupil margin, 1 limbus) so the texture stretches with the pupil (Daugman)."""
    def __init__(s, seed=0, dev="cpu"):
        g = np.random.default_rng(seed); s.dev = dev
        s.k = T(g.integers(18, 140, 48), dev); s.ph = T(g.uniform(0, 2 * np.pi, 48), dev); s.dr = T(g.normal(0, 4, 48), dev)
        s.amp = T(g.uniform(0.02, 0.07, 48), dev)
        s.cu = T(g.uniform(0.15, 0.85, 40), dev); s.ct = T(g.uniform(0, 2 * np.pi, 40), dev)
        s.cw = T(g.uniform(0.03, 0.08, 40), dev); s.ca = T(g.uniform(0.3, 0.6, 40), dev)
    def albedo(s, u, th):
        a = torch.ones_like(u)
        for i in range(0, 48, 12):                                    # chunks keep memory bounded
            a = a + (s.amp[i:i + 12] * torch.cos(s.k[i:i + 12] * th[..., None] + s.ph[i:i + 12] + s.dr[i:i + 12] * u[..., None])).sum(-1)
        for i in range(0, 40, 10):
            dth = torch.remainder(th[..., None] - s.ct[i:i + 10] + math.pi, 2 * math.pi) - math.pi
            a = a - (s.ca[i:i + 10] * torch.exp(-0.5 * (((u[..., None] - s.cu[i:i + 10]) / s.cw[i:i + 10]) ** 2
                                                       + (dth * 2.5 / (s.cw[i:i + 10] * 20)) ** 2 * 400))).sum(-1)
        a = a + 0.35 * torch.exp(-0.5 * ((u - 0.33) / 0.035) ** 2)   # collarette
        a = a * (1 - 0.75 * torch.exp(-u / 0.025))                      # pigment ruff (dark rim at the margin)
        return ALB["iris"] * a.clamp(0.15, 2.5)

# ---------------------------------------------------------------------------------------------------------------------------- lashes
def lash_set(seed=0, n_total=130, temporal_density=1.0, thirds=(0.23, 0.44, 0.33), tangle=True):
    """upper-lid lashes from population statistics (open-lid frame, world mm).
    Count ~130 upper lashes and density by thirds nasal/central/temporal 23/44/33 % (Kerbiriou, Avril & Marchal 2024, CGF 43(2) e15040;
    only count and split verified). Length / curl / width: generic population values (upper lash length ~8-12 mm, base diameter
    ~0.08-0.12 mm, upward curl; flagged in RESULTS.md as not verified against the Kerbiriou tables).
    temporal_density scales the temporal third's count (the tangle sweep). Returns dict P (N, K+1, 3), w (N, K+1), rho (N), third (N)."""
    g = np.random.default_rng(seed); K = 14
    am = LID["amax"] - 6.0                                            # lash line stops short of the canthi
    edges = np.linspace(-am, am, 4)                                    # nasal (-x) | central | temporal (+x)
    counts = [int(round(n_total * thirds[0])), int(round(n_total * thirds[1])), int(round(n_total * thirds[2] * temporal_density))]
    Ps, Ws, R, TH = [], [], [], []
    for third, n in enumerate(counts):
        for _ in range(n):
            a = g.uniform(edges[third], edges[third + 1])
            ar = math.radians(a); phi = math.radians(LID["up0"] - LID["ku"] * ar * ar)
            q = np.array([math.cos(phi) * math.sin(ar), math.sin(phi), math.cos(phi) * math.cos(ar)])
            nrm = q.copy(); up = np.array([-math.sin(phi) * math.sin(ar), math.cos(phi), -math.sin(phi) * math.cos(ar)])
            lat = np.array([math.cos(ar), 0.0, -math.sin(ar)])
            root = q * (LID["r"] + g.uniform(0.3, 1.2)) + up * g.uniform(-0.15, 0.15)       # 2-3 rows on the anterior margin
            L = {0: g.normal(7.8, 1.0), 1: g.normal(10.0, 1.2), 2: g.normal(9.0, 1.4)}[third]
            L = float(np.clip(L, 5.0, 13.0))
            th0 = g.normal(-20, 9); k0 = g.normal(7.0, 2.2)                                    # deg, deg/mm (upward curl)
            jit = 14.0 if (third == 2 and tangle) else 6.0
            psi = g.normal(0, jit) + (0.35 * a if third != 1 else 0.15 * a) * 0.3            # lateral fan (deg)
            kpsi = g.normal(0, 2.5 if (third == 2 and tangle) else 0.8)                       # out-of-plane twist (deg/mm)
            ds = L / K; p = root.copy(); pts = [p.copy()]
            for j in range(K):
                sm = (j + 0.5) * ds
                th = math.radians(th0 + k0 * sm); ps = math.radians(psi + kpsi * sm)
                hor = math.cos(ps) * nrm + math.sin(ps) * lat
                v = math.cos(th) * hor + math.sin(th) * up
                p = p + v * ds; pts.append(p.copy())
            w0 = g.uniform(0.08, 0.12)
            Ps.append(np.array(pts)); Ws.append(w0 * (1 - 0.65 * np.linspace(0, 1, K + 1))); R.append(g.uniform(0.85, 0.97)); TH.append(third)
    return dict(P=np.array(Ps), w=np.array(Ws), rho=np.array(R), third=np.array(TH))

def lid_pose(P, psi):
    """rigid upper-lid rotation about the x axis through the rotation centre: psi > 0 closes (elevation falls by psi)"""
    return P @ rotx(psi).T

# ------------------------------------------------------------------------------------------------------------------- lid kinematics
def lid_opening(t, T_open=0.200, psi_c=LID["closed_psi"]):
    """upper-lid rotation (deg) during a blink re-opening starting closed at t = 0. Opening ~200 ms, slower than closing (~67 ms):
    a minimum-jerk profile on a skewed clock (early peak velocity, slow tail), as described for the up-phase (Evinger et al. 1991)."""
    tau = 1 - (1 - np.clip(np.asarray(t, float) / T_open, 0, 1)) ** 1.5   # skewed clock: finite start velocity, slow tail
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    return psi_c * (1 - s)

# --------------------------------------------------------------------------------------------------------------------------- camera
SENSORS = {   # generic published-datasheet class values at 850 nm (QE approximate; check vendor curves before buying)
    "IMX273": dict(W=1440, H=1080, pitch=3.45e-3, qe=0.17, fw=10500, rn=2.3, fps=226, gs=True, part="Sony IMX273 1.6 MP global shutter (e.g. Basler ace acA1440-220um / FLIR BFS-U3-16S2M)"),
    "IMX264": dict(W=2448, H=2048, pitch=3.45e-3, qe=0.17, fw=10500, rn=2.4, fps=35, gs=True, part="Sony IMX264 5 MP GS (USB3, 35 fps)"),
    "IMX547": dict(W=2472, H=2064, pitch=2.74e-3, qe=0.15, fw=9600, rn=2.0, fps=122, gs=True, part="Sony IMX547 5.1 MP Pregius S GS (e.g. Basler ace 2 a2A2448-105g5m / FLIR BFS-U3-51S5M)"),
    "IMX287": dict(W=720, H=540, pitch=6.9e-3, qe=0.27, fw=22000, rn=3.0, fps=525, gs=True, part="Sony IMX287 0.4 MP GS high-speed (e.g. Basler acA720-520um)"),
    "OV9281": dict(W=1280, H=800, pitch=3.0e-3, qe=0.30, fw=8000, rn=4.0, fps=120, gs=True, part="OmniVision OV9281 1 MP GS (Arducam / Innomaker USB modules)"),
    "AR0234": dict(W=1920, H=1200, pitch=3.0e-3, qe=0.24, fw=9000, rn=3.0, fps=120, gs=True, part="onsemi AR0234 2.3 MP GS (e.g. e-con See3CAM_24CUG)"),
    "CCTV": dict(W=1440, H=1080, pitch=4.8e-3, qe=0.20, fw=15000, rn=8.0, fps=30, gs=False, part="analog/CCTV-class goggle camera + recorder (generic reference chain, not a measured device)"),
}

class Camera:
    """thin-lens camera viewed through the 45 deg hot mirror. The mirror only folds the path, so it is modelled by the VIRTUAL camera
    (mirror image of the real one): position `D` mm from the target along a direction at elevation `el` / azimuth `az` (deg) from the
    eye's primary axis. Magnification set by the lens focal length f (M12) and D. Pinhole projection with the in-focus image distance."""
    def __init__(s, sensor="IMX273", f=16.0, N=4.0, D=None, pxmm=None, el=0.0, az=0.0, focus_dz=0.0, target=(0.0, 0.0, 10.4),
                 dev="cpu", sigma_lens_um=2.0):
        s.sn = dict(SENSORS[sensor]); s.sensor = sensor; s.f, s.N = float(f), float(N); p = s.sn["pitch"]; s.dev = dev
        if D is None:                                                  # D from the requested px/mm: m = f / (D - f) = pxmm * p
            m = pxmm * p; D = f + f / m
        s.D = float(D); s.m = s.f / (s.D - s.f); s.pxmm = s.m / p
        s.s_focus = s.D - focus_dz                                     # focus plane distance (focus_dz > 0 = focus nearer the camera)
        v = s.f * s.s_focus / (s.s_focus - s.f); s.Fpx = v / p         # image distance -> focal length in px
        e, a = math.radians(el), math.radians(az)
        dc = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(e) * math.cos(a)])
        s.target = np.asarray(target, float); s.C = s.target + s.D * dc
        fwd = -dc; down = np.array([0.0, -1.0, 0.0]); down = down - (down @ fwd) * fwd; down /= np.linalg.norm(down)
        right = np.cross(down, fwd)
        s.Rc = np.stack([right, down, fwd])                           # rows: camera axes in world
        s.W, s.H = s.sn["W"], s.sn["H"]; s.cx, s.cy = s.W / 2, s.H / 2
        s.sigma0 = math.hypot(0.42 * 0.85e-3 * s.N, sigma_lens_um * 1e-3) / p   # diffraction (Airy sigma ~0.42 lambda N) + lens (px)
        s.el, s.az = el, az
    def project(s, X):
        """world (..., 3) numpy or torch -> pixel (u, v), depth z (mm along the axis)"""
        if isinstance(X, torch.Tensor):
            Rc = T(s.Rc, X.device); Cc = T(s.C, X.device); Y = (X - Cc) @ Rc.T
        else: Y = (np.asarray(X) - s.C) @ s.Rc.T
        z = Y[..., 2]; return s.cx + s.Fpx * Y[..., 0] / z, s.cy + s.Fpx * Y[..., 1] / z, z
    def rays(s, x0, y0, w, h, ss, dev):
        """rays through sub-pixel samples of the crop [x0, x0+w) x [y0, y0+h): returns o (n, 3), d (n, 3) world, shape (h*ss, w*ss)"""
        off = (torch.arange(ss, device=dev, dtype=F32) + 0.5) / ss
        xs = (torch.arange(w, device=dev, dtype=F32)[:, None] + x0 + off[None]).reshape(-1)
        ys = (torch.arange(h, device=dev, dtype=F32)[:, None] + y0 + off[None]).reshape(-1)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        dc = torch.stack([(X - s.cx) / s.Fpx, (Y - s.cy) / s.Fpx, torch.ones_like(X)], -1).reshape(-1, 3)
        d = unit(dc @ T(s.Rc, dev)); o = T(s.C, dev).expand_as(d)
        return o, d, (h * ss, w * ss)
    def defocus_sigma(s, z):
        """thin-lens blur: circle diameter on the sensor c = (f/N) f |z - s| / (z (s - f)); sigma = c / 4 (uniform disc), px"""
        c = (s.f / s.N) * s.f * abs(z - s.s_focus) / (z * (s.s_focus - s.f))
        return c / 4.0 / s.sn["pitch"]
    def electrons_per_radiance(s, t_exp):
        """e- per (W m^-2 sr^-1) per pixel: E_sensor = pi L T / (4 N^2 (1+m)^2), x pixel area x t x QE / h nu (lens T 0.9)"""
        p_m = s.sn["pitch"] * 1e-3
        return math.pi * 0.9 / (4 * s.N ** 2 * (1 + s.m) ** 2) * p_m * p_m * t_exp * s.sn["qe"] / H_NU
    def fov_mm(s): return s.W / s.pxmm, s.H / s.pxmm

# --------------------------------------------------------------------------------------------------------------------- illumination
def led_layout(name, cam=None, E_total=10.0):
    """generic LED layouts (world mm), each scaled so the summed corneal irradiance at the apex is E_total W/m^2
    (10 W/m^2 = 1 mW/cm^2, 10 % of the IEC 62471 exempt-group IR cornea limit for t > 1000 s).
    rim2 : two rim LEDs nasal/temporal ~22 deg off axis (glints ~1.5 mm from the corneal centre: ON the pupil margin)
    wide2: two LEDs ~60 deg off axis (glints ~3.9 mm out: outside a 6 mm pupil)
    wide4: four LEDs ~60 deg (two above, two below the horizontal)
    near2: two LEDs ~7 deg off axis around the lens (glints ~0.5 mm, inside the pupil)
    coax : one LED on the camera axis via the beam path (bright pupil) + wide2"""
    apex = np.array([0, 0, EYE["apex"]]); L = []
    def at(az, el, d):
        a, e = math.radians(az), math.radians(el)
        return apex + d * np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    if name == "rim2": L = [at(22, -4, 40), at(-22, -4, 40)]
    elif name == "wide2": L = [at(60, -5, 25), at(-60, -5, 25)]
    elif name == "wide4": L = [at(55, 25, 25), at(-55, 25, 25), at(55, -30, 25), at(-55, -30, 25)]
    elif name == "near2": L = [at(7, -3, 45), at(-7, -3, 45)]
    elif name == "coax":
        L = [at(60, -5, 25), at(-60, -5, 25)]
        Cc = cam.C if cam is not None else apex + np.array([0, 0, 60.0]); L.append(Cc + 0.0)
    else: raise ValueError(name)
    L = np.array(L, float)
    # irradiance at the apex (normal +z) per unit intensity
    g = np.array([max((l - apex)[2] / np.linalg.norm(l - apex), 0) / (np.linalg.norm(l - apex) * 1e-3) ** 2 for l in L])
    I0 = E_total / g.sum()                                             # W/sr per LED (equal intensities)
    coax = np.zeros(len(L), bool)
    if name == "coax": coax[-1] = True
    return dict(name=name, pos=L, I0=np.full(len(L), I0), r=np.full(len(L), 1.0), coax=coax)

# ------------------------------------------------------------------------------------------------------------------------- tracing
def conic_isect(o, d, apex, R, Q, ap):
    """eye frame, axis +z outward, vertex (0, 0, apex), surface |p'|^2 + Q h^2 - 2 R h = 0, h = depth below the vertex (eyeoptics).
    Returns t (nan = miss), point, unit normal pointing +z-ish (outward)."""
    p = o.clone(); p[:, 2] = p[:, 2] - apex
    da = -d[:, 2]; pa = -p[:, 2]
    qa = (d * d).sum(-1) + Q * da * da; qb = 2 * ((p * d).sum(-1) + Q * pa * da - R * da); qc = (p * p).sum(-1) + Q * pa * pa - 2 * R * pa
    disc = qb * qb - 4 * qa * qc; sq = torch.sqrt(disc.clamp(min=0))
    out = torch.full_like(qa, float("nan"))
    for t in ((-qb - sq) / (2 * qa), (-qb + sq) / (2 * qa)):
        P = p + t[:, None] * d; h = -P[:, 2]; rho = torch.sqrt((P[:, :2] ** 2).sum(-1))
        ok = (disc >= 0) & (t > 1e-6) & (rho < ap) & (h > -1e-3) & (h < 0.95 * R) & torch.isnan(out)
        out = torch.where(ok, t, out)
    P = p + out[:, None] * d; h = -P[:, 2]
    a = torch.tensor([0.0, 0.0, -1.0], device=o.device)
    g = 2 * P + 2 * Q * h[:, None] * a - 2 * R * a
    P[:, 2] = P[:, 2] + apex
    return out, P, unit(g)

def refract(d, n, eta):
    """n faces the incident side (n.d < 0)"""
    c = -(d * n).sum(-1, keepdim=True); k = 1 - eta * eta * (1 - c * c)
    return unit(eta * d + (eta * c - torch.sqrt(k.clamp(min=0))) * n)

def sphere_isect(o, d, c, r, far=False):
    oc = o - c; b = (oc * d).sum(-1); cc = (oc * oc).sum(-1) - r * r; disc = b * b - cc
    sq = torch.sqrt(disc.clamp(min=0)); t = (-b + sq) if far else (-b - sq)
    t = torch.where((disc >= 0) & (t > 1e-6), t, torch.full_like(t, float("nan")))
    return t

# ---------------------------------------------------------------------------------------------------------------------- the scene
class Scene:
    """population eye + lids + lashes + LEDs. State per sub-step: dict(gaze=(yaw, pitch), trans=(x, y, z) eye-in-goggle mm,
    pupil=dict(r0, a2, phi2, pulls), psi=upper-lid closure deg)."""
    def __init__(s, leds, lashes=None, iris_seed=0, dev="cpu"):
        s.dev = dev; s.leds = leds; s.tex = IrisTexture(iris_seed, dev); s.lashes = lashes
        s.Lp = T(leds["pos"], dev); s.I0 = T(leds["I0"], dev); s.Lr = T(leds["r"], dev); s.coax = torch.as_tensor(leds["coax"], device=dev)

    def irradiance(s, P, n, extra=None):
        """sum_LED I0 max(n.l, 0) / d^2 (W/m^2), world points P (n, 3), normals n; returns total and the coaxial part"""
        v = s.Lp[None] - P[:, None]; d2 = (v * v).sum(-1); l = v / d2.sqrt()[..., None]
        E = s.I0[None] * (n[:, None] * l).sum(-1).clamp(min=0) / (d2 * 1e-6)
        return E.sum(-1), (E * s.coax[None].float()).sum(-1)

    def shade(s, o, d, st, cam):
        """radiance + apparent camera depth for world rays (o, d) at state st"""
        dev = s.dev; n = o.shape[0]
        Rg = T(gaze_R(*st["gaze"]), dev); tr = T(st.get("trans", (0, 0, 0)), dev)
        oe = (o - tr) @ Rg; de = d @ Rg                                   # world -> eye frame (Rg^T applied on the right)
        Lrad = torch.zeros(n, device=dev); depth = torch.zeros(n, device=dev)
        fwd = T(cam.Rc[2], dev); Cw = T(cam.C, dev)
        # --- cornea front
        t1, P1, n1 = conic_isect(oe, de, EYE["apex"], EYE["R1"], EYE["Q1"], EYE["limbus"])
        hitc = ~torch.isnan(t1)
        # --- sclera (outside the corneal aperture)
        cs = torch.tensor([0, 0, EYE["sclera_cz"]], device=dev, dtype=F32)
        ts = sphere_isect(oe, de, cs, EYE["sclera_r"])
        hits = (~hitc) & ~torch.isnan(ts)
        # glints (P1): reflect at the cornea, LED discs in the eye frame
        Le = (s.Lp - tr) @ Rg
        refl = de - 2 * (de * n1).sum(-1, keepdim=True) * n1
        # inside: refract twice, iris plane
        d1 = refract(de, n1, 1.0 / EYE["n_cor"])
        t2, P2, n2 = conic_isect(P1, d1, EYE["apex"] - EYE["cct"], EYE["R2"], EYE["Q2"], EYE["limbus"] + 0.3)
        d2 = refract(d1, n2, EYE["n_cor"] / EYE["n_aq"])
        zi = EYE["apex"] - EYE["iris_depth"]
        ti = (zi - P2[:, 2]) / d2[:, 2]; Pi = P2 + ti[:, None] * d2
        rho = torch.sqrt((Pi[:, :2] ** 2).sum(-1)); th = torch.atan2(Pi[:, 1], Pi[:, 0])
        rp = pupil_r(th, st["pupil"])
        inpup = rho < rp
        u = ((rho - rp) / (EYE["limbus"] - rp)).clamp(0, 1)
        # irradiance on the iris: LEDs through the cornea (transmission 0.95, direct-path approximation), iris normal = eye +z
        nz = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
        Piw = Pi @ Rg.T + tr; nzw = nz @ Rg.T
        Ei, Ecx = s.irradiance(Piw, nzw)
        need = (hitc & ~inpup).nonzero().squeeze(1)                 # texture only where the iris is actually seen
        alb_i = torch.full_like(u, ALB["iris"])
        if need.numel(): alb_i[need] = s.tex.albedo(u[need], th[need])
        alb_i = torch.where(u > 0.93, alb_i * (1 - 0.5 * ((u - 0.93) / 0.07)), alb_i)      # darker outer iris toward the limbal ring
        L_in = torch.where(inpup, (ALB["pupil"] * Ei + ALB["retro"] * Ecx) / math.pi, alb_i * 0.95 * Ei / math.pi) * 0.95
        Lg = torch.zeros(n, device=dev)
        Lled = s.I0 / (math.pi * (s.Lr * 1e-3) ** 2)                    # LED face radiance (W m^-2 sr^-1)
        for j in range(len(s.I0)):
            v = unit(Le[j][None] - P1); dist = (Le[j][None] - P1).norm(dim=-1)
            ang = torch.acos(((refl * v).sum(-1)).clamp(-1, 1)); aR = s.Lr[j] / dist
            Lg = Lg + FRESNEL_CORNEA * Lled[j] * ((aR - ang) / (0.15 * aR) + 0.5).clamp(0, 1)
        L_c = L_in + Lg
        tin = torch.nan_to_num(t2) / EYE["n_cor"] + torch.nan_to_num(ti) / EYE["n_aq"]
        Pc_app = (P1 + tin[:, None] * de) @ Rg.T + tr                    # apparent (refracted) point along the camera ray
        # sclera
        Ps = oe + torch.nan_to_num(ts)[:, None] * de; ns = unit(Ps - cs)
        rs = torch.sqrt((Ps[:, :2] ** 2).sum(-1))
        wl = torch.sigmoid((rs - (EYE["limbus"] + 0.3)) / (0.57 / 4.39))    # limbus logistic 10-90 % width 0.57 mm (port 03, generic)
        band = 1 - 0.39 * torch.exp(-0.5 * ((rs - EYE["limbus"] - 0.9) / 0.45) ** 2)  # darker outer limbal band (port 03: factor 0.61)
        alb_s = (ALB["limbus"] * (1 - wl) + ALB["sclera"] * wl) * band
        Psw = Ps @ Rg.T + tr; Es, _ = s.irradiance(Psw, ns @ Rg.T)
        L_s = alb_s * Es / math.pi
        L_eye = torch.where(hitc, L_c, torch.where(hits, L_s, torch.zeros_like(L_s)))
        P_eye = torch.where(hitc[:, None], Pc_app, torch.where(hits[:, None], Psw, o + 30 * d))
        # --- lids (face-fixed): first hit on the lid shell
        tl = sphere_isect(o, d, torch.zeros(3, device=dev), LID["r"]); Pl = o + torch.nan_to_num(tl)[:, None] * d
        Plu = Pl @ T(rotx(-st.get("psi", 0.0)), dev).T                  # undo the upper-lid rotation (Rx(psi)^T = Rx(-psi))
        az = torch.atan2(Pl[:, 0], Pl[:, 2]); el = torch.rad2deg(torch.asin((Pl[:, 1] / LID["r"]).clamp(-1, 1)))
        azu = torch.atan2(Plu[:, 0], Plu[:, 2]); elu = torch.rad2deg(torch.asin((Plu[:, 1] / LID["r"]).clamp(-1, 1)))
        phu = LID["up0"] - LID["ku"] * azu ** 2; phl = LID["lo0"] + LID["kl"] * az ** 2
        band_deg = math.degrees(LID["band_mm"] / LID["r"])
        upper = (elu > phu) | (azu.abs() > math.radians(LID["amax"])); lower = (el < phl) | (az.abs() > math.radians(LID["amax"]))
        miss = torch.isnan(tl)                                         # outside the lid shell: periorbital skin plane z = 8 mm
        tp = (8.0 - o[:, 2]) / d[:, 2]; Pl = torch.where(miss[:, None], o + tp[:, None] * d, Pl)
        upper = upper & ~miss; lower = lower & ~miss
        lid = upper | lower | miss
        alb_l = torch.full_like(L_s, ALB["skin"])
        alb_l = torch.where(upper & (elu - phu < band_deg), torch.full_like(L_s, ALB["margin"]), alb_l)
        alb_l = torch.where(lower & ~upper & (phl - el < band_deg), torch.full_like(L_s, ALB["margin"]), alb_l)
        zf = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
        nl = torch.where(miss[:, None], zf, unit(unit(Pl) + 1.5 * zf))   # skin shading normal flattened toward the face plane
        El, _ = s.irradiance(Pl, nl); L_l = alb_l * El / math.pi
        # posterior-lid-lip shadow on the globe just below the upper margin (port 04 profile; generic depth 0.55, 1/e 0.35 mm)
        dmm = torch.deg2rad(phu - elu) * LID["r"]
        sh = 1 - 0.55 * torch.exp(-dmm.clamp(min=0) / 0.35)
        L_eye = L_eye * torch.where(~upper & ~torch.isnan(tl), sh, torch.ones_like(sh))
        Lrad = torch.where(lid, L_l, L_eye)
        P = torch.where(lid[:, None], Pl, P_eye)
        depth = ((P - Cw) * fwd).sum(-1)
        return Lrad, depth

    def lash_geometry(s, st_list, sw):
        """posed lash polylines for the sub-steps: mean (N, K+1, 3) and the per-sub-step positions (S, N, K+1, 3)"""
        P0 = s.lashes["P"]; S = np.stack([lid_pose(P0, st.get("psi", 0.0)) for st in st_list])
        return S

def render(scene, cam, states, crop, ss=2, lashes=True, chunk=600000, sw=None):
    """linear radiance image of crop (x0, y0, w, h) at sensor resolution, averaged over the exposure sub-steps `states`
    (equal weights or sw), with per-pixel thin-lens defocus, lens/diffraction PSF, and analytic lash coverage.
    Returns dict(L (h, w) radiance, depth (h, w), Tlash (h, w), sig (h, w) background blur px)."""
    dev = scene.dev; x0, y0, w, h = crop
    o, d, (H2, W2) = cam.rays(x0, y0, w, h, ss, dev)
    sw = np.full(len(states), 1.0 / len(states)) if sw is None else np.asarray(sw) / np.sum(sw)
    acc = torch.zeros(o.shape[0], device=dev); dep = torch.zeros(o.shape[0], device=dev)
    for st, wgt in zip(states, sw):
        for i in range(0, o.shape[0], chunk):
            L, z = scene.shade(o[i:i + chunk], d[i:i + chunk], st, cam)
            acc[i:i + chunk] += wgt * L; dep[i:i + chunk] += wgt * z
    img = acc.view(h, ss, w, ss).mean((1, 3)); z = dep.view(h, ss, w, ss).mean((1, 3))
    sig = torch.sqrt(cam.defocus_sigma(z) ** 2 + cam.sigma0 ** 2)
    img = blur_stack(img, sig)
    Tl = torch.ones_like(img)
    if lashes and scene.lashes is not None:
        key = (id(cam), tuple(crop), tuple(round(float(st.get("psi", 0.0)), 6) for st in states), tuple(np.round(sw, 6)))
        cache = scene.__dict__.setdefault("_lash_cache", {})            # lashes depend only on the lid pose: reuse across gaze frames
        if key not in cache:
            if len(cache) > 8: cache.clear()
            cache[key] = lash_transmission(scene, cam, states, sw, crop)
        Tl, Llash = cache[key]
        img = img * Tl + Llash * (1 - Tl)
    return dict(L=img, depth=z, Tlash=Tl, sig=sig)

def gauss_blur(img, sig):
    if sig <= 0.05: return img
    r = max(1, int(math.ceil(3 * sig))); x = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-0.5 * (x / sig) ** 2); k = k / k.sum(); im = img[None, None]
    im = torch.nn.functional.conv2d(torch.nn.functional.pad(im, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    im = torch.nn.functional.conv2d(torch.nn.functional.pad(im, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return im[0, 0]

def blur_stack(img, sig):
    """spatially varying Gaussian blur: blur at geometric sigma levels, gather per pixel by linear interpolation in sigma"""
    smax = float(sig.max()); levels = [0.0]; v = 0.35
    while v < smax * 1.2: levels.append(v); v *= 1.5
    levels.append(v)
    stack = torch.stack([gauss_blur(img, l) for l in levels]); lv = torch.tensor(levels, device=img.device)
    idx = torch.searchsorted(lv, sig.contiguous()).clamp(1, len(levels) - 1)
    lo, hi = lv[idx - 1], lv[idx]; f = ((sig - lo) / (hi - lo)).clamp(0, 1)
    a = torch.gather(stack, 0, (idx - 1)[None]).squeeze(0); b = torch.gather(stack, 0, idx[None]).squeeze(0)
    return a * (1 - f) + b * f

def lash_transmission(scene, cam, states, sw, crop):
    """analytic lash coverage (sr_lash port): transmission T (h, w) and lash radiance (h, w)"""
    dev = scene.dev; x0, y0, w, h = crop
    Ps = scene.lash_geometry(states, sw)                               # (S, N, K+1, 3)
    swt = np.asarray(sw)[:, None, None, None]
    Pm = (Ps * swt).sum(0)
    u, v, z = cam.project(Ps); q = np.stack([u, v], -1)                # (S, N, K+1, 2)
    qm = (q * swt[..., :1]).sum(0); dq = q - qm[None]
    Sig = (swt[..., :1, None] * dq[..., :, None] * dq[..., None, :]).sum(0)     # (N, K+1, 2, 2) motion covariance (px^2)
    zm = (z * swt[..., 0]).sum(0)
    wpx = scene.lashes["w"] * cam.Fpx / zm
    sd = cam.defocus_sigma(zm)
    sig2 = sd ** 2 + cam.sigma0 ** 2 + 1.0 / 12
    # lash radiance: lash albedo x irradiance at the lash midpoint (normal toward the camera)
    mid = torch.as_tensor(Pm[:, Pm.shape[1] // 2], dtype=F32, device=dev)
    nC = unit(T(cam.C, dev)[None] - mid); El, _ = scene.irradiance(mid, nC)
    Llash_i = ALB["lash"] * El / math.pi
    logT = torch.zeros(h, w, device=dev); Lnum = torch.zeros(h, w, device=dev); Lden = torch.zeros(h, w, device=dev)
    N = qm.shape[0]
    for i in range(N):
        a = qm[i, :-1]; b = qm[i, 1:]; e = b - a; L2 = (e * e).sum(-1).clip(1e-9)
        nrm = np.stack([-e[:, 1], e[:, 0]], -1) / np.sqrt(L2)[:, None]
        nSn = lambda S_: np.einsum("ki,kij,kj->k", nrm, S_, nrm)
        sa = np.sqrt(sig2[i, :-1] + nSn(Sig[i, :-1])); sb = np.sqrt(sig2[i, 1:] + nSn(Sig[i, 1:]))
        pad = 3 * max(sa.max(), sb.max()) + wpx[i].max() + 2
        bx0 = int(math.floor(min(a[:, 0].min(), b[:, 0].min()) - pad)) - x0; bx1 = int(math.ceil(max(a[:, 0].max(), b[:, 0].max()) + pad)) - x0
        by0 = int(math.floor(min(a[:, 1].min(), b[:, 1].min()) - pad)) - y0; by1 = int(math.ceil(max(a[:, 1].max(), b[:, 1].max()) + pad)) - y0
        bx0, by0 = max(bx0, 0), max(by0, 0); bx1, by1 = min(bx1, w), min(by1, h)
        if bx1 <= bx0 or by1 <= by0: continue
        ys = torch.arange(by0, by1, device=dev, dtype=F32) + y0 + 0.5; xs = torch.arange(bx0, bx1, device=dev, dtype=F32) + x0 + 0.5
        Y, X = torch.meshgrid(ys, xs, indexing="ij"); pxy = torch.stack([X, Y], -1)[..., None, :]          # (hb, wb, 1, 2)
        A = T(a, dev); E_ = T(e, dev); t = (((pxy - A) * E_).sum(-1) / T(L2, dev)).clamp(0, 1)            # (hb, wb, K)
        dist = ((pxy - (A + t[..., None] * E_)) ** 2).sum(-1).sqrt()
        wv = T(wpx[i, :-1], dev) * (1 - t) + T(wpx[i, 1:], dev) * t
        sg = T(sa, dev) * (1 - t) + T(sb, dev) * t
        cov = 0.5 * (torch.erf((wv / 2 + dist) / (math.sqrt(2) * sg)) + torch.erf((wv / 2 - dist) / (math.sqrt(2) * sg)))
        # a motion-smeared tube spreads its area: coverage scales by w / sqrt(w^2 + 12 n^T S n) when the motion widens it (area conserving)
        cm = cov.amax(-1) * float(scene.lashes["rho"][i])
        logT[by0:by1, bx0:bx1] += torch.log1p(-cm.clamp(max=0.999))
        Lnum[by0:by1, bx0:bx1] += cm * Llash_i[i]; Lden[by0:by1, bx0:bx1] += cm
    Tl = torch.exp(logT); Llash = torch.where(Lden > 0, Lnum / Lden.clamp(min=1e-9), torch.zeros_like(Lnum))
    return Tl, Llash

# ----------------------------------------------------------------------------------------------------------------------- sensor
def sensor(L, cam, t_exp, gen, bits=8, gain_ref=None, black=4.0):
    """radiance -> electrons (shot Poisson as Gaussian, read noise, full well) -> ADC code. Gain: a skin-white reference radiance
    (gain_ref, W m^-2 sr^-1) maps to 80 % of full scale, but never below the full-well-limited gain. Returns float codes (h, w)."""
    k = cam.electrons_per_radiance(t_exp); e = (L * k).clamp(min=0)
    e = e + torch.sqrt(e) * torch.randn(e.shape, generator=gen, device=e.device) + cam.sn["rn"] * torch.randn(e.shape, generator=gen, device=e.device)
    e = e.clamp(0, cam.sn["fw"])
    full = 2 ** bits - 1; e_ref = (gain_ref or 1.0) * k
    g = max(0.8 * (full - black) / max(e_ref, 1e-9), (full - black) / cam.sn["fw"])
    return torch.round(e * g + black).clamp(0, full), dict(gain=g, e_ref=e_ref, k=k)

def skin_ref_radiance(leds):
    """radiance of albedo-0.5 skin at the corneal apex position facing +z (the auto-exposure reference)"""
    return ALB["skin"] * 10.0 / math.pi
