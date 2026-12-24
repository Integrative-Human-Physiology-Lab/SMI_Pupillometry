"""TWO_EYES nose / face occluder from the Gawain head proxy (Unity export of the open scene, LASH_MATCH/montecarlo_v2/unity_export,
read-only): rig frame of the LEFT eye (eye centre origin, -z toward the camera, x = subject's left, nasal -x), mm. The crop covers
the left orbit to ~3 mm past Gawain's midline (x = -34.1 mm: his eye is 34.1 mm off the midline, IOD 68.2); the right half of
the nose is the mirror image about that midline.

Height field zf(x, y) = the most anterior skin point (min z) above each (x, y) cell (0.25 mm). A ray from a corneal glint point to a
source is OCCLUDED where it runs behind the skin (ray z > zf). margin = max over the path of (ray z - zf): > 0 = blocked by that many
mm of nose (the nose would have to be that much flatter, along the line of sight, to let the light through)."""
import json, re, numpy as np
EXP = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/unity_export/"
MID = -34.1; CELL = 0.25; X0, X1, Y0, Y1 = -72.0, 6.0, -20.0, 20.0
def _mesh(name="LashLightDemo_HeadProxy"):
    t = re.sub(r":\s*(R|NaN|-?Infinity)\s*([,}\]])", r": null\2", open(EXP + "scene.json", encoding="utf-8").read()); js = json.loads(t)
    r = [q for q in js["renderers"] if name in q["path"]][0]; raw = np.fromfile(EXP + r["file"], np.uint8); n, m = r["n_vert"], r["n_tri"]
    V = np.frombuffer(raw[:12 * n], np.float32).reshape(n, 3).astype(float); T = np.frombuffer(raw[24 * n:24 * n + 12 * m], np.int32).reshape(m, 3)
    return V, T, js["eye"]["pos"]
def height_field():
    V, T, eye = _mesh(); nx, ny = int((X1 - X0) / CELL), int((Y1 - Y0) / CELL); Z = np.full((ny, nx), np.inf)
    k = 12; a, b = np.meshgrid(np.linspace(0, 1, k), np.linspace(0, 1, k)); a, b = a.ravel(), b.ravel(); keep = a + b <= 1; a, b = a[keep], b[keep]
    P = V[T[:, 0]][:, None] * (1 - a - b)[None, :, None] + V[T[:, 1]][:, None] * a[None, :, None] + V[T[:, 2]][:, None] * b[None, :, None]; P = P.reshape(-1, 3)
    P = np.r_[P[P[:, 0] >= MID], np.c_[2 * MID - P[P[:, 0] >= MID][:, 0], P[P[:, 0] >= MID][:, 1:]]]   # left half + its mirror
    ix = ((P[:, 0] - X0) / CELL).astype(int); iy = ((P[:, 1] - Y0) / CELL).astype(int); ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.minimum.at(Z, (iy[ok], ix[ok]), P[ok, 2]); return Z
ZF = None
def zf(x, y):
    global ZF
    if ZF is None: ZF = height_field()
    ix = np.clip(((np.asarray(x) - X0) / CELL).astype(int), 0, ZF.shape[1] - 1); iy = np.clip(((np.asarray(y) - Y0) / CELL).astype(int), 0, ZF.shape[0] - 1); return ZF[iy, ix]
def margin(S, L, mid=MID, skip_mm=3.0, flat=0.0, n=400, nose_only=None):
    """S (n, 3) glint points, L (3,) or (n, 3) source, both in the LEFT-eye rig frame. mid: the subject's midline x (the face is
    shifted so Gawain's midline lands there). flat: nose flattened by this many mm (skin pulled back where it is in front of
    the face plane z_front). nose_only = lat: only skin within lat mm of the midline counts (the nose; Gawain's own lids / canthus
    are left out where the subject's differ). Returns margin (mm, > 0 = blocked) and the (x, y, z) of the worst point."""
    S = np.atleast_2d(S); L = np.broadcast_to(L, S.shape); t = np.linspace(0, 1, n)[None, :, None]; Q = S[:, None] + t * (L - S)[:, None]
    seg = np.linalg.norm(L - S, axis=1); along = t[..., 0] * seg[:, None]; x = Q[..., 0] - (mid - MID); z = zf(x, Q[..., 1]) + flat
    if nose_only is not None: z = np.where(np.abs(Q[..., 0] - mid) <= nose_only, z, np.inf)
    d = np.where((along > skip_mm) & np.isfinite(z), Q[..., 2] - z, -np.inf); i = np.argmax(d, 1); j = np.arange(len(S))
    return d[j, i], Q[j, i]
