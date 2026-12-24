"""Lash Monte Carlo v2: the scene exported from Valentin's Unity rig (MC2Export.cs -> LASH_MATCH/montecarlo_v2/unity_export/).

Frame: the SMI_Head_Rig frame = geom_bn's eye frame (mm, globe centre at the origin when the eye is not translated, +y up, -z
toward the camera, +x temporal for this LEFT eye). The v1 lash marks live in the same frame (geom_bn camera C_REF == Unity camPos;
v1's REF_T is 0.007 mm), so v1 polylines and closure-agent 3D points are used unchanged.
Picture px (x right, y down, 1451 x 1080, full px - 235): x_pic = W - 1 - sx, y_pic = H - sy, sx = W/2 + F (v.right)/z,
sy = H/2 + F (v.up)/z, right = up x forward (Unity's left-handed camera basis), F = (H/2)/tan(vfov/2) (geom_bn.proj).
The Unity VirtualCam picture is the same image mirrored: x_unity = 1450 - x_pic (RigRefitDemo.cs).

Roles of the exported renderers (by hierarchy path, see ROLE_RULES): cornea (BN front), iris / pupil, sclera, head (the posed
head proxy), margin (LidMarginStrip), lashes_unity (the measured lashes of LashLightDemo, for the export check only), and
'ignore' (goggle, plate, room, overlays: not in the eye camera's primary view)."""
import os, json, re, numpy as np
EXPORT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/unity_export/"
W, H = 1451, 1080; OFF = 235

ROLE_RULES = [  # first match wins (lower-case path substrings)
    ("ignore", ("overlay", "goggle", "hotmirror", "mirror", "plate", "room", "lens", "board", "frame_", "led_", "ledroot", "gizmo", "section", "ray")),
    ("lashes_unity", ("measuredlashes", "filllashes", "mc2_lashes")),
    ("ignore", ("gawainlowerlashes", "lowerlash", "brow", "tearline", "lacrima", "_lashes")),
    ("cornea", ("cornea",)),
    ("iris", ("iris", "pupil")),
    ("sclera", ("sclera", "globe", "eyeball")),
    ("margin", ("margin",)),
    ("head", ("headproxy", "head", "gawain", "skin", "face")),
]

def role_of(path):
    p = path.lower()
    for role, keys in ROLE_RULES:
        if any(k in p for k in keys): return role
    return "ignore"

class Camera:
    def __init__(s, pos, fwd, up, vfov_deg):
        s.pos = np.asarray(pos, float); s.fwd = np.asarray(fwd, float); s.fwd /= np.linalg.norm(s.fwd)
        u = np.asarray(up, float); u = u - (u @ s.fwd) * s.fwd; s.up = u / np.linalg.norm(u)
        s.rt = np.cross(s.up, s.fwd); s.F = (H / 2) / np.tan(np.radians(vfov_deg) / 2)
    def proj(s, P):
        v = np.asarray(P, float) - s.pos; z = v @ s.fwd; sx = W / 2 + s.F * (v @ s.rt) / z; sy = H / 2 + s.F * (v @ s.up) / z
        return np.stack([W - 1 - sx, H - sy], -1), z

class Scene:
    def __init__(s, d=EXPORT):
        txt = re.sub(r":\s*(R|NaN|-?Infinity|-?∞)\s*([,}\]])", r": null\2", open(d + "scene.json", encoding="utf-8").read())   # C# "R" of NaN / inf
        s.d = d; s.js = json.loads(txt); c = s.js["camera"]
        s.cam = Camera(c["pos"], c["forward"], c["up"], c["vfov"])
        s.lights = s.js["lights"]; s.meshes = []
        for r in s.js["renderers"]:
            if r.get("unreadable"): continue
            raw = np.fromfile(d + r["file"], dtype=np.uint8); n, m = r["n_vert"], r["n_tri"]
            V = np.frombuffer(raw[:12 * n], np.float32).reshape(n, 3); N = np.frombuffer(raw[12 * n:24 * n], np.float32).reshape(n, 3)
            T = np.frombuffer(raw[24 * n:24 * n + 12 * m], np.int32).reshape(m, 3)
            s.meshes.append(dict(path=r["path"], role=role_of(r["path"]), V=V.astype(np.float64), N=N.astype(np.float64), T=T.copy(), mats=r["materials"],
                                 shadow=r["shadow_casting"], layer=r["layer"]))
    def by_role(s, role): return [m for m in s.meshes if m["role"] == role]
    def merged(s, roles):
        """one mesh (V, N, T, per-triangle role index) of all meshes whose role is in roles"""
        Vs, Ns, Ts, R = [], [], [], []; o = 0
        for m in s.meshes:
            if m["role"] not in roles: continue
            Vs.append(m["V"]); Ns.append(m["N"]); Ts.append(m["T"] + o); R.append(np.full(len(m["T"]), roles.index(m["role"]))); o += len(m["V"])
        if not Vs: return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), np.int32), np.zeros(0, int)
        return np.concatenate(Vs), np.concatenate(Ns), np.concatenate(Ts).astype(np.int32), np.concatenate(R)
    def leds(s):
        """the refit LEDs as used for SHADING (diffuse role, '[refit]' without '(glint)' / '(mirror image)'), and the glint twins;
        each: pos, axis, cd, radius, beam half-power angle (cookie name 'RigRefit_LedBeam_cos_half<deg>deg')"""
        out = []
        for L in s.lights:
            if not L["enabled"] or not L["name"].startswith("LED_"): continue
            m = re.search(r"half(\d+)deg", L.get("cookie", "")); half = float(m.group(1)) if m else 25.0
            kind = "glint" if "(glint)" in L["name"] else ("image" if "mirror image" in L["name"] else "led")
            out.append(dict(name=L["name"], kind=kind, pos=np.array(L["pos"]), axis=np.array(L["axis"]), cd=float(L["intensity"]), radius=float(L["radius"]),
                            half=half, diffuse=L.get("affect_diffuse", True), specular=L.get("affect_specular", True)))
        return out
    def summary(s):
        from collections import Counter
        c = Counter(m["role"] for m in s.meshes); lines = [f"camera pos {np.round(s.cam.pos, 3)} fwd {np.round(s.cam.fwd, 4)} F {s.cam.F:.1f} px"]
        for m in s.meshes: lines.append(f"  {m['role']:12s} {len(m['V']):7d} v {len(m['T']):7d} t  {m['path']}  {m['mats'][:1]}")
        lines.append("roles: " + str(dict(c)))
        for L in s.leds(): lines.append(f"  LED {L['name']}: {L['kind']} pos {np.round(L['pos'], 2)} cd {L['cd']:.0f} r {L['radius']:.2f} half {L['half']:.0f}")
        return "\n".join(lines)

if __name__ == "__main__":
    print(Scene().summary())
