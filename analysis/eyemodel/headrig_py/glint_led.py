"""Step 2b (2026-12-22): LED directions from the BN f531 glints with the rig camera (lash_multiframe_geom.json; picture is
mirrored: screen x = W-1-px, screen y = H-py). Validation: the rig's fitted rim LEDs must reproduce the two big glints
(295,548) temporal and (772,519) nasal. Then the medium glint (678,534) (README: candidate camera-side LED seen via the hot
mirror): camera ray -> corneal sphere (centre (0,0,-6.0) mm, r 7.85, as the rig) -> reflected ray; the LED beside the lens
sits at the lens's optical distance, so it is placed where that ray reaches the camera's depth (cam_fwd . (P - cam) = 0).
Its image point E (where shadows point away from) and the predicted lash->shadow image displacement direction are printed.
usage: glint_led.py out.json"""
import sys, json, numpy as np
G = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/cross_section/editor/lash_multiframe_geom.json"))
W, H = 1451, 1080; f = H / 2 / np.tan(np.radians(G["vfov"] / 2)); C = np.array(G["cam_pos"]) * 1000; Fw, Up, Rt = (np.array(G[k]) for k in ("cam_fwd", "cam_up", "cam_right"))
Cc = np.array(G["cornea_c"]) * 1000; Rc = G["cornea_r"] * 1000
def ray(px, py): sx, sy = W - 1 - px, H - py; d = Fw + Rt * (sx - W / 2) / f + Up * (sy - H / 2) / f; return d / np.linalg.norm(d)
def proj(P): v = P - C; z = v @ Fw; sx = W / 2 + f * (v @ Rt) / z; sy = H / 2 + f * (v @ Up) / z; return np.array([W - 1 - sx, H - sy]), z
def sphere_hit(o, d):
    oc = o - Cc; b = oc @ d; c = oc @ oc - Rc * Rc; t = -b - np.sqrt(b * b - c); return o + d * t
def glint_of(L):   # specular point on the sphere for camera C and light L (search over the sphere cap)
    best = None
    for px in np.arange(150, 1000, 2.0):
        for py in np.arange(400, 650, 2.0):
            d = ray(px, py); P = sphere_hit(C, d); n = (P - Cc) / Rc; r = d - 2 * (d @ n) * n; e = np.degrees(np.arccos(np.clip(r @ (L - P) / np.linalg.norm(L - P), -1, 1)))
            if best is None or e < best[0]: best = (e, px, py)
    return best
out = {"f_px": f}
for L in G["leds"]:
    P = np.array(L["pos"]) * 1000; e, px, py = glint_of(P); out[L["name"]] = dict(pos_mm=P.tolist(), glint_px=[px, py], err_deg=e); print(L["name"], P.round(2), "predicted glint", px, py, "(err %.2f deg)" % e)
gx, gy = 678, 534; d = ray(gx, gy); P = sphere_hit(C, d); n = (P - Cc) / Rc; r = d - 2 * (d @ n) * n
t = ((C - P) @ Fw) / (r @ Fw); LED = P + r * t; lat = LED - C
out["camside"] = dict(glint_px=[gx, gy], cornea_point_mm=P.tolist(), refl_dir=r.tolist(), led_mm=LED.tolist(), offset_from_lens_mm=dict(right=float(lat @ Rt), up=float(lat @ Up), fwd=float(lat @ Fw)))
# image-space direction of displacement lash -> shadow for an LED at the camera depth: E at infinity along the LED's lateral
# offset; screen (right, up) -> picture (left, down): picture direction of E = (-right, -up); shadows go the opposite way
dpx = np.array([lat @ Rt, lat @ Up]); dE = np.array([-dpx[0], -dpx[1]]); dE /= np.linalg.norm(dE)
out["camside"]["E_dir_picture"] = dE.tolist(); out["camside"]["shadow_dir_picture"] = (-dE).tolist()
print("camera-side LED from glint (678,534):", LED.round(2), "offset from lens right %.1f up %.1f fwd %.1f mm" % (lat @ Rt, lat @ Up, lat @ Fw))
print("  picture direction lash->shadow:", (-dE).round(3), "(x right, y down)")
for nm in ("LED_nasal", "LED_temporal"):
    Pl = np.array(out[nm]["pos_mm"]); E, z = proj(Pl); out[nm]["E_picture"] = E.tolist(); out[nm]["E_depth_mm"] = z
    for q in ((1050, 300), (950, 290), (1150, 380)):
        v = np.array(q) - E; v = v / np.linalg.norm(v) * (1 if z > 0 else -1); print(f"  {nm}: E {E.round(0)}  lash at {q}: shadow direction {v.round(3)}")
json.dump(out, open(sys.argv[1], "w"), indent=1)
