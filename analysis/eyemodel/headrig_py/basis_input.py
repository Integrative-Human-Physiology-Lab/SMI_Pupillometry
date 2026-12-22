"""Inverse-lighting basis input (2026-12-22, Valentin: the LED positions were never observed). Candidate point sources on the
GOGGLE structure (RigParams / GoggleBuilder geometry, rig frame = eye centre, -z toward the camera, mm; nasal = -x for the LEFT eye),
moved with the goggle by BN's per-person shift (3 mm along the camera axis toward the eye):
  R1 frame rim ring  z -20, half-axes 24 x 20 mm, 24 angles     (the visor frame band in front of the eye cup)
  R2 outer rim ring  z -26, half-axes 30 x 24 mm, 16 angles
  R3 inner cup lip   z -14, half-axes 18 x 15 mm, 12 angles     (may sit in the skin: such sources simply get no light out)
  P  lens post        z -80 (mirror image of the post beside the lens, ~6 mm toward the face), 0 / +-6 mm in x, y, 4 diagonals: 9
  M  hot-mirror plate centre z -38, 45 deg yaw (plane z = -38 - x), 3 x 3 over the 42 x 48 mm plate: 9
Lashes: the v2 population with widths x 2.45 (opaque-equivalent width of the real lashes in LINEAR light at camera gamma 0.45 =
0.137 mm vs the 0.056 mm measured on compressed grey). Path-traced basis (cornea present: lash corneal reflections), ptSpp spp.
usage: basis_input.py dir frames(comma) out.json [spp] [width height]"""
import sys, json, numpy as np
o, frs, outp = sys.argv[1], [int(v) for v in sys.argv[2].split(",")], sys.argv[3]; spp = int(sys.argv[4]) if len(sys.argv) > 4 else 128
W, H = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (726, 540)
P = []; lab = []
def ring(z, ax, ay, n, tag):
    for k in range(n): t = 2 * np.pi * k / n; P.append((ax * np.cos(t), ay * np.sin(t), z)); lab.append(f"{tag}{k:02d}")
ring(-20, 24, 20, 24, "R1_"); ring(-26, 30, 24, 16, "R2_"); ring(-14, 18, 15, 12, "R3_")
for dx, dy in ((0, 0), (6, 0), (-6, 0), (0, 6), (0, -6), (4, 4), (4, -4), (-4, 4), (-4, -4)): P.append((dx, dy, -80)); lab.append(f"P_{dx:+d}{dy:+d}")
for x in (-12, 0, 12):
    for y in (-18, 0, 18): P.append((x, y, -38 - x)); lab.append(f"M_{x:+d}{y:+d}")
P = np.array(P, float); fwd = np.array([-0.0279, -0.0096, 0.9996]); P = P + 3.0 * fwd   # goggle shift toward the eye
L = json.load(open(o + "/lashes_pop70v2.json"));
for l in L["lashes"]: l["width"] = l["width"] * 2.45; l["widthTip"] = l["widthTip"] * 2.45
L["source"] += " | widths x 2.45 (linear-light opaque-equivalent, gamma 0.45)"; json.dump(L, open(o + "/lashes_pop70v2w.json", "w"))
J = json.load(open(o + "/input_e_all.json")); J["frames"] = [f for f in J["frames"] if f["frame"] in frs]
J.update(lashes3dFile=o + "/lashes_pop70v2w.json", basisLights=[float(v) for v in P.ravel()], basisRadiusMm=1.0, basisOnly=True, basisPT=True, basisNolash=False,
         ptSpp=spp, ptBounces=4, ptHideCornea=False, ptNolash=False, reflections=False, width=W, height=H, goggleEnclosure=True)
json.dump(J, open(outp, "w")); json.dump(dict(labels=lab, pos_rig_mm=P.tolist()), open(outp.replace(".json", "_sources.json"), "w"), indent=1)
print(len(P), "candidates;", [f["frame"] for f in J["frames"]], W, H, spp)
