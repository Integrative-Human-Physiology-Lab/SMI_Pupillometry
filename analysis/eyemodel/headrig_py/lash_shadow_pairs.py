"""Step 2c (2026-12-22): pair scleral lash SHADOWS with their casting LASHES on real BN frames and solve the LED's image point.
Physics: LED, lash point, shadow point are collinear in 3D, so their images are collinear with the LED's image point E.
Glint-derived rim LEDs (glint_led.py) put E far outside the frame at eye level (nasal E ~ (2385, 581), temporal ~ (-1382,
806)), so a shadow lies ~horizontally beside its lash: nasal LED -> lash to the RIGHT of its shadow, temporal LED -> lash to
the LEFT. Search (per shadow window: 31 x 31 px patches of the darkness high-pass on the sclera, 20-90 px below the lid
border, image-right part): the casting lash = the best NCC match of the shadow patch against the lash pattern blurred to the
penumbra (sigma 3), searched in a 2D BAND around each hypothesis direction (+-25 deg, 30-260 px). Control: the same search
in the vertical-up direction band (no LED there). Per window: best direction, distance, NCC, z (peak vs the band's scores).
Then E by least squares from the accepted pairs' lines (homogeneous: E may be at infinity), compared with the glint E.
usage: lash_shadow_pairs.py out.json frames..."""
import sys, json, numpy as np, cv2
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/frames/"
GL = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/led_solve/glint_led.json"))
EN, ET = np.array(GL["LED_nasal"]["E_picture"]), np.array(GL["LED_temporal"]["E_picture"])
def pic(f):
    z = np.load(B + f"f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.float32); x0, y0 = [int(v) for v in z["crop"][:2]]
    P = np.full((1080, 1451), np.nan, np.float32); P[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g; return P, z["lid"]
def hp(P, s=10):
    Q = np.nan_to_num(P, nan=float(np.nanmean(P))); return np.maximum(cv2.GaussianBlur(Q, (0, 0), s) - Q, 0)
R = 15; out = []
for f in [int(v) for v in sys.argv[2:]]:
    P, lid = pic(f); H = cv2.GaussianBlur(hp(P), (0, 0), 1.0); Hl = cv2.GaussianBlur(hp(P), (0, 0), 3.0)
    by = lambda x: lid[0] * x * x + lid[1] * x + lid[2]
    for xs in range(880, 1221, 20):
        for below in (25, 50, 75):
            sx, sy = xs, int(by(xs) + below)
            if sy + R >= 1080: continue
            Sp = H[sy - R:sy + R + 1, sx - R:sx + R + 1]
            if Sp.std() < 0.8: continue     # no shadow structure here
            Sn = (Sp - Sp.mean()) / Sp.std(); res = {}
            for hyp, base in (("nasal", np.degrees(np.arctan2(*(EN - [sx, sy])[::-1]))), ("temporal", np.degrees(np.arctan2(*(ET - [sx, sy])[::-1]))), ("control_up", -90.0)):
                sc = []
                for ang in np.arange(base - 25, base + 25.1, 2.5):
                    u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
                    for t in range(30, 261, 3):
                        lx, ly = int(round(sx + u[0] * t)), int(round(sy + u[1] * t))
                        if not (R <= lx < 1451 - R and R <= ly < 1080 - R): continue
                        Lp = Hl[ly - R:ly + R + 1, lx - R:lx + R + 1]
                        if Lp.std() < 1e-3 or np.isnan(P[ly, lx]): continue
                        sc.append((float((Sn * (Lp - Lp.mean()) / Lp.std()).mean()), ang, t, lx, ly))
                if len(sc) < 20: continue
                a = np.array([s[0] for s in sc]); k = int(np.argmax(a)); res[hyp] = dict(ncc=sc[k][0], ang=sc[k][1], t=sc[k][2], lash=[sc[k][3], sc[k][4]], z=float((a[k] - a.mean()) / a.std()))
            out.append(dict(frame=f, shadow=[sx, sy], below=below, border_y=float(by(sx)), **res))
    print(f, len(out), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=0)
W = [o for o in out if all(h in o for h in ("nasal", "temporal", "control_up"))]
for h in ("nasal", "temporal", "control_up"):
    a = np.array([o[h]["ncc"] for o in W]); print(h, "windows", len(W), "median NCC %.3f, mean %.3f, wins %d" % (np.median(a), a.mean(), sum(1 for o in W if max(("nasal", "temporal", "control_up"), key=lambda q: o[q]["ncc"]) == h)))
