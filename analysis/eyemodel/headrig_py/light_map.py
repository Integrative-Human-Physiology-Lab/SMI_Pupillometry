"""Source map (2026-12-22): the 70 candidate positions in the goggle frame (front view x-y and side view z-y, rig mm; nasal = -x),
marked by what each data type selects: smooth scleral shading fit (S_smooth), lash corneal-reflection fit (C_reflection),
streak fit (S_streak), and the glint-implied candidates (nearest candidate per real glint, glint_localize.py; separate).
usage: light_map.py dir gamma out.png"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
o, g, outp = sys.argv[1], sys.argv[2], sys.argv[3]; S = json.load(open(o + "/input_basis_sources.json")); P = np.array(S["pos_rig_mm"]); lab = S["labels"]
fits = {r: json.load(open(f"{o}/lightfit_{r}_g{g}.json")) for r in ("S_smooth", "C_reflection", "S_streak")}; Gl = json.load(open(o + "/glint_sources.json"))
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
for a, (i, j, xl) in zip(ax, ((0, 1, "x (mm; - = nasal, + = temporal)"), (2, 1, "z (mm; - = toward the camera)"))):
    a.scatter(P[:, i], P[:, j], s=14, c="0.75", label="candidate")
    for r, col, mk in (("S_smooth", "tab:blue", "o"), ("C_reflection", "tab:red", "s"), ("S_streak", "tab:green", "^")):
        for s_ in fits[r]["sources"]:
            k = lab.index(s_["label"]); a.scatter(P[k, i], P[k, j], s=30 + 400 * s_["share"], facecolors="none", edgecolors=col, marker=mk, lw=1.5, label=f"{r} fit" if s_ is fits[r]["sources"][0] else None)
    for f, d in Gl.items():
        for gg in d["real_glints"][:3]:
            k = lab.index(gg["nearest"][0]["label"]); a.scatter(P[k, i], P[k, j], s=120, marker="*", c="gold", edgecolors="k", label="glint-implied (nearest)" if (f == list(Gl)[0] and gg is d["real_glints"][0]) else None)
            a.annotate(f"f{f} {gg['nearest'][0]['dist_px']:.0f}px", (P[k, i], P[k, j]), fontsize=6, xytext=(4, -8), textcoords="offset points")
    a.scatter([0], [0], marker="+", c="k", s=80); a.set_xlabel(xl); a.set_ylabel("y (mm, + = up)"); a.grid(alpha=0.3); a.set_aspect("equal")
ax[0].set_title(f"goggle-frame sources, front view (eye centre +), camera gamma {g}"); ax[1].set_title("side view"); ax[0].legend(fontsize=7, loc="lower left")
plt.tight_layout(); plt.savefig(outp, dpi=110)
