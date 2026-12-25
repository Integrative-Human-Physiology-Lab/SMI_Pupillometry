"""How a dark patch on the sclera moves when the lid turns, per hypothesis, ONE free number s (mm) each (same search for all, L24):
  shadow_<LED>  a caster s mm from the patch toward the LED; rigid with the lid; its shadow lands where the LED -> caster ray meets the eye
  direct        a lid-borne thing seen DIRECTLY s mm in front of the patch along the camera ray (defocused lash)
  eye           painted on the eye (no motion in eye-registered coordinates)
All in goggle mm; pure lid pose change (a deg about the globe's horizontal axis, roll b)."""
from px_common import *
def lid_move(X, dp, T):
    P = rot_lid(X, dp[0], T) - T; b, y = np.radians(dp[1]), np.radians(dp[2]); P = P @ np.array([[np.cos(b), np.sin(b), 0], [-np.sin(b), np.cos(b), 0], [0, 0, 1]]); return P @ np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]]) + T
LIGHTS = dict(LED, wrong_nasal_up=np.array([-20.0, 25.0, -27.0]), wrong_nasal_down=np.array([-20.0, -25.0, -27.0]), wrong_centre=np.array([0.0, 0.6, -40.0]))
def moved(px, s, dp, hyp, ps=P531):
    """picture px (n, 2) of the patch at the reference -> px after the lid pose change dp (deg a, b, c), eye pose fixed; nan = leaves the eye"""
    P, n, _ = eye_hit(rays(px[:, 0], px[:, 1]), ps)
    if hyp == "eye": return px.copy()
    if hyp == "direct": X = P - rays(px[:, 0], px[:, 1]) * s; return proj(lid_move(X, dp, ps.T))
    L = LIGHTS[hyp]; P = np.where(((L - P) * n).sum(-1, keepdims=True) > 0, P, np.nan); X = P + unit(L - P) * s; Y = lid_move(X, dp, ps.T); d = unit(Y - L); P2, _, _ = eye_hit(d, ps, o=L); return proj(P2)
if __name__ == "__main__":
    for nm, p in (("nice shadow", (1020, 390)), ("2nd nasal group", (1170, 480)), ("nasal limbus fan", (890, 360)), ("temporal sclera", (110, 470))):
        print(nm, p)
        for h in LIGHTS.keys() | {"direct"}:
            o = [(moved(np.array([p], float), s, (-1, 0, 0), h) - p)[0].round(1).tolist() for s in (0.01, 2, 4, 7, 10)]; print("   %-17s" % h, "px per deg of closing at s 0/2/4/7/10 mm:", o)
