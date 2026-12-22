"""Task 1 tests (synthetic frames + Valentin's f138 clicks): two lid lines, limbus-top rejection, closed frames, stray clicks."""
import os, sys, numpy as np, cv2, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lid_two_lines as LT

H, W, CX, CY, RP = 1080, 1451, 700.0, 560.0, 150.0
def base(seed=0):
    rng = np.random.default_rng(seed); g = np.full((H, W), 170.0) + rng.normal(0, 4, (H, W))
    return g
def arc(x, top, a=LT.A_ARCH): return top + a * (x - CX) ** 2
def draw_arc(g, top, val, thick=5):
    xs = np.arange(W); ys = arc(xs, top)
    for x, y in zip(xs, ys):
        y0 = int(round(y)); g[max(y0 - thick // 2, 0):max(y0 + thick // 2 + 1, 0), x] = val
def iris_pupil(g, ring=False):
    Y, X = np.mgrid[0:H, 0:W]; r = np.hypot(X - CX, Y - CY)
    g[r < LT.R] = 110; g[r < RP] = 15
    if ring: g[np.abs(r - LT.R) < 4] = 50     # dark limbus ring (as the real iris edge)
    return g
def finish(g): return np.clip(cv2.GaussianBlur(g, (0, 0), 1.2), 0, 255).astype(np.uint8)

def test_two_parallel_arcs_both_found_within_2px():
    g = iris_pupil(base()); border_top = CY - 300; draw_arc(g, border_top, 40); draw_arc(g, border_top - 66, 40)
    D = LT.two_lines(finish(g))
    assert D["conf"] != "CLOSED" and D["border"] is not None and D["lash"] is not None
    assert D["measured"]["border"] and D["measured"]["lash"]
    xs = np.linspace(CX - 350, CX + 350, 15)
    assert np.max(np.abs(D["border"](xs) - arc(xs, border_top))) <= 2.0
    assert np.max(np.abs(D["lash"](xs) - arc(xs, border_top - 66))) <= 2.0

def test_limbus_top_never_chosen_as_border():
    # f664 failure: a dark iris-top ring below the real (fainter) lid border pulled the border 80 px low
    g = iris_pupil(base(1), ring=True); border_top = CY - LT.R - 60; draw_arc(g, border_top, 95, thick=4)
    D = LT.two_lines(finish(g)); xs = np.linspace(CX - 250, CX + 250, 11)
    limbus_top = CY - np.sqrt(np.maximum(LT.R ** 2 - (xs - CX) ** 2, 0))
    assert D["border"] is not None
    assert np.median(np.abs(D["border"](xs) - limbus_top)) > 25, "border snapped to the limbus top"
    assert np.median(np.abs(D["border"](xs) - arc(xs, border_top))) <= 4

def test_closed_frame_gives_none():
    rng = np.random.default_rng(2); g = np.full((H, W), 150.0) + rng.normal(0, 8, (H, W))
    D = LT.two_lines(finish(g))
    assert D["conf"] == "CLOSED" and D["border"] is None and D["lash"] is None

F138 = np.array([[474.1, 335.3], [556.8, 280.1], [667.1, 240.0], [817.5, 212.5], [982.9, 220.0], [1093.2, 245.1], [1168.4, 290.2], [1093.6, 437.8]])
def test_back_turning_click_dropped_and_flagged_f138():
    P, dropped = LT.clean_clicks(F138)
    assert dropped == [7] and len(P) == 7
    f = LT.gui_curve(P); xs = np.linspace(P[:, 0].min(), P[:, 0].max(), 200); y = f(xs)
    # no S-wiggle: one minimum (an arch), second derivative never strongly negative
    d1 = np.diff(y); assert np.sum(np.diff(np.sign(d1[np.abs(d1) > 1e-3])) != 0) <= 1
    assert np.max(np.abs(y - np.polyval(np.polyfit(P[:, 0], P[:, 1], 2), xs))) < 15

def test_clean_clicks_keeps_normal_order():
    P = np.array([[100, 300], [200, 250], [300, 240], [400, 260]], float); Q, dr = LT.clean_clicks(P)
    assert dr == [] and len(Q) == 4

def test_second_line_never_on_pupil_edge():
    # f664: one lid border well above a large pupil; the pupil top edge must not become the 'border'
    g = base(3); Y, X = np.mgrid[0:H, 0:W]; r = np.hypot(X - CX, Y - CY); g[r < LT.R] = 110; g[r < 252] = 15
    border_top = CY - 252 - 70; draw_arc(g, border_top, 45)
    D = LT.two_lines(finish(g)); xs = np.linspace(CX - 150, CX + 150, 7)
    assert np.median(np.abs(D["border"](xs) - arc(xs, border_top))) <= 4
