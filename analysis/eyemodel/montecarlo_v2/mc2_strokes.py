"""Valentin's GUIDE-STROKE tool for the clump model (one stroke per clump: "a bunch of lashes ... mostly pointing in one general
direction"). Stand-alone matplotlib window; it does NOT touch the inspector GUI or GUI_RECORDS. Writes
D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/guide_strokes.json (picture px of f531), read by mc2_clump.py as guide priors.
Start each stroke near the lid margin (the roots) and follow the clump toward its tips.
  left click   add a point to the current stroke          right click / Enter   finish the stroke
  u            undo the last point (or the last stroke)    s                     save        q   save and quit
  scroll       zoom (matplotlib toolbar pan / zoom also works)
usage: <repo .venv>/python mc2_strokes.py [frame g = 48686]"""
import sys, os, json, time, numpy as np, cv2
import matplotlib; matplotlib.use("TkAgg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_data as DA
OUT = DA.OUT + "guide_strokes.json"
def main():
    g = int(sys.argv[1]) if len(sys.argv) > 1 else DA.F531; im, _ = DA.frame(g)
    S = json.load(open(OUT)) if os.path.exists(OUT) else dict(frame=g, strokes=[])
    strokes = [s["points"] for s in S["strokes"]]; cur = []
    fig, ax = plt.subplots(figsize=(16, 7)); ax.imshow(im[:600], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(f"f531 (raw {g}): draw ONE stroke per clump, root -> tip. left click add, right click / Enter finish, u undo, s save, q quit")
    arts = []
    def redraw():
        for a in arts: a.remove()
        arts.clear()
        for s in strokes:
            p = np.array(s); arts.append(ax.plot(p[:, 0], p[:, 1], "-o", color="orange", ms=3, lw=1.5)[0])
        if cur: p = np.array(cur); arts.append(ax.plot(p[:, 0], p[:, 1], "-o", color="cyan", ms=3, lw=1.5)[0])
        fig.canvas.draw_idle()
    def save():
        json.dump(dict(frame=g, coords="f531 picture px (full px - 235, x right, y down)", saved=time.strftime("%Y-%m-%d %H:%M:%S"),
                       strokes=[dict(id=f"S{i + 1:02d}", points=s) for i, s in enumerate(strokes)]), open(OUT, "w"), indent=1); print("saved", len(strokes), "strokes ->", OUT)
    def finish():
        nonlocal cur
        if len(cur) >= 2: strokes.append([[round(x, 1), round(y, 1)] for x, y in cur])
        cur = []; redraw()
    def on_click(e):
        if e.inaxes != ax or fig.canvas.toolbar.mode: return
        if e.button == 1: cur.append((e.xdata, e.ydata)); redraw()
        elif e.button == 3: finish()
    def on_key(e):
        if e.key == "enter": finish()
        elif e.key == "u":
            if cur: cur.pop()
            elif strokes: strokes.pop()
            redraw()
        elif e.key == "s": finish(); save()
        elif e.key == "q": finish(); save(); plt.close(fig)
    fig.canvas.mpl_connect("button_press_event", on_click); fig.canvas.mpl_connect("key_press_event", on_key); redraw(); plt.show()
if __name__ == "__main__": main()
