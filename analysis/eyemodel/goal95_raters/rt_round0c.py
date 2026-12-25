"""Round 0c: the LAST attempt at a shadow gate (PREREG section 9 j). Motion sheet, new planted items, new clips, 10 new raters.
usage: rt_round0c.py"""
import os, pickle, numpy as np, rt_items as I, rt_kit as K, rt_plant_motion as PM, rt_motion as MO
from rt_common import *
HEAD = ["item", "identity", "motion", "follows", "confidence"]; a, b = K.TEXT.index("## The pictures"), K.TEXT.index("## Saving")
TEXT = K.TEXT[:a] + """## The pictures
`sheets/item_0001.png` ... show close-up greyscale video pictures of an eye region. In every clip the eyelid moves against the eye. In each sheet:
- **A** a close-up without a mark. **B** the same close-up with one coloured line drawn on it.
- **C** five moments in time order, each shifted so that **the eyelashes and the lid edge stay still**.
- **D** the same five moments, each shifted so that **the eye stays still**.
  In C and D two short ticks, fixed in the picture, show where the ends of the line were in B. One of the five moments is the one in A and B.
- **E** and **F** are time slices across the line. Each row is one video frame, time runs downwards, left-right is the distance across the line.
  The small marks above and below show where the line is in B, the mark at the left shows the moment of A and B.
  In **E the lashes are held still**, in **F the eye is held still**. A thing that is held still makes an upright straight band; a thing that moves
  makes a slanted, bent or broken band. The eyelid may cover the place in some frames.
- **G** the surroundings; the box shows where A and B are.

The shifting is automatic and good to a few pixels only; lashes also turn a little. The mark can hide what is under it, so compare B with A. Some
lines are drawn where there is nothing.

What to expect:
- a hair of the lid stays between the ticks in C and upright in E, and moves in D and F;
- a line that belongs to the eye stays in D and F, and moves in C and E;
- a shadow that a lash casts on the eye goes roughly with the lashes but drifts against them, and it slides over the eye: it is quite still in neither.
  Shadows are usually softer and broader than hairs. A shadow on the skin of the lid also goes with the lashes and may drift against them.

## Four answers per item
1. **identity**: what is along the coloured line?
   - `lash`: a hair (an eyelash of the upper or the lower lid), sharp or out of focus.
   - `shadow`: a darker streak that a hair or lid casts on the surface behind it. No object is there.
   - `surface`: a line that belongs to the eye or the skin itself (vessel, line in the iris, crease, edge).
   - `nothing`: no line runs along the mark.
   - `cannot_tell`: you really cannot decide.
2. **motion**: what does it stay with? `lashes`, `eye`, `neither` (it slides against both), `unclear`; `na` if you answered `nothing`.
3. **follows**: does the drawn line follow the thing you named, in B? `yes`, `roughly`, `no`; `na` if you answered `nothing` or `cannot_tell`.
4. **confidence**: `1` guess, `2` fairly sure, `3` sure.

## Examples
`examples/` holds seven sheets whose answers are known; the file name says what the line is (`example_lash_1.png`, `example_shadow_1.png`, ...). Look at
them first.

""" + K.TEXT[b:]
EX = {("lash", "fringe"): 1, ("lash", "over_eye"): 1, ("shadow", "eye"): 2, ("surface", "eye"): 2, ("nothing", "over_eye"): 1}
if __name__ == "__main__":
    c = ROOT + "_work/items0c.pkl"
    if not os.path.exists(c):
        ex, l2 = PM.known(EX, 741000, cap=1, passes=12); used = {i["meta"]["frame"] for i in ex}; items, left = PM.known(PM.QUOTA, 740000, skip=used); pickle.dump((items, left, ex, l2), open(c, "wb"), protocol=4)
    items, left, ex, l2 = pickle.load(open(c, "rb")); print("missing", left, l2)
    if sum(left.values()) or sum(l2.values()): raise SystemExit("quota not filled: nothing built")
    for i in items + ex: i.pop("bin")
    items = I.deal(items, 2, np.random.default_rng(20261227), cls_key=lambda it: (it["cls"] + it["meta"]["kind"], None, it["meta"]["contrast"])); E, n = {}, {}
    for i in ex: n[i["cls"]] = n.get(i["cls"], 0) + 1; E[f"{i['cls']}_{n[i['cls']]}"] = i
    K.build("round0c", items, 2, 5, 6, E, 20261227, dict(note=__doc__), kit="D:/rk0c/", text=TEXT, head=HEAD, draw=lambda fp, it, col, m: MO.sheet(fp, it, col, m)); print("KIT DONE")
