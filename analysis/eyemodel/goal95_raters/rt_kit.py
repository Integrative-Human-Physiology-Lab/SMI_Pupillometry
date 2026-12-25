"""Builds rater folders from a list of items: one folder per rater (own order, own numbering, own mirror and colour), key outside.
An item: dict(uid, form, cls, F, a, tr, ids, meta). A rater sees every item of their form once plus the repeats (mirrored, other colour)."""
import os, json, csv, shutil, hashlib, numpy as np
from rt_common import *
HEAD = ["item", "identity", "follows", "confidence"]
TEXT = """# Instructions

You are one of several raters who look at the same kind of pictures independently. There is no expected answer. Say what you see.

**Use only the files in this folder.** Do not open, list or search any other folder, and do not use anything you may know about where these
pictures come from. Look at the pictures with your image viewer only: do not run code on them, enlarge them with software or read their
file properties. Judge every item on its own, in the order of the numbers, and do not go back to change earlier answers.

## The pictures
`sheets/item_0001.png` ... show close-up greyscale video pictures of an eye region. In each sheet:
- **A** a close-up without a mark. **B** the same close-up with one coloured line drawn on it.
- **C** five moments of the video in time order, without a mark (the eyelid or the eye may move). **D** the same moments with the line
  carried along automatically. This carrying is only approximate: judge the line in B; use C and D to see how things move.
- **E** the surroundings; the box shows where A and B are.

The mark can hide what is under it, so compare B with A. Some lines are drawn where there is nothing.

## Three answers per item
1. **identity**: what is along the coloured line?
   - `lash`: a hair (an eyelash of the upper or the lower lid), sharp or out of focus.
   - `shadow`: a darker streak that a hair or lid casts on the surface behind it. No object is there.
   - `surface`: a line that belongs to the eye or the skin itself (vessel, line in the iris, crease, edge).
   - `nothing`: no line runs along the mark.
   - `cannot_tell`: you really cannot decide.
2. **follows**: does the drawn line follow the thing you named? `yes`, `roughly`, `no`; `na` if you answered `nothing` or `cannot_tell`.
3. **confidence**: `1` guess, `2` fairly sure, `3` sure.

## Examples
`examples/` holds four computer-made sheets whose answers are known: `example_lash.png`, `example_shadow.png`, `example_surface.png`,
`example_nothing.png`. Look at them first.

## Saving
Fill in `answers.csv` in this folder (it already lists the items; keep the header and the item names). Give every item an answer. Write
nothing else, and do not say which answers you gave to other raters.
"""
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def build(name, items, forms, per_form, repeats, examples, seed, extra, kit=None, text=TEXT, head=HEAD, draw=None):
    draw = draw or (lambda fp, it, c, m: sheet(fp, it["F"], it["a"], it["tr"], it["ids"], c, m))
    kit, kd = kit or f"{ROOT}{name}/rater_kit/", f"{KEYDIR}{name}/"
    if os.path.exists(kd + "key.json"): raise SystemExit(f"{name} already exists: a round is built once. Use a new round name.")
    os.makedirs(kd, exist_ok=True); rng = np.random.default_rng(seed); K = []; assert len(set(it["uid"] for it in items)) == len(items)
    for f in range(forms):
        mine = [it for it in items if it["form"] == f]; ncl = sorted({it["cls"] for it in mine}); rep = []
        pool = {c: list(rng.permutation([it["uid"] for it in mine if it["cls"] == c])) for c in ncl}
        while len(rep) < repeats:
            for c in ncl:
                if len(rep) < repeats and pool[c]: rep.append(pool[c].pop())
        byid = {it["uid"]: it for it in mine}; bit = {it["uid"]: (int(rng.integers(2)), int(rng.integers(2))) for it in mine}
        for p in range(per_form):
            rid = f"rater_{f * per_form + p + 1:02d}"; d = f"{kit}{rid}/"; os.makedirs(d + "sheets", exist_ok=True); os.makedirs(d + "examples", exist_ok=True)
            first = list(rng.permutation(list(byid))); n2 = len(first) // 2; first = [u for u in first if u not in rep]; r1 = list(rng.permutation(rep)); a = first[:]           # first views of repeats go in the first half
            for u in r1: a.insert(int(rng.integers(0, n2)), u)
            seq = [(u, 0) for u in a]
            for u in rng.permutation(rep): seq.insert(int(rng.integers(max(i for i, (v, _) in enumerate(seq) if v == u) + 12, len(seq) + 1)) if max(i for i, (v, _) in enumerate(seq) if v == u) + 12 < len(seq) else len(seq), (u, 1))
            rows = []
            for i, (u, k) in enumerate(seq):
                it = byid[u]; m = (bit[u][0] + p + k) % 2; c = (bit[u][1] + p // 2 + k) % 2; nm = f"item_{i + 1:04d}"; fp = d + f"sheets/{nm}.png"
                draw(fp, it, ["yellow", "cyan"][c], bool(m)); os.utime(fp, (1.7e9, 1.7e9)); rows.append(nm)
                K.append(dict(rater=rid, form=f, item=nm, uid=u, repeat=k, mirror=m, colour=["yellow", "cyan"][c]))
            csv.writer(open(d + "answers.csv", "w", newline="")).writerows([head] + [[r] + [""] * (len(head) - 1) for r in rows]); open(d + "INSTRUCTIONS.md", "w", encoding="utf-8").write(text)
            for c, it in examples.items(): draw(d + f"examples/example_{c}.png", it, "yellow", False); os.utime(d + f"examples/example_{c}.png", (1.7e9, 1.7e9))
        print("form", f, "items", len(mine), "repeats", len(rep), "sheets per rater", len(seq), flush=True)
    code = {n: sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), n)) for n in sorted(os.listdir(os.path.dirname(os.path.abspath(__file__)))) if n.endswith(".py")}
    json.dump(dict(round=name, kit=kit, seed=seed, prereg_sha256=sha(ROOT + "PREREG.md"), code_sha256=code, items={it["uid"]: dict(form=it["form"], cls=it["cls"], line=np.round(it["tr"][it["a"]], 2).tolist(), **it["meta"]) for it in items}, views=K, **extra), open(kd + "key.json", "w"), indent=1)
