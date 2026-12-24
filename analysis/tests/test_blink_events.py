"""blinks/blink_events.py: the new detector's events mapped into a GUI video's frame index."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from blinks import blink_events as be  # noqa: E402


def _fake(tmp_path):
    d = {"subject": "XX_000000", "eye": "LEFT", "recordings": [{
        "rid": "R1", "fps": 30.0,
        "parts": [{"file": "p0.mp4", "first_frame": 0}, {"file": "p1.mp4", "first_frame": 1000}],
        "events": [dict(start_f=10, end_f=20, kind="full"), dict(start_f=995, end_f=1005, kind="partial"),
                   dict(start_f=1500, end_f=1600, kind="long")],
        "per_frame": {"t_s": [0.0]}}]}
    (tmp_path / "XX_000000_LEFT_blinks.json").write_text(json.dumps(d))
    return str(tmp_path)


def test_raw_part(tmp_path):
    bd = _fake(tmp_path)
    ev, info = be.events_for_pieces([("RAW/XX_000000/p1.mp4", 900, 0, 0, 900)], 900, blinks_dir=bd)
    assert ev.tolist() == [[0, 5, 1], [500, 600, 2]]          # the partial straddles the part start: clipped at 0
    assert info["n_events"] == 2


def test_clip_spanning_two_parts(tmp_path):
    bd = _fake(tmp_path)
    # clip of 300 frames: raw p0 frames 900..999 -> clip 0..99, raw p1 frames 0..199 -> clip 100..299
    pieces = [("RAW/XX_000000/p0.mp4", 1000, 900, 0, 100), ("RAW/XX_000000/p1.mp4", 900, 0, 100, 200)]
    ev, _ = be.events_for_pieces(pieces, 300, blinks_dir=bd)
    assert ev.tolist() == [[95, 99, 1], [100, 105, 1]]         # the same event seen in both pieces, no shift at the seam


def test_not_covered(tmp_path):
    bd = _fake(tmp_path)
    ev, why = be.events_for_pieces([("RAW/XX_000000/other.mp4", 10, 0, 0, 10)], 10, blinks_dir=bd)
    assert ev is None and "no BLINKS file" in why


@pytest.mark.skipif(not os.path.exists(be.BLINKS_DIR + "/BN_070622_LEFT_blinks.json"), reason="real BLINKS data not on this machine")
def test_real_bn_part_matches_first_event():
    raw = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622V0215_20780207_165810.mp4"
    ev, info = be.events_for_pieces([(raw, 49380, 0, 0, 49380)], 49380)
    assert ev is not None and info["n_events"] > 100
    assert tuple(ev[0]) == (186, 196, 2)                       # BLINKS json: first event start_f 186, end_f 196, full
