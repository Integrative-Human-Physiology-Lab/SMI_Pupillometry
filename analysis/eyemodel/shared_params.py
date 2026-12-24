"""shared_params.py -- ONE place for the physical values of the forward models (DIAMONDS.md, 2026-12-24).

The file D:/Komisaruk_Lab/Iris Study/SHARED_PARAMS.json holds every physical value with its source and uncertainty.
A quantity that is still in conflict between models keeps all its versions as named VARIANTS, each with the files that
use it; its "value" is the recommended one (or null while undecided).

Models read through value(); a model that uses a non-recommended version pins it by name, so the conflict is visible
at the call site and a decision is a one-line change:

    import shared_params as SP
    FOCUS = SP.value("camera.focus_mm", variant="legacy_70")      # blur_model: still the 2026-12-21 calibration

value() raises if the key or variant is missing, or if no variant is given for an undecided quantity (value null),
so a model can never silently pick up a value nobody chose.
"""
import json
import os

PATH = os.environ.get("IRIS_SHARED_PARAMS", "D:/Komisaruk_Lab/Iris Study/SHARED_PARAMS.json")
_P = None


def load(path=None):
    global _P
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    if _P is None:
        with open(PATH, encoding="utf-8") as fh:
            _P = json.load(fh)
    return _P


def entry(key, params=None):
    P = params or load()
    try:
        return P["params"][key]
    except KeyError:
        raise KeyError("SHARED_PARAMS has no '%s' (%s)" % (key, PATH)) from None


def value(key, variant=None, params=None):
    """the recommended value of key, or the named variant's value."""
    e = entry(key, params)
    if variant is not None:
        try:
            return e["variants"][variant]["value"]
        except KeyError:
            raise KeyError("SHARED_PARAMS '%s' has no variant '%s' (has: %s)"
                           % (key, variant, ", ".join(e.get("variants", {})))) from None
    if e.get("value") is None:
        raise ValueError("SHARED_PARAMS '%s' is undecided (status %s): pin a variant (%s)"
                         % (key, e.get("status"), ", ".join(e.get("variants", {}))))
    return e["value"]
