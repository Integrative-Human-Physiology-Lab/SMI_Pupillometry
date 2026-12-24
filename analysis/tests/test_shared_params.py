"""eyemodel/shared_params.py + D:/Komisaruk_Lab/Iris Study/SHARED_PARAMS.json (DIAMONDS.md, 2026-12-24)."""
import os

import pytest

from eyemodel import shared_params as SP

pytestmark = pytest.mark.skipif(not os.path.exists(SP.PATH), reason="SHARED_PARAMS.json not on this machine")


def test_every_entry_has_source_status_units():
    for k, e in SP.load()["params"].items():
        for f in ("value", "units", "source", "status"):
            assert f in e, (k, f)
        for name, var in e.get("variants", {}).items():
            assert "value" in var and "source" in var, (k, name)


def test_undecided_needs_a_variant():
    with pytest.raises(ValueError):
        SP.value("camera.focus_mm")
    assert SP.value("camera.focus_mm", variant="legacy_70") == 70.0
    assert SP.value("camera.focus_mm", variant="glints_73") == 73.0


def test_unknown_key_or_variant_raises():
    with pytest.raises(KeyError):
        SP.value("no.such.key")
    with pytest.raises(KeyError):
        SP.value("camera.focus_mm", variant="nope")


def test_pinned_values_the_models_rely_on():
    assert SP.value("camera.psf_sigma_px") == 1.1 and SP.value("camera.psf_sigma_px", variant="legacy_1p7") == 1.7
    assert SP.value("eye.cornea_R_mm") == 7.89 and SP.value("eye.cornea_centre_ahead_of_globe_mm") == 5.96
    assert SP.value("eye.sclera_R_mm") == 12.0 and SP.value("eye.limbus_R_mm") == 5.85
    assert SP.value("mirror.lens_to_plate_mm", variant="legacy_48") == 48.0
