import sys
from pathlib import Path

# make `analysis/` importable (eyemodel, ...) when pytest runs from analysis/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _stop_render_server_at_end():
    """the render server holds the Unity project lock: stop it when the test session ends (so the Editor can open
    the project), unless IRIS_KEEP_SERVER=1."""
    yield
    if os.environ.get("IRIS_KEEP_SERVER") != "1":
        from eyemodel import unity_render as ur
        ur.stop_server()
