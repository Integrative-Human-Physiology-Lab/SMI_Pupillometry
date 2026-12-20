import sys
from pathlib import Path

# make `analysis/` importable (eyemodel, ...) when pytest runs from analysis/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
