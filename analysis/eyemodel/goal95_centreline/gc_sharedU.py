"""Coverage variant for clump_lines.json (not one of the pre-written test arms): shared set ALL + the lines missing from it that single-stretch traces found in >= 2 stretches (gc_find24.py), 12 sweeps -> ALL2"""
from gc_shared import *
C=list(pickle.load(open(OUT+"shared_KALL.pkl","rb"))["C"]); E=pickle.load(open(OUT+"extra_starts.pkl","rb")); print("start",len(C),"+",len(E),flush=True); run(list("bacde"),12,"ALL2",start=C+list(E))
