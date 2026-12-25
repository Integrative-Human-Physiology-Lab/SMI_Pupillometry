"""Sequential RAW read (read-only, decoded-frame count) of global frames into goal95/centreline/frames/ (same crop as mc2_grab). usage: gc_grab.py g0 g1 ..."""
import sys; sys.path.insert(0,"../montecarlo_v2")
import mc2_grab as G; G.OUT="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/frames/"; G.main()
