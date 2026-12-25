"""the strict sanity gate (mc2_sanity_current.py unchanged) with its figures redirected into goal95/centreline/REVIEW. usage gc_sanity.py name=render.npz ..."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","montecarlo_v2"))
import mc2_figs; mc2_figs.REV="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/REVIEW/"
import runpy; runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","montecarlo_v2","mc2_sanity_current.py"),run_name="__main__")
