"""The planted items and examples of the streak round (rt_streaks.py) -> _work/items_s1.pkl. Needs no streak and no physics result."""
import pickle, rt_plant_motion as PM, rt_round0c as C0, rt_streaks as S
from rt_common import *
if __name__ == "__main__":
    ex, l2 = PM.known(C0.EX, 751000, cap=1, passes=12); items, left = PM.known(S.QUOTA, 750000, skip={i["meta"]["frame"] for i in ex}, passes=16); pickle.dump((items, left, ex, l2), open(ROOT + "_work/items_s1.pkl", "wb"), protocol=4); print("missing", left, l2); print("PLANT DONE")
