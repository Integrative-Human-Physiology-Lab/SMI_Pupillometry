# kt3d_hinge.py with the doubtful lines c and ? removed from frames 13-17
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import kt3d_fit as K,kt3d_hinge as H,numpy as np
n=lambda f:int(f)-42608
for f in K.FRS:
    if 13<=n(f)<=17:
        for h in "CE":K.OB[f,h]=(np.zeros((0,2)),np.zeros(0))
A=[f for f in K.FRS if n(f)<=11];B=[f for f in K.FRS if 13<=n(f)<=17];C=K.LO
if __name__=="__main__":
    H.go(B+C,A,"4-11 left out");H.go(A+B,C,"29-42 left out")
    H.SPL=[((0,3,5),(1,)),((1,3,5),(0,)),((0,1,5),(3,)),((0,1,3),(5,))];H.go(A+C,B,"13-17 left out (a, b, 18, 19 only)")
